//! The agent loop: system prompt assembly, model streaming, tool execution,
//! extension hooks and per-step snapshot capture.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use serde_json::json;

use crate::config::ThinkingLevel;
use crate::context::ContextFile;
use crate::extensions::{self, Extension, HookEvent};
use crate::mcp::McpRegistry;
use crate::provider::{ChatRequest, ModelInfo, Provider};
use crate::session::Session;
use crate::skills::{self, Skill};
use crate::snapshots::{Snapshot, Snapshots, StepSnapshot};
use crate::tools::web::WebContext;
use crate::tools::{self, ToolRuntime};
use crate::types::{
    ContentBlock, Message, MessageBuilder, Role, StopReason, StreamEvent, ToolSpec, Usage,
};

/// Events emitted to the UI while a turn runs.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    TextDelta(String),
    ThinkingDelta(String),
    ToolStart {
        name: String,
        input: serde_json::Value,
    },
    ToolEnd {
        name: String,
        ok: bool,
        output: String,
    },
    /// One assistant step finished; `index` is the index into `AgentResult.steps`.
    StepFinished {
        index: usize,
        message: Message,
        usage: Usage,
    },
    Notice(String),
    Done,
    Error(String),
}

/// Everything the worker needs to run one user turn end to end.
pub struct AgentRequest {
    pub session_id: String,
    pub provider: Provider,
    pub model: ModelInfo,
    pub system: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub cwd: PathBuf,
    pub thinking: ThinkingLevel,
    pub max_steps: u32,
    pub skills: Vec<Skill>,
    pub extensions: Vec<Extension>,
    pub web: WebContext,
    pub mcp: McpRegistry,
    pub snapshots: Option<Snapshots>,
    pub capture_snapshots: bool,
}

/// Results returned after the worker finishes.
pub struct AgentResult {
    /// Assistant and tool messages appended during this turn (in order).
    pub new_messages: Vec<Message>,
    /// Snapshot pairs for each assistant step, index-aligned with StepFinished.
    pub steps: Vec<StepSnapshot>,
    pub mcp: McpRegistry,
    pub total_usage: Usage,
    pub error: Option<String>,
    pub cancelled: bool,
}

pub fn build_system_prompt(
    cwd: &std::path::Path,
    model: &ModelInfo,
    context_files: &[ContextFile],
    skills: &[Skill],
    tools: &[ToolSpec],
    project_trusted: bool,
) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "You are HosoHarness (細), the terminal coding agent of the HosoHoso family (version {}).\n",
        env!("CARGO_PKG_VERSION")
    ));
    s.push_str("You work directly in the user's working directory through tools. Be concise, concrete and honest.\n");
    s.push_str("\n# Environment\n");
    s.push_str(&format!("- Working directory: {}\n", cwd.display()));
    s.push_str(&format!(
        "- Platform: {} {}\n",
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
    s.push_str(&format!("- Model: {} ({})\n", model.id, model.provider));
    s.push_str(&format!(
        "- Project trust: {}\n",
        if project_trusted {
            "granted (project-local skills, extensions, themes and MCP servers are active)"
        } else {
            "not granted (only user-level resources are loaded)"
        }
    ));
    s.push_str("\n# Working rules\n");
    s.push_str("- Prefer `edit_file` for targeted changes; read a file before editing it.\n");
    s.push_str(
        "- Use `grep`/`glob` to locate code, `read_file` with offset/limit for large files.\n",
    );
    s.push_str("- Verify your work (build, test, run) before claiming success.\n");
    s.push_str("- Ask before destructive or irreversible actions.\n");
    s.push_str("- Never invent file contents, command output or API details.\n");
    s.push_str("\n# Tools available\n");
    for t in tools {
        let first = t.description.lines().next().unwrap_or("");
        s.push_str(&format!("- {}: {}\n", t.name, first));
    }
    s.push_str(&context::render_section(cwd, context_files));
    s.push_str(&skills::render_index(skills, cwd));
    s
}

mod context {
    pub use crate::context::render_section;
}

/// Run one user turn: stream completions, execute tools, capture snapshots.
pub fn run(req: AgentRequest, tx: Sender<AgentEvent>, cancel: Arc<AtomicBool>) -> AgentResult {
    let AgentRequest {
        session_id,
        provider,
        model,
        system,
        mut messages,
        tools,
        cwd,
        thinking,
        max_steps,
        skills,
        extensions,
        web,
        mut mcp,
        snapshots,
        capture_snapshots,
    } = req;

    let mut result = AgentResult {
        new_messages: Vec::new(),
        steps: Vec::new(),
        mcp: McpRegistry::new(),
        total_usage: Usage::default(),
        error: None,
        cancelled: false,
    };

    let mut step_index = 0usize;
    for _ in 0..max_steps.max(1) {
        if cancel.load(Ordering::SeqCst) {
            result.cancelled = true;
            break;
        }
        // Snapshot A: immediately before the model call.
        let before: Option<Snapshot> = if capture_snapshots {
            snapshots.as_ref().and_then(|s| s.capture().ok())
        } else {
            None
        };

        let chat = ChatRequest {
            model: model.clone(),
            system: Some(system.clone()),
            messages: messages.clone(),
            tools: tools.clone(),
            max_tokens: None,
            thinking,
            temperature: None,
        };
        let mut builder = MessageBuilder::default();
        let mut stream_error: Option<String> = None;
        {
            let tx2 = tx.clone();
            let cancel2 = cancel.clone();
            let res = chat.stream(&provider, &mut |ev| {
                if cancel2.load(Ordering::SeqCst) {
                    return;
                }
                match &ev {
                    StreamEvent::TextDelta(t) => {
                        let _ = tx2.send(AgentEvent::TextDelta(t.clone()));
                    }
                    StreamEvent::ThinkingDelta(t) => {
                        let _ = tx2.send(AgentEvent::ThinkingDelta(t.clone()));
                    }
                    StreamEvent::Failed(e) => {
                        let _ = tx2.send(AgentEvent::Error(e.clone()));
                    }
                    _ => {}
                }
                builder.apply(ev);
            });
            if let Err(e) = res {
                stream_error = Some(format!("{e:#}"));
            }
        }

        let usage = builder.usage;
        let stop = builder.stop;
        let assistant = builder.finish(Role::Assistant);
        if assistant.content.is_empty() && stream_error.is_some() {
            result.error = stream_error.clone();
            let _ = tx.send(AgentEvent::Error(stream_error.unwrap()));
            let _ = tx.send(AgentEvent::Done);
            break;
        }
        result.total_usage.input_tokens += usage.input_tokens;
        result.total_usage.output_tokens += usage.output_tokens;
        messages.push(assistant.clone());
        result.new_messages.push(assistant.clone());

        let tool_calls = assistant.tool_uses();
        let run_tools = !tool_calls.is_empty() && stop != Some(StopReason::Error);
        let mut tool_messages: Vec<Message> = Vec::new();
        if run_tools {
            for (id, name, input) in tool_calls {
                if cancel.load(Ordering::SeqCst) {
                    result.cancelled = true;
                    break;
                }
                let _ = tx.send(AgentEvent::ToolStart {
                    name: name.clone(),
                    input: input.clone(),
                });

                // Pre-tool hook: a non-zero exit vetoes the call.
                let pre_payload = json!({
                    "event": "tool_call", "session_id": session_id, "cwd": cwd,
                    "tool": name, "arguments": input
                });
                let pre =
                    extensions::run_hooks(&extensions, HookEvent::ToolCall, &pre_payload, &cwd);
                let veto = pre.iter().find(|o| !o.ok);

                let outcome = if let Some(v) = veto {
                    tools::ToolOutcome::err(format!(
                        "denied by extension {}: {}",
                        v.hook,
                        if v.message().is_empty() {
                            format!("exit {:?}", v.exit_code)
                        } else {
                            v.message()
                        }
                    ))
                } else {
                    let mut rt = ToolRuntime {
                        cwd: &cwd,
                        skills: &skills,
                        web: &web,
                        mcp: &mut mcp,
                    };
                    tools::dispatch(&name, &input, &mut rt)
                };

                let post_payload = json!({
                    "event": "tool_result", "session_id": session_id, "cwd": cwd,
                    "tool": name, "arguments": input,
                    "is_error": outcome.is_error, "result": outcome.content
                });
                let _ =
                    extensions::run_hooks(&extensions, HookEvent::ToolResult, &post_payload, &cwd);

                let _ = tx.send(AgentEvent::ToolEnd {
                    name: name.clone(),
                    ok: !outcome.is_error,
                    output: outcome.content.clone(),
                });

                tool_messages.push(Message {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: id,
                        content: outcome.content,
                        is_error: outcome.is_error,
                    }],
                });
            }
        }

        // Snapshot B: when the step reaches a recorded success or failure,
        // after any tool calls that the step performed have run.
        let after: Option<Snapshot> = if capture_snapshots {
            snapshots.as_ref().and_then(|s| s.capture().ok())
        } else {
            None
        };
        let changed = match (&snapshots, &before, &after) {
            (Some(s), a, b) => s.changed_paths(a.as_ref(), b.as_ref()).unwrap_or_default(),
            _ => Vec::new(),
        };
        result.steps.push(StepSnapshot {
            entry_id: String::new(),
            before: before.clone(),
            after: after.clone(),
            changed,
        });
        let _ = tx.send(AgentEvent::StepFinished {
            index: step_index,
            message: assistant.clone(),
            usage,
        });
        step_index += 1;

        for m in &tool_messages {
            messages.push(m.clone());
            result.new_messages.push(m.clone());
        }
        if result.cancelled || !run_tools {
            break;
        }
    }

    // Agent-end hook.
    let end_payload = json!({
        "event": "agent_end", "session_id": session_id, "cwd": cwd,
        "messages": result.new_messages.len(),
        "error": result.error,
    });
    for outcome in extensions::run_hooks(&extensions, HookEvent::AgentEnd, &end_payload, &cwd) {
        if !outcome.message().is_empty() {
            let _ = tx.send(AgentEvent::Notice(format!(
                "[{}] {}",
                outcome.hook,
                outcome.message()
            )));
        }
    }

    result.mcp = mcp;
    let _ = tx.send(AgentEvent::Done);
    result
}

/// Append a turn's new messages to the session and record step snapshots.
pub fn commit_turn(session: &mut Session, res: &AgentResult) {
    let mut step_i = 0usize;
    for m in &res.new_messages {
        let entry_id = session.append_message(m.clone()).unwrap_or_default();
        if m.role == Role::Assistant {
            if let Some(step) = res.steps.get(step_i) {
                let data = serde_json::json!({
                    "step_entry_id": entry_id,
                    "before": step.before,
                    "after": step.after,
                    "changed": step.changed,
                });
                // The snapshot entry stays on the active branch so rollback can
                // attribute changed paths to the assistant step that produced them.
                let _ = session.append(crate::session::Entry::custom(
                    "snapshot",
                    data,
                    Some(&entry_id),
                ));
            }
            step_i += 1;
        }
    }
    session.write_leaf_state();
}
