//! Context compaction: LLM summarization and bitmap-frame compaction.
//!
//! Bitmap-frame compaction uses [`oxi_snapcompact`] (the Rust port of omp's
//! snapcompact): discarded history is rendered into dense PNG frames that
//! vision-capable models read back directly, with no extra LLM call.

use anyhow::{Result, anyhow};

use crate::provider::{ChatRequest, Provider};
use crate::types::{ContentBlock, Message, Role, StopReason, StreamEvent, Usage, estimate_tokens};

pub const COMPACT_SYSTEM_PROMPT: &str = "\
You are compacting a coding-assistant conversation so the work can continue in a smaller context.
Write a dense, factual summary that preserves:
- the user's goal, constraints and explicit preferences
- decisions made and why
- files read or modified (exact paths) and what changed
- commands run and their important output
- open problems, failing tests and next steps
Use short bullet lists and headings. Do not invent information. Reply with the summary only.";

pub fn build_transcript(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        match m.role {
            Role::User => {
                out.push_str("User: ");
                out.push_str(&m.text());
                out.push('\n');
            }
            Role::Assistant => {
                out.push_str("Assistant: ");
                let t = m.text();
                if !t.trim().is_empty() {
                    out.push_str(&t);
                }
                for (_, name, input) in m.tool_uses() {
                    out.push_str(&format!("\n[Tool call: {name} {}]", truncate_json(&input)));
                }
                out.push('\n');
            }
            Role::Tool => {
                for b in &m.content {
                    if let ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } = b
                    {
                        out.push_str(&format!(
                            "Tool({tool_use_id}): {}\n",
                            content.replace('\n', " ")
                        ));
                    }
                }
            }
            Role::System => {
                if !out.is_empty() {
                    out.push_str("Context: ");
                    out.push_str(&m.text());
                    out.push('\n');
                }
            }
        }
    }
    out
}

fn truncate_json(v: &serde_json::Value) -> String {
    let s = v.to_string();
    if s.chars().count() > 400 {
        s.chars().take(400).collect::<String>() + "…"
    } else {
        s
    }
}

/// Ask the model for a compaction summary.
pub fn summarize(
    provider: &Provider,
    model: crate::provider::ModelInfo,
    messages: &[Message],
    instructions: Option<&str>,
    thinking: crate::config::ThinkingLevel,
) -> Result<String> {
    let transcript = build_transcript(messages);
    let mut user = String::from("Summarize the conversation below.\n\n");
    if let Some(i) = instructions {
        if !i.trim().is_empty() {
            user.push_str(&format!(
                "Additional instructions for the summary:\n{}\n\n",
                i.trim()
            ));
        }
    }
    user.push_str("<conversation>\n");
    user.push_str(&transcript);
    user.push_str("\n</conversation>\n");
    let req = ChatRequest {
        model,
        system: Some(COMPACT_SYSTEM_PROMPT.to_string()),
        messages: vec![Message::user(user)],
        tools: Vec::new(),
        max_tokens: Some(4096),
        thinking,
        temperature: Some(0.2),
    };
    let mut text = String::new();
    let mut err: Option<String> = None;
    req.stream(provider, &mut |ev| match ev {
        StreamEvent::TextDelta(t) => text.push_str(&t),
        StreamEvent::Failed(e) => err = Some(e),
        _ => {}
    })?;
    if let Some(e) = err {
        return Err(anyhow!(e));
    }
    if text.trim().is_empty() {
        return Err(anyhow!("model returned an empty summary"));
    }
    Ok(text.trim().to_string())
}

/// One rendered bitmap frame.
#[derive(Debug, Clone)]
pub struct CompactFrame {
    pub index: u32,
    pub png: Vec<u8>,
    pub source_start: usize,
    pub source_end: usize,
}

#[derive(Debug, Clone)]
pub struct SnapCompactOutcome {
    pub lead_in: String,
    pub source_text: String,
    pub shape: String,
    pub frames: Vec<CompactFrame>,
}

/// Render discarded history into bitmap frames with `oxi-snapcompact`.
pub fn snapcompact(
    transcript: &str,
    model_id: &str,
    max_frames: u32,
) -> Result<SnapCompactOutcome> {
    let prepared = oxi_snapcompact::prepare(transcript, 2_000, 400_000);
    let options = oxi_snapcompact::CompactOptions {
        model_id: model_id.to_string(),
        max_frames,
        shape: None,
    };
    let result = oxi_snapcompact::compact(&prepared, &options);
    let frames: Vec<CompactFrame> = result
        .frames
        .iter()
        .map(|f| CompactFrame {
            index: f.index,
            png: f.bytes.clone(),
            source_start: f.source_start,
            source_end: f.source_end,
        })
        .collect();
    if frames.is_empty() {
        return Err(anyhow!("snapcompact produced no frames"));
    }
    Ok(SnapCompactOutcome {
        lead_in: result.summary.clone(),
        source_text: result.source_text.clone(),
        shape: result.shape.name.to_string(),
        frames,
    })
}

/// Estimate tokens for messages.
pub fn tokens_of(messages: &[Message]) -> u64 {
    messages
        .iter()
        .map(|m| {
            m.content
                .iter()
                .map(|b| match b {
                    ContentBlock::Text { text } => estimate_tokens(text),
                    ContentBlock::Thinking { thinking } => estimate_tokens(thinking),
                    ContentBlock::ToolUse { input, .. } => estimate_tokens(&input.to_string()),
                    ContentBlock::ToolResult { content, .. } => estimate_tokens(content),
                    ContentBlock::Image { .. } => 1200,
                })
                .sum::<u64>()
        })
        .sum()
}

/// Convenience wrapper returning the summary plus a `Usage` report.
pub fn summarize_with_usage(
    provider: &Provider,
    model: crate::provider::ModelInfo,
    messages: &[Message],
    instructions: Option<&str>,
    thinking: crate::config::ThinkingLevel,
) -> Result<(String, Usage, StopReason)> {
    let summary = summarize(provider, model, messages, instructions, thinking)?;
    Ok((summary, Usage::default(), StopReason::EndTurn))
}
