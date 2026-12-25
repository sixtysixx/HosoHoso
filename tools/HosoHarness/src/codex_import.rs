//! Import OpenAI Codex CLI sessions (`~/.codex/sessions/**/rollout-*.jsonl`).
//!
//! Codex rollouts start with `session_meta` (id, cwd, timestamp) and then emit
//! `response_item` records: messages with input_text/output_text content,
//! `function_call` tool requests and `function_call_output` results. Reasoning
//! summaries are kept as thinking blocks. `event_msg` records mirror response
//! items and are skipped.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::omp_import::{ImportOptions, gen_id, write_converted_session};
use crate::paths;
use crate::session::{Entry, Header, SESSION_VERSION, Session};
use crate::types::{ContentBlock, Message, Role};
use crate::util;

/// Default Codex home: `~/.codex`.
pub fn default_source() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".codex"))
}

#[derive(Debug, Default)]
pub struct CodexReport {
    pub source: PathBuf,
    pub sessions: usize,
    pub skipped: usize,
    pub errors: Vec<String>,
}

impl CodexReport {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Imported Codex data from {}\n",
            self.source.display()
        ));
        out.push_str(&format!(
            "  Sessions      {} ({} skipped)\n",
            self.sessions, self.skipped
        ));
        for e in self.errors.iter().take(5) {
            out.push_str(&format!("  error: {e}\n"));
        }
        if self.errors.len() > 5 {
            out.push_str(&format!("  …and {} more errors\n", self.errors.len() - 5));
        }
        out
    }
}

/// Import Codex sessions from `src` (`~/.codex`, its `sessions/` directory, or
/// a single rollout JSONL file).
pub fn import_codex_dir_with(src: &Path, opts: ImportOptions) -> Result<CodexReport> {
    let src = paths::canonicalize_dir(src);
    paths::ensure_dirs().ok();
    let mut report = CodexReport {
        source: src.clone(),
        ..Default::default()
    };
    if src.is_file() {
        match import_codex_session(&src) {
            Ok(_) => report.sessions += 1,
            Err(e) => {
                report.skipped += 1;
                report.errors.push(format!("{}: {e:#}", src.display()));
            }
        }
        return Ok(report);
    }
    if !src.is_dir() {
        bail!("not a directory: {}", src.display());
    }
    if opts.sessions {
        let root = if src.join("sessions").is_dir() {
            src.join("sessions")
        } else {
            src.clone()
        };
        let mut files = Vec::new();
        collect_jsonl(&root, &mut files, 0);
        files.sort();
        for f in files {
            if !looks_like_codex_session(&f) {
                continue;
            }
            match import_codex_session(&f) {
                Ok(_) => report.sessions += 1,
                Err(e) => {
                    report.skipped += 1;
                    report.errors.push(format!("{}: {e:#}", f.display()));
                }
            }
        }
    }
    Ok(report)
}

fn collect_jsonl(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_jsonl(&p, out, depth + 1);
        } else if p.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            out.push(p);
        }
    }
}

/// True when the file begins with a Codex `session_meta` record.
pub fn looks_like_codex_session(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    for (i, line) in raw.lines().enumerate() {
        if i > 4 {
            break;
        }
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            if v.get("type").and_then(|t| t.as_str()) == Some("session_meta") {
                return true;
            }
        }
    }
    false
}

/// Import one Codex rollout file into the HosoHarness session store.
pub fn import_codex_session(src: &Path) -> Result<Session> {
    let session = convert_codex_session(src)?;
    write_converted_session(session)
}

pub fn convert_codex_session(src: &Path) -> Result<Session> {
    let raw = fs::read_to_string(src).with_context(|| format!("reading {}", src.display()))?;
    let values: Vec<Value> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();
    if values.is_empty() {
        bail!("empty session file");
    }
    let meta = values
        .iter()
        .find(|v| v.get("type").and_then(|t| t.as_str()) == Some("session_meta"))
        .and_then(|v| v.get("payload"))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("no Codex session_meta record"))?;
    let id = meta
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            src.file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
                .unwrap_or_else(gen_id)
        });
    let cwd = meta
        .get("cwd")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(".")
        .to_string();
    let timestamp = meta
        .get("timestamp")
        .or_else(|| values.iter().find_map(|v| v.get("timestamp")))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(util::now_iso);

    let mut entries: Vec<Entry> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut last_kept: Option<String> = None;
    let mut current_ts = timestamp.clone();

    let push_msg = |used: &mut HashSet<String>,
                    last_kept: &mut Option<String>,
                    entries: &mut Vec<Entry>,
                    msg: Message,
                    ts: &str| {
        let mut id = gen_id();
        while used.contains(&id) {
            id = gen_id();
        }
        used.insert(id.clone());
        let parent = last_kept.clone();
        entries.push(Entry {
            kind: "message".into(),
            id: id.clone(),
            parent_id: parent,
            timestamp: ts.to_string(),
            message: Some(msg),
            ..Default::default()
        });
        *last_kept = Some(id);
    };

    for v in &values {
        if let Some(ts) = v.get("timestamp").and_then(|t| t.as_str()) {
            current_ts = ts.to_string();
        }
        if v.get("type").and_then(|t| t.as_str()) != Some("response_item") {
            continue;
        }
        let Some(p) = v.get("payload") else { continue };
        let kind = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match kind {
            "message" => {
                let role = p.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                let blocks = convert_content(p.get("content"));
                if blocks.is_empty() {
                    continue;
                }
                let role = match role {
                    "assistant" => Role::Assistant,
                    "developer" | "system" => Role::System,
                    _ => Role::User,
                };
                push_msg(
                    &mut used,
                    &mut last_kept,
                    &mut entries,
                    Message {
                        role,
                        content: blocks,
                    },
                    &current_ts,
                );
            }
            "reasoning" => {
                let blocks = convert_content(p.get("summary"));
                let mut blocks = if blocks.is_empty() {
                    convert_content(p.get("content"))
                } else {
                    blocks
                };
                blocks = blocks
                    .into_iter()
                    .filter_map(|b| match b {
                        ContentBlock::Text { text } | ContentBlock::Thinking { thinking: text } => {
                            Some(ContentBlock::Thinking { thinking: text })
                        }
                        other => Some(other),
                    })
                    .collect();
                if blocks.is_empty() {
                    continue;
                }
                push_msg(
                    &mut used,
                    &mut last_kept,
                    &mut entries,
                    Message {
                        role: Role::Assistant,
                        content: blocks,
                    },
                    &current_ts,
                );
            }
            "function_call" | "custom_tool_call" => {
                let call_id = p
                    .get("call_id")
                    .or_else(|| p.get("id"))
                    .and_then(|i| i.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(gen_id);
                let name = p
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("tool")
                    .to_string();
                let input = p
                    .get("arguments")
                    .or_else(|| p.get("input"))
                    .cloned()
                    .map(|v| match v {
                        Value::String(s) => {
                            serde_json::from_str::<Value>(&s).unwrap_or(json!({ "input": s }))
                        }
                        other => other,
                    })
                    .unwrap_or_else(|| json!({}));
                let msg = Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolUse {
                        id: call_id,
                        name,
                        input,
                    }],
                };
                push_msg(&mut used, &mut last_kept, &mut entries, msg, &current_ts);
            }
            "function_call_output" | "custom_tool_call_output" => {
                let call_id = p
                    .get("call_id")
                    .and_then(|i| i.as_str())
                    .unwrap_or("")
                    .to_string();
                let text = match p.get("output") {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) => serde_json::to_string(v).unwrap_or_default(),
                    None => String::new(),
                };
                let is_error = p.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false);
                let msg = Message {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: call_id,
                        content: text,
                        is_error,
                    }],
                };
                push_msg(&mut used, &mut last_kept, &mut entries, msg, &current_ts);
            }
            _ => {}
        }
    }
    if entries.is_empty() {
        bail!("no messages in Codex session");
    }
    let leaf = entries.last().map(|e| e.id.clone());
    Ok(Session {
        header: Header {
            kind: "session".into(),
            id,
            version: SESSION_VERSION,
            cwd,
            timestamp,
            name: None,
            model: meta
                .get("model")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string()),
            thinking: None,
            parent_session: None,
        },
        entries,
        leaf,
        path: PathBuf::new(),
        leaf_persisted: true,
    })
}

fn convert_content(content: Option<&Value>) -> Vec<ContentBlock> {
    let mut out = Vec::new();
    match content {
        Some(Value::String(s)) => {
            if !s.is_empty() {
                out.push(ContentBlock::Text { text: s.clone() });
            }
        }
        Some(Value::Array(items)) => {
            for b in items {
                let kind = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match kind {
                    "input_text" | "output_text" | "text" | "summary_text" => {
                        if let Some(t) = b
                            .get("text")
                            .and_then(|t| t.as_str())
                            .filter(|t| !t.is_empty())
                        {
                            out.push(ContentBlock::Text {
                                text: t.to_string(),
                            });
                        }
                    }
                    "input_image" | "image" => {
                        if let Some(url) = b.get("image_url").and_then(|u| u.as_str()) {
                            if let Some((media, data)) = parse_data_url(url) {
                                out.push(ContentBlock::Image {
                                    media_type: media,
                                    data,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    out
}

fn parse_data_url(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media = meta.strip_suffix(";base64").unwrap_or(meta);
    if data.len() > 12_000_000 || media.is_empty() {
        return None;
    }
    Some((media.to_string(), data.to_string()))
}
