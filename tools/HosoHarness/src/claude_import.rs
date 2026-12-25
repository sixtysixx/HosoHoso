//! Import Claude Code sessions (`~/.claude/projects/**/*.jsonl`) and skills.
//!
//! Claude Code stores one JSONL file per session under an escaped project
//! directory. Lines are `{"type":"user"|"assistant", "message": {...},
//! "uuid": ..., "parentUuid": ..., "sessionId": ..., "cwd": ...}` with an
//! Anthropic-style content array (text / thinking / tool_use / tool_result).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::omp_import::{ImportOptions, gen_id, write_converted_session};
use crate::paths;
use crate::session::{Entry, Header, SESSION_VERSION, Session};
use crate::types::{ContentBlock, Message, Role};
use crate::util;

/// Default Claude Code sessions directory: `~/.claude/projects`.
pub fn default_source() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".claude").join("projects"))
}

#[derive(Debug, Default)]
pub struct ClaudeReport {
    pub source: PathBuf,
    pub sessions: usize,
    pub skipped: usize,
    pub skills: usize,
    pub errors: Vec<String>,
}

impl ClaudeReport {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Imported Claude Code data from {}\n",
            self.source.display()
        ));
        out.push_str(&format!(
            "  Sessions      {} ({} skipped)\n",
            self.sessions, self.skipped
        ));
        if self.skills > 0 {
            out.push_str(&format!("  Skills        {}\n", self.skills));
        }
        for e in self.errors.iter().take(5) {
            out.push_str(&format!("  error: {e}\n"));
        }
        if self.errors.len() > 5 {
            out.push_str(&format!("  …and {} more errors\n", self.errors.len() - 5));
        }
        out
    }
}

/// Import Claude Code sessions and skills from `src` (usually `~/.claude` or
/// its `projects` directory; a single JSONL file is also accepted).
pub fn import_claude_dir_with(src: &Path, opts: ImportOptions) -> Result<ClaudeReport> {
    let src = paths::canonicalize_dir(src);
    paths::ensure_dirs().ok();
    let mut report = ClaudeReport {
        source: src.clone(),
        ..Default::default()
    };
    if src.is_file() {
        match import_claude_session(&src) {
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
    // Skills live next to `projects/` in ~/.claude/skills.
    for base in [&src, src.parent().unwrap_or(&src)] {
        let skills = base.join("skills");
        if skills.is_dir() {
            report.skills += crate::omp_import::copy_skills_from(&skills).unwrap_or(0);
        }
    }
    if opts.sessions {
        let root = if src.join("projects").is_dir() {
            src.join("projects")
        } else {
            src.clone()
        };
        let mut files = Vec::new();
        collect_jsonl(&root, &mut files, 0);
        files.sort();
        for f in files {
            if !looks_like_claude_session(&f) {
                continue;
            }
            match import_claude_session(&f) {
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

/// True for a Claude Code session JSONL (lines have `type: user|assistant`
/// with a `message` object and session metadata such as `uuid`/`sessionId`).
pub fn looks_like_claude_session(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    for (i, line) in raw.lines().enumerate() {
        if i > 12 {
            break;
        }
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if matches!(kind, "user" | "assistant")
                && v.get("message").map(|m| m.is_object()).unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

/// Import one Claude Code session file into the HosoHarness session store.
pub fn import_claude_session(src: &Path) -> Result<Session> {
    let session = convert_claude_session(src)?;
    write_converted_session(session)
}

pub fn convert_claude_session(src: &Path) -> Result<Session> {
    let raw = fs::read_to_string(src).with_context(|| format!("reading {}", src.display()))?;
    let values: Vec<Value> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();
    if values.is_empty() {
        bail!("empty session file");
    }

    let mut session_id: Option<String> = None;
    let mut cwd: Option<String> = None;
    let mut timestamp: Option<String> = None;
    let mut summary: Option<String> = None;
    let mut model: Option<String> = None;

    for v in &values {
        if session_id.is_none() {
            session_id = v
                .get("sessionId")
                .and_then(|s| s.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
        }
        if cwd.is_none() {
            cwd = v
                .get("cwd")
                .and_then(|c| c.as_str())
                .filter(|c| !c.trim().is_empty())
                .map(|s| s.to_string());
        }
        if timestamp.is_none() {
            timestamp = v
                .get("timestamp")
                .and_then(|t| t.as_str())
                .filter(|t| !t.is_empty())
                .map(|s| s.to_string());
        }
        if summary.is_none() && v.get("type").and_then(|t| t.as_str()) == Some("summary") {
            summary = v
                .get("summary")
                .and_then(|s| s.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
        if model.is_none() {
            model = v
                .get("message")
                .and_then(|m| m.get("model"))
                .and_then(|m| m.as_str())
                .filter(|m| !m.is_empty())
                .map(|m| m.to_string());
        }
    }
    let id = session_id.unwrap_or_else(|| {
        src.file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
            .unwrap_or_else(gen_id)
    });
    let cwd = cwd.unwrap_or_else(|| ".".to_string());
    let timestamp = timestamp.unwrap_or_else(util::now_iso);

    let mut entries: Vec<Entry> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut id_map: std::collections::BTreeMap<String, Option<String>> =
        std::collections::BTreeMap::new();
    let mut last_kept: Option<String> = None;

    for v in &values {
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if !matches!(kind, "user" | "assistant") {
            continue;
        }
        let Some(msg) = v.get("message").and_then(convert_claude_message) else {
            continue;
        };
        if msg.content.is_empty() {
            continue;
        }
        let old_id = v
            .get("uuid")
            .and_then(|u| u.as_str())
            .unwrap_or("")
            .to_string();
        let parent = match v.get("parentUuid").and_then(|p| p.as_str()) {
            None => last_kept.clone(),
            Some(pid) => match id_map.get(pid) {
                Some(Some(id)) => Some(id.clone()),
                Some(None) => None,
                None => last_kept.clone(),
            },
        };
        let ts = v
            .get("timestamp")
            .and_then(|t| t.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                entries
                    .last()
                    .map(|e| e.timestamp.clone())
                    .unwrap_or_else(|| timestamp.clone())
            });
        let mut new_id = if old_id.is_empty() {
            gen_id()
        } else {
            old_id.clone()
        };
        while used.contains(&new_id) {
            new_id = gen_id();
        }
        used.insert(new_id.clone());
        if !old_id.is_empty() {
            id_map.insert(old_id, Some(new_id.clone()));
        }
        entries.push(Entry {
            kind: "message".into(),
            id: new_id.clone(),
            parent_id: parent,
            timestamp: ts,
            message: Some(msg),
            ..Default::default()
        });
        last_kept = Some(new_id);
    }
    if entries.is_empty() {
        bail!("no messages in Claude Code session");
    }
    let leaf = entries.last().map(|e| e.id.clone());
    Ok(Session {
        header: Header {
            kind: "session".into(),
            id,
            version: SESSION_VERSION,
            cwd,
            timestamp,
            name: summary,
            model,
            thinking: None,
            parent_session: None,
        },
        entries,
        leaf,
        path: PathBuf::new(),
        leaf_persisted: true,
    })
}

fn convert_claude_message(message: &Value) -> Option<Message> {
    let role = message
        .get("role")
        .and_then(|r| r.as_str())
        .unwrap_or("user");
    let content = message.get("content")?;
    let blocks = convert_claude_blocks(content);
    if blocks.is_empty() {
        return None;
    }
    let all_tool_results = blocks
        .iter()
        .all(|b| matches!(b, ContentBlock::ToolResult { .. }));
    let role = if all_tool_results {
        Role::Tool
    } else {
        match role {
            "assistant" => Role::Assistant,
            "system" => Role::System,
            _ => Role::User,
        }
    };
    Some(Message {
        role,
        content: blocks,
    })
}

fn convert_claude_blocks(content: &Value) -> Vec<ContentBlock> {
    let mut out = Vec::new();
    match content {
        Value::String(s) => {
            if !s.is_empty() {
                out.push(ContentBlock::text(s.clone()));
            }
        }
        Value::Array(items) => {
            for b in items {
                let kind = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match kind {
                    "text" => {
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
                    "thinking" => {
                        if let Some(t) = b
                            .get("thinking")
                            .or_else(|| b.get("text"))
                            .and_then(|t| t.as_str())
                            .filter(|t| !t.is_empty())
                        {
                            out.push(ContentBlock::Thinking {
                                thinking: t.to_string(),
                            });
                        }
                    }
                    "tool_use" => {
                        let id = b
                            .get("id")
                            .and_then(|i| i.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .unwrap_or_else(gen_id);
                        let name = b
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let input = b
                            .get("input")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({}));
                        out.push(ContentBlock::ToolUse { id, name, input });
                    }
                    "tool_result" => {
                        let id = b
                            .get("tool_use_id")
                            .and_then(|i| i.as_str())
                            .unwrap_or("")
                            .to_string();
                        let text = match b.get("content") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v
                                .as_array()
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                })
                                .unwrap_or_default(),
                            None => String::new(),
                        };
                        let is_error = b.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false);
                        out.push(ContentBlock::ToolResult {
                            tool_use_id: id,
                            content: text,
                            is_error,
                        });
                    }
                    "image" => {
                        // Claude Code images are base64 in source.data.
                        if let (Some(media), Some(data)) = (
                            b.get("source")
                                .and_then(|s| s.get("media_type"))
                                .and_then(|m| m.as_str()),
                            b.get("source")
                                .and_then(|s| s.get("data"))
                                .and_then(|d| d.as_str()),
                        ) {
                            if data.len() <= 12_000_000 {
                                out.push(ContentBlock::Image {
                                    media_type: media.to_string(),
                                    data: data.to_string(),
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
