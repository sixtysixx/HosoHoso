//! Session storage: append-only JSONL files whose entries form a tree via
//! `id` / `parentId`, enabling in-place branching without new files.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::paths;
use crate::types::{Message, Role, estimate_tokens};
use crate::util;

pub const SESSION_VERSION: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    #[serde(rename = "type")]
    pub kind: String,
    pub id: String,
    pub version: u32,
    pub cwd: String,
    pub timestamp: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Entry {
    #[serde(rename = "type")]
    pub kind: String,
    pub id: String,
    #[serde(rename = "parentId", default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub timestamp: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_kept_entry_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_before: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
}

impl Entry {
    fn base(kind: &str, parent: Option<&str>) -> Entry {
        Entry {
            kind: kind.to_string(),
            id: new_entry_id(),
            parent_id: parent.map(|s| s.to_string()),
            timestamp: util::now_iso(),
            ..Default::default()
        }
    }
    pub fn message(msg: Message, parent: Option<&str>) -> Entry {
        Entry {
            message: Some(msg),
            ..Entry::base("message", parent)
        }
    }
    pub fn model_change(model: &str, parent: Option<&str>) -> Entry {
        Entry {
            model: Some(model.to_string()),
            ..Entry::base("model_change", parent)
        }
    }
    pub fn thinking_change(thinking: &str, parent: Option<&str>) -> Entry {
        Entry {
            thinking: Some(thinking.to_string()),
            ..Entry::base("thinking_change", parent)
        }
    }
    pub fn session_name(name: &str, parent: Option<&str>) -> Entry {
        Entry {
            name: Some(name.to_string()),
            ..Entry::base("session_name", parent)
        }
    }
    pub fn compaction(
        summary: &str,
        first_kept: Option<&str>,
        tokens_before: u64,
        parent: Option<&str>,
    ) -> Entry {
        Entry {
            summary: Some(summary.to_string()),
            first_kept_entry_id: first_kept.map(|s| s.to_string()),
            tokens_before: Some(tokens_before),
            ..Entry::base("compaction", parent)
        }
    }
    pub fn branch_summary(summary: &str, parent: Option<&str>) -> Entry {
        Entry {
            summary: Some(summary.to_string()),
            ..Entry::base("branch_summary", parent)
        }
    }
    pub fn custom(custom_type: &str, data: Value, parent: Option<&str>) -> Entry {
        Entry {
            custom_type: Some(custom_type.to_string()),
            data: Some(data),
            ..Entry::base("custom", parent)
        }
    }

    pub fn preview(&self) -> String {
        match self.kind.as_str() {
            "message" => match &self.message {
                Some(m) => {
                    let label = match m.role {
                        Role::User => "user",
                        Role::Assistant => "assistant",
                        Role::System => "system",
                        Role::Tool => "tool",
                    };
                    let body = m.text();
                    let body = if body.trim().is_empty() {
                        let tools: Vec<String> =
                            m.tool_uses().into_iter().map(|(_, n, _)| n).collect();
                        if tools.is_empty() {
                            "(no text)".to_string()
                        } else {
                            format!("→ tools: {}", tools.join(", "))
                        }
                    } else {
                        util::first_line(&body, 70)
                    };
                    format!("{label}: {body}")
                }
                None => "message".into(),
            },
            "compaction" => format!(
                "[compaction] {}",
                util::first_line(self.summary.as_deref().unwrap_or(""), 60)
            ),
            "session_name" => format!("[name] {}", self.name.clone().unwrap_or_default()),
            "model_change" => format!("[model] {}", self.model.clone().unwrap_or_default()),
            "thinking_change" => {
                format!("[thinking] {}", self.thinking.clone().unwrap_or_default())
            }
            "branch_summary" => "[branch summary]".into(),
            "custom" => format!(
                "[{}]",
                self.custom_type.clone().unwrap_or_else(|| "custom".into())
            ),
            other => format!("[{other}]"),
        }
    }
}

fn new_entry_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..8].to_string()
}

#[derive(Debug, Clone)]
pub struct Session {
    pub header: Header,
    pub entries: Vec<Entry>,
    pub leaf: Option<String>,
    pub path: PathBuf,
    /// Set when the leaf is not the last entry in the file (branch switch).
    pub leaf_persisted: bool,
}

impl Session {
    pub fn new(cwd: &Path) -> Self {
        let id = uuid::Uuid::new_v4().to_string();
        let dir = paths::session_dir_for(cwd);
        let stamp = util::now_iso().replace([':', '.'], "-");
        let path = dir.join(format!("{stamp}_{id}.jsonl"));
        Session {
            header: Header {
                kind: "session".into(),
                id,
                version: SESSION_VERSION,
                cwd: cwd.to_string_lossy().to_string(),
                timestamp: util::now_iso(),
                name: None,
                model: None,
                thinking: None,
                parent_session: None,
            },
            entries: Vec::new(),
            leaf: None,
            path,
            leaf_persisted: true,
        }
    }

    /// Create a session and persist its header immediately.
    pub fn create(cwd: &Path) -> Result<Self> {
        let s = Session::new(cwd);
        s.persist_header()?;
        Ok(s)
    }

    fn persist_header(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut line = serde_json::to_string(&self.header)?;
        line.push('\n');
        std::fs::write(&self.path, line)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading session {}", path.display()))?;
        let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
        let first = lines.next().ok_or_else(|| anyhow!("empty session file"))?;
        let header: Header = serde_json::from_str(first)
            .with_context(|| format!("parsing session header in {}", path.display()))?;
        if header.kind != "session" {
            bail!("{} is not a HosoHarness session file", path.display());
        }
        let mut entries = Vec::new();
        for line in lines {
            match serde_json::from_str::<Entry>(line) {
                Ok(e) => entries.push(e),
                Err(_) => continue, // tolerate future entry types
            }
        }
        let leaf = entries.last().map(|e| e.id.clone());
        let mut s = Session {
            header,
            entries,
            leaf,
            path: path.to_path_buf(),
            leaf_persisted: true,
        };
        if let Some(saved) = s.read_leaf_state() {
            if saved.is_some() && s.entries.iter().any(|e| Some(&e.id) == saved.as_ref()) {
                s.leaf = saved;
                s.leaf_persisted = false;
            }
        }
        Ok(s)
    }

    fn state_path(&self) -> PathBuf {
        let mut p = self.path.clone();
        let name = format!(
            "{}.state.json",
            p.file_name().and_then(|n| n.to_str()).unwrap_or("session")
        );
        p.set_file_name(name);
        p
    }

    fn read_leaf_state(&self) -> Option<Option<String>> {
        let raw = std::fs::read_to_string(self.state_path()).ok()?;
        let v: Value = serde_json::from_str(&raw).ok()?;
        Some(
            v.get("leaf")
                .and_then(|l| l.as_str())
                .map(|s| s.to_string()),
        )
    }

    pub fn write_leaf_state(&mut self) {
        // The sidecar only records a leaf that differs from the newest entry
        // (i.e. after branch navigation); appending resets it to the last entry.
        let at_tail = self
            .entries
            .last()
            .map(|e| Some(&e.id) == self.leaf.as_ref())
            .unwrap_or(true);
        if at_tail {
            let _ = std::fs::remove_file(self.state_path());
        } else {
            let payload = serde_json::json!({ "leaf": self.leaf });
            let _ = std::fs::write(
                self.state_path(),
                serde_json::to_string(&payload).unwrap_or_default(),
            );
        }
        self.leaf_persisted = true;
    }

    pub fn append(&mut self, entry: Entry) -> Result<String> {
        let id = entry.id.clone();
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let line = serde_json::to_string(&entry)?;
        use std::io::Write;
        let fresh = !self.path.exists();
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        if fresh {
            // The header must come first in the JSONL file.
            let mut header_line = serde_json::to_string(&self.header)?;
            header_line.push('\n');
            f.write_all(header_line.as_bytes())?;
        }
        writeln!(f, "{line}")?;
        self.entries.push(entry);
        self.leaf = Some(id.clone());
        self.leaf_persisted = true;
        // The leaf is the newest entry again, so any branch marker is stale.
        let _ = std::fs::remove_file(self.state_path());
        Ok(id)
    }

    pub fn append_message(&mut self, msg: Message) -> Result<String> {
        let parent = self.leaf.clone();
        let e = Entry::message(msg, parent.as_deref());
        self.append(e)
    }

    pub fn parent_of(&mut self) -> Option<String> {
        self.leaf_entry().and_then(|e| e.parent_id.clone())
    }

    pub fn leaf_entry(&self) -> Option<&Entry> {
        let id = self.leaf.as_ref()?;
        self.entries.iter().find(|e| &e.id == id)
    }

    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Entries from the root to the active leaf.
    pub fn active_chain(&self) -> Vec<&Entry> {
        let Some(leaf) = &self.leaf else {
            return Vec::new();
        };
        let mut chain = Vec::new();
        let mut cur = Some(leaf.clone());
        let mut guard = 0;
        while let Some(id) = cur {
            guard += 1;
            if guard > 10_000 {
                break;
            }
            let Some(e) = self.entries.iter().find(|e| e.id == id) else {
                break;
            };
            chain.push(e);
            cur = e.parent_id.clone();
        }
        chain.reverse();
        chain
    }

    /// Active conversation messages, honoring compaction and model switches.
    pub fn messages(&self) -> Vec<Message> {
        self.messages_for(false)
    }

    /// Like [`Session::messages`], but when `vision` is true, bitmap frames
    /// saved by snapcompact are inlined as image blocks after the summary.
    pub fn messages_for(&self, vision: bool) -> Vec<Message> {
        let chain = self.active_chain();
        let mut out: Vec<Message> = Vec::new();
        for (ci, e) in chain.iter().enumerate() {
            let _ = ci;
            match e.kind.as_str() {
                "message" => {
                    if let Some(m) = &e.message {
                        out.push(m.clone());
                    }
                }
                "compaction" => {
                    let summary = e.summary.clone().unwrap_or_default();
                    // Keep messages produced by entries at/after the boundary entry.
                    let drop_count = match e.first_kept_entry_id.as_ref() {
                        Some(keep) => match chain.iter().position(|c| &c.id == keep) {
                            Some(bi) => chain[..bi].iter().filter(|c| c.kind == "message").count(),
                            None => out.len(),
                        },
                        None => out.len(),
                    };
                    let drop_count = drop_count.min(out.len());
                    out.drain(..drop_count);
                    // The summary takes the place of the dropped turns, ahead of kept messages.
                    out.insert(
                        0,
                        Message::system(format!(
                            "{}\n\n(Conversation compacted. This summary replaces earlier turns.)",
                            summary.trim()
                        )),
                    );
                    if vision {
                        if let Some(frames) = e
                            .data
                            .as_ref()
                            .and_then(|d| d.get("frames"))
                            .and_then(|f| f.as_array())
                        {
                            let mut images = Vec::new();
                            for fr in frames {
                                if let Some(p) = fr.get("path").and_then(|p| p.as_str()) {
                                    if let Ok(bytes) = std::fs::read(p) {
                                        images.push(crate::types::ContentBlock::Image {
                                            media_type: "image/png".into(),
                                            data: crate::attachments::base64(&bytes),
                                        });
                                    }
                                }
                            }
                            if !images.is_empty() {
                                out.push(Message::system(
                                    "Bitmap frames of the compacted history follow; read them if the summary is not enough.",
                                ));
                                out.push(Message {
                                    role: Role::User,
                                    content: images,
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    pub fn last_assistant_text(&self) -> Option<String> {
        self.active_chain()
            .into_iter()
            .rev()
            .find(|e| {
                e.kind == "message"
                    && e.message
                        .as_ref()
                        .map(|m| m.role == Role::Assistant)
                        .unwrap_or(false)
            })
            .and_then(|e| e.message.as_ref().map(|m| m.text()))
            .filter(|t| !t.trim().is_empty())
    }

    pub fn set_name(&mut self, name: &str) -> Result<()> {
        let parent = self.leaf.clone();
        let e = Entry::session_name(name, parent.as_deref());
        self.append(e)?;
        self.header.name = Some(name.to_string());
        self.rewrite_header()?;
        Ok(())
    }

    pub fn current_name(&self) -> Option<String> {
        let name = self
            .active_chain()
            .into_iter()
            .rev()
            .find(|e| e.kind == "session_name")
            .and_then(|e| e.name.clone());
        name.or_else(|| self.header.name.clone())
    }

    fn rewrite_header(&self) -> Result<()> {
        let raw = std::fs::read_to_string(&self.path)?;
        let mut lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();
        if lines.is_empty() {
            return Ok(());
        }
        lines[0] = serde_json::to_string(&self.header)?;
        let mut content = lines.join("\n");
        content.push('\n');
        std::fs::write(&self.path, content)?;
        Ok(())
    }

    pub fn set_model(&mut self, model: &str) -> Result<()> {
        let parent = self.leaf.clone();
        let e = Entry::model_change(model, parent.as_deref());
        self.append(e)?;
        self.header.model = Some(model.to_string());
        self.rewrite_header()
    }

    pub fn set_thinking(&mut self, thinking: &str) -> Result<()> {
        let parent = self.leaf.clone();
        let e = Entry::thinking_change(thinking, parent.as_deref());
        self.append(e)?;
        self.header.thinking = Some(thinking.to_string());
        self.rewrite_header()
    }

    /// Latest model/thinking overrides on the active branch.
    pub fn current_model(&self) -> Option<String> {
        self.active_chain()
            .into_iter()
            .rev()
            .find_map(|e| {
                if e.kind == "model_change" {
                    e.model.clone()
                } else {
                    None
                }
            })
            .or_else(|| self.header.model.clone())
    }

    pub fn current_thinking(&self) -> Option<String> {
        self.active_chain()
            .into_iter()
            .rev()
            .find_map(|e| {
                if e.kind == "thinking_change" {
                    e.thinking.clone()
                } else {
                    None
                }
            })
            .or_else(|| self.header.thinking.clone())
    }

    pub fn stats(&self) -> SessionStats {
        let msgs = self.messages();
        let tokens: u64 = msgs
            .iter()
            .map(|m| {
                m.content
                    .iter()
                    .map(|b| match b {
                        crate::types::ContentBlock::Text { text } => estimate_tokens(text),
                        crate::types::ContentBlock::Thinking { thinking } => {
                            estimate_tokens(thinking)
                        }
                        crate::types::ContentBlock::ToolUse { input, .. } => {
                            estimate_tokens(&input.to_string())
                        }
                        crate::types::ContentBlock::ToolResult { content, .. } => {
                            estimate_tokens(content)
                        }
                        crate::types::ContentBlock::Image { .. } => 1200,
                    })
                    .sum::<u64>()
            })
            .sum();
        SessionStats {
            id: self.header.id.clone(),
            name: self.current_name().unwrap_or_default(),
            cwd: self.header.cwd.clone(),
            path: self.path.clone(),
            created: self.header.timestamp.clone(),
            entries: self.entries.len(),
            active_entries: self.active_chain().len(),
            messages: msgs.len(),
            tokens_estimate: tokens,
            model: self.current_model(),
        }
    }

    /// New session containing the branch up to (and excluding) `entry_id`.
    pub fn fork_before(&self, entry_id: &str) -> Result<Session> {
        let target = self
            .entry(entry_id)
            .ok_or_else(|| anyhow!("no entry with id {entry_id}"))?;
        // Collect the chain from root to the parent of target.
        let mut chain_ids: Vec<String> = Vec::new();
        let mut cur = target.parent_id.clone();
        while let Some(id) = cur {
            chain_ids.push(id.clone());
            cur = self.entry(&id).and_then(|e| e.parent_id.clone());
        }
        chain_ids.reverse();
        let entries: Vec<Entry> = chain_ids
            .iter()
            .filter_map(|id| self.entry(id).cloned())
            .collect();
        let mut new = Session::new(Path::new(&self.header.cwd));
        new.header.parent_session = Some(self.header.id.clone());
        new.header.name = self.current_name();
        new.header.model = self.header.model.clone();
        if let Some(parent) = new.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut content = serde_json::to_string(&new.header)?;
        content.push('\n');
        for e in &entries {
            content.push_str(&serde_json::to_string(e)?);
            content.push('\n');
        }
        std::fs::write(&new.path, content)?;
        new.entries = entries;
        new.leaf = new.entries.last().map(|e| e.id.clone());
        Ok(new)
    }

    /// Duplicate the current session at its current position into a new file.
    pub fn clone_current(&self) -> Result<Session> {
        let chain: Vec<Entry> = self.active_chain().into_iter().cloned().collect();
        let mut new = Session::new(Path::new(&self.header.cwd));
        new.header.parent_session = Some(self.header.id.clone());
        new.header.name = self.current_name();
        new.header.model = self.header.model.clone();
        if let Some(parent) = new.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut content = serde_json::to_string(&new.header)?;
        content.push('\n');
        for e in &chain {
            content.push_str(&serde_json::to_string(e)?);
            content.push('\n');
        }
        std::fs::write(&new.path, content)?;
        new.entries = chain;
        new.leaf = new.entries.last().map(|e| e.id.clone());
        Ok(new)
    }

    /// Switch the active leaf to another entry (tree navigation).
    pub fn checkout(&mut self, entry_id: &str) -> Result<()> {
        if self.entry(entry_id).is_none() {
            bail!("no entry with id {entry_id}");
        }
        self.leaf = Some(entry_id.to_string());
        self.write_leaf_state();
        Ok(())
    }

    /// Append a compaction entry and move the leaf to it.
    pub fn append_compaction(
        &mut self,
        summary: &str,
        first_kept: Option<&str>,
        tokens_before: u64,
    ) -> Result<String> {
        let parent = self.leaf.clone();
        let e = Entry::compaction(summary, first_kept, tokens_before, parent.as_deref());
        self.append(e)
    }

    /// Render the session tree for `/tree`.
    pub fn render_tree(&self) -> String {
        let mut out = String::new();
        let roots: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| e.parent_id.is_none())
            .collect();
        for r in roots {
            self.render_branch(r, 0, &mut out, &mut Vec::new());
        }
        out
    }

    fn render_branch(&self, e: &Entry, depth: usize, out: &mut String, seen: &mut Vec<String>) {
        if seen.contains(&e.id) {
            return;
        }
        seen.push(e.id.clone());
        let active = self.active_chain().iter().any(|c| c.id == e.id);
        let marker = if Some(&e.id) == self.leaf.as_ref() {
            "●"
        } else if active {
            "○"
        } else {
            "·"
        };
        out.push_str(&format!(
            "{}{} {} · {}\n",
            "  ".repeat(depth),
            marker,
            e.id,
            e.preview()
        ));
        for child in self
            .entries
            .iter()
            .filter(|c| c.parent_id.as_deref() == Some(e.id.as_str()))
        {
            self.render_branch(child, depth + 1, out, seen);
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionStats {
    pub id: String,
    pub name: String,
    pub cwd: String,
    pub path: PathBuf,
    pub created: String,
    pub entries: usize,
    pub active_entries: usize,
    pub messages: usize,
    pub tokens_estimate: u64,
    pub model: Option<String>,
}

impl SessionStats {
    pub fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("Session:   {}\n", self.id));
        s.push_str(&format!(
            "Name:      {}\n",
            if self.name.is_empty() {
                "(unnamed)"
            } else {
                &self.name
            }
        ));
        s.push_str(&format!("Directory: {}\n", self.cwd));
        s.push_str(&format!("File:      {}\n", self.path.display()));
        s.push_str(&format!("Created:   {}\n", util::pretty_ts(&self.created)));
        s.push_str(&format!(
            "Entries:   {} ({} on active branch)\n",
            self.entries, self.active_entries
        ));
        s.push_str(&format!("Messages:  {}\n", self.messages));
        s.push_str(&format!("Tokens:    ~{}\n", self.tokens_estimate));
        s.push_str(&format!(
            "Model:     {}\n",
            self.model.clone().unwrap_or_else(|| "(none)".into())
        ));
        s
    }
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub path: PathBuf,
    pub id: String,
    pub name: Option<String>,
    pub cwd: String,
    pub timestamp: String,
    pub messages: usize,
    pub preview: String,
}

/// List sessions for a working directory, most recent first.
pub fn list_sessions(cwd: &Path) -> Vec<SessionSummary> {
    let dir = paths::session_dir_for(cwd);
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }
        if let Ok(s) = Session::load(&p) {
            let st = s.stats();
            out.push(SessionSummary {
                path: p.clone(),
                id: s.header.id.clone(),
                name: s.current_name(),
                cwd: s.header.cwd.clone(),
                timestamp: s.header.timestamp.clone(),
                messages: st.messages,
                preview: s
                    .messages()
                    .iter()
                    .find(|m| m.role == Role::User)
                    .map(|m| util::shorten(&m.text(), 60))
                    .unwrap_or_default(),
            });
        }
    }
    out.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    out
}

/// Import a JSONL session file, preserving its id and working directory.
pub fn import_session(src: &Path) -> Result<Session> {
    let session = match Session::load(src) {
        Ok(s) => s,
        Err(native_err) => {
            if crate::omp_import::looks_like_omp_session(src) {
                return crate::omp_import::import_omp_session(src)
                    .with_context(|| format!("importing omp/pi session {}", src.display()));
            }
            if crate::claude_import::looks_like_claude_session(src) {
                return crate::claude_import::import_claude_session(src)
                    .with_context(|| format!("importing Claude Code session {}", src.display()));
            }
            if crate::codex_import::looks_like_codex_session(src) {
                return crate::codex_import::import_codex_session(src)
                    .with_context(|| format!("importing Codex session {}", src.display()));
            }
            return Err(native_err).with_context(|| format!("importing {}", src.display()));
        }
    };
    let dest_dir = paths::session_dir_for(Path::new(&session.header.cwd));
    std::fs::create_dir_all(&dest_dir)?;
    let stamp = util::now_iso().replace([':', '.'], "-");
    let mut dest = dest_dir.join(format!("{stamp}_{}.jsonl", session.header.id));
    let mut n = 1;
    while dest.exists() {
        dest = dest_dir.join(format!("{stamp}_{}-{n}.jsonl", session.header.id));
        n += 1;
    }
    std::fs::copy(src, &dest)?;
    Session::load(&dest)
}
