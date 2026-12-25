//! Import opencode sessions from its SQLite database (`opencode.db`).
//!
//! opencode stores sessions in `session_v2`, ordered messages in
//! `session_message` and message content in `session_part` (reasoning, text,
//! tool). The importer converts each session into a HosoHarness JSONL session
//! (preserving message ids so compaction keep markers resolve).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OpenFlags, params};
use serde_json::{Value, json};

use crate::omp_import::{gen_id, write_converted_session};
use crate::paths;
use crate::session::{Entry, Header, SESSION_VERSION, Session};
use crate::types::{ContentBlock, Message, Role};
use crate::util;

#[derive(Debug, Clone)]
pub struct OpencodeOptions {
    pub sessions: bool,
}

impl Default for OpencodeOptions {
    fn default() -> Self {
        Self { sessions: true }
    }
}

/// Default opencode data directory: `~/.local/share/opencode`.
pub fn default_source() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".local").join("share").join("opencode"))
}

/// Default opencode config: `~/.config/opencode/opencode.json`.
pub fn default_config() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".config").join("opencode").join("opencode.json"))
}

#[derive(Debug, Default)]
pub struct OpencodeReport {
    pub source: PathBuf,
    pub sessions: usize,
    pub skipped: usize,
    pub errors: Vec<String>,
    pub providers: usize,
    pub auth_keys: usize,
    pub mcp_servers: usize,
}

impl OpencodeReport {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Imported opencode data from {}\n",
            self.source.display()
        ));
        out.push_str(&format!(
            "  Sessions      {} ({} skipped)\n",
            self.sessions, self.skipped
        ));
        if self.providers > 0 || self.mcp_servers > 0 {
            out.push_str(&format!(
                "  Providers     {} ({} key(s))\n  MCP servers   {}\n",
                self.providers, self.auth_keys, self.mcp_servers
            ));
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

/// Import opencode sessions (and config, when found) using default options.
pub fn import_opencode_dir(src: &Path) -> Result<OpencodeReport> {
    import_opencode_dir_with(src, OpencodeOptions::default(), None)
}

/// Import from `src` (the opencode data dir or a direct `opencode.db` path).
pub fn import_opencode_dir_with(
    src: &Path,
    opts: OpencodeOptions,
    config_path: Option<&Path>,
) -> Result<OpencodeReport> {
    let src = paths::canonicalize_dir(src);
    paths::ensure_dirs().ok();
    let db_path = if src.is_file() {
        src.clone()
    } else {
        src.join("opencode.db")
    };
    if !db_path.is_file() {
        bail!("no opencode.db found at {}", db_path.display());
    }
    let base = if src.is_file() {
        src.parent().unwrap_or(Path::new(".")).to_path_buf()
    } else {
        src.clone()
    };
    let mut report = OpencodeReport {
        source: base.clone(),
        ..Default::default()
    };

    let config = config_path.map(|p| p.to_path_buf()).or_else(default_config);
    if let Some(cfg) = config.filter(|p| p.is_file()) {
        import_opencode_config(&cfg, &mut report);
    }

    if opts.sessions {
        let conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("opening {}", db_path.display()))?;
        let _ = conn.busy_timeout(std::time::Duration::from_secs(5));
        import_sessions(&conn, &mut report);
    }
    Ok(report)
}

fn import_sessions(conn: &Connection, report: &mut OpencodeReport) {
    let has_v2: bool = conn
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='session_v2'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| n > 0)
        .unwrap_or(false);
    if !has_v2 {
        report
            .errors
            .push("opencode.db has no session_v2 table".into());
        return;
    }
    let mut stmt = match conn.prepare(
        "SELECT id, directory, title, model, time_created FROM session_v2 ORDER BY time_created",
    ) {
        Ok(s) => s,
        Err(e) => {
            report.errors.push(format!("reading sessions: {e}"));
            return;
        }
    };
    let rows: Vec<(
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<i64>,
    )> = stmt
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .map(|it| it.filter_map(|r| r.ok()).collect())
        .unwrap_or_default();
    for (id, directory, title, model, created) in rows {
        match convert_session(
            conn,
            &id,
            directory.as_deref(),
            title.as_deref(),
            model.as_deref(),
            created,
        ) {
            Ok(Some(session)) => match write_converted_session(session) {
                Ok(_) => report.sessions += 1,
                Err(e) => {
                    report.skipped += 1;
                    report.errors.push(format!("session {id}: {e:#}"));
                }
            },
            Ok(None) => report.skipped += 1,
            Err(e) => {
                report.skipped += 1;
                report.errors.push(format!("session {id}: {e:#}"));
            }
        }
    }
}

fn convert_session(
    conn: &Connection,
    session_id: &str,
    directory: Option<&str>,
    title: Option<&str>,
    model: Option<&str>,
    created_ms: Option<i64>,
) -> Result<Option<Session>> {
    let cwd = directory
        .filter(|d| !d.trim().is_empty())
        .unwrap_or(".")
        .to_string();
    let timestamp = created_ms.map(ms_to_iso).unwrap_or_else(util::now_iso);
    let model_spec = model.and_then(|m| {
        let v: Value = serde_json::from_str(m).ok()?;
        let provider = v.get("providerID").and_then(|p| p.as_str()).unwrap_or("");
        let id = v.get("id").and_then(|i| i.as_str()).unwrap_or("");
        if provider.is_empty() || id.is_empty() {
            None
        } else {
            Some(format!("{provider}/{id}"))
        }
    });
    let name = title
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty() && t != "Empty message");

    let mut entries: Vec<Entry> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut last_kept: Option<String> = None;

    let mut msg_stmt = conn.prepare(
        "SELECT id, type, data FROM session_message WHERE session_id = ?1 ORDER BY seq, time_created, id",
    )?;
    let mut part_stmt = conn.prepare(
        "SELECT type, data FROM session_part WHERE message_id = ?1 ORDER BY ordinal, time_created",
    )?;
    let messages: Vec<(String, String, String)> = msg_stmt
        .query_map(params![session_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .map(|it| it.filter_map(|r| r.ok()).collect())
        .unwrap_or_default();

    for (msg_id, kind, raw) in messages {
        let data: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
        let msg_ts = data
            .get("time")
            .and_then(|t| t.get("created"))
            .and_then(|c| c.as_i64())
            .map(ms_to_iso)
            .unwrap_or_else(|| timestamp.clone());
        match kind.as_str() {
            "user" => {
                let text = data.get("text").and_then(|t| t.as_str()).unwrap_or("");
                if text.trim().is_empty() {
                    continue;
                }
                let id = unique_id(&msg_id, &mut used);
                let parent = last_kept.clone();
                entries.push(Entry {
                    kind: "message".into(),
                    id: id.clone(),
                    parent_id: parent,
                    timestamp: msg_ts,
                    message: Some(Message::user(text.to_string())),
                    ..Default::default()
                });
                last_kept = Some(id);
            }
            "assistant" => {
                let parts: Vec<(String, String)> = part_stmt
                    .query_map(params![msg_id], |r| Ok((r.get(0)?, r.get(1)?)))
                    .map(|it| it.filter_map(|r| r.ok()).collect())
                    .unwrap_or_default();
                let mut content: Vec<ContentBlock> = Vec::new();
                let mut results: Vec<(String, String, bool)> = Vec::new();
                for (ptype, praw) in parts {
                    let p: Value = serde_json::from_str(&praw).unwrap_or(Value::Null);
                    match ptype.as_str() {
                        "reasoning" => {
                            if let Some(t) = p
                                .get("text")
                                .and_then(|t| t.as_str())
                                .filter(|t| !t.is_empty())
                            {
                                content.push(ContentBlock::Thinking {
                                    thinking: t.to_string(),
                                });
                            }
                        }
                        "text" => {
                            if let Some(t) = p
                                .get("text")
                                .and_then(|t| t.as_str())
                                .filter(|t| !t.is_empty())
                            {
                                content.push(ContentBlock::Text {
                                    text: t.to_string(),
                                });
                            }
                        }
                        "tool" => {
                            let call_id = p
                                .get("id")
                                .and_then(|i| i.as_str())
                                .filter(|s| !s.is_empty())
                                .map(|s| s.to_string())
                                .unwrap_or_else(gen_id);
                            let name = p
                                .get("name")
                                .and_then(|n| n.as_str())
                                .unwrap_or("tool")
                                .to_string();
                            let state = p.get("state").cloned().unwrap_or(Value::Null);
                            let input = state.get("input").cloned().unwrap_or_else(|| json!({}));
                            content.push(ContentBlock::ToolUse {
                                id: call_id.clone(),
                                name,
                                input,
                            });
                            let status = state.get("status").and_then(|s| s.as_str()).unwrap_or("");
                            let is_error = status == "error" || status == "failed";
                            let mut out_text = state
                                .get("content")
                                .and_then(|c| c.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                })
                                .unwrap_or_default();
                            if out_text.is_empty() {
                                if let Some(e) = state.get("error") {
                                    out_text = e
                                        .get("message")
                                        .or_else(|| e.get("data"))
                                        .and_then(|m| m.as_str())
                                        .unwrap_or("tool error")
                                        .to_string();
                                }
                            }
                            if out_text.is_empty() {
                                out_text = state
                                    .get("output")
                                    .and_then(|o| o.as_str())
                                    .unwrap_or("")
                                    .to_string();
                            }
                            results.push((call_id, out_text, is_error));
                        }
                        _ => {}
                    }
                }
                if !content.is_empty() {
                    let id = unique_id(&msg_id, &mut used);
                    let parent = last_kept.clone();
                    entries.push(Entry {
                        kind: "message".into(),
                        id: id.clone(),
                        parent_id: parent,
                        timestamp: msg_ts.clone(),
                        message: Some(Message {
                            role: Role::Assistant,
                            content,
                        }),
                        ..Default::default()
                    });
                    last_kept = Some(id);
                }
                for (i, (call_id, text, is_error)) in results.into_iter().enumerate() {
                    let rid = unique_id(&format!("{msg_id}-r{i}"), &mut used);
                    let parent = last_kept.clone();
                    entries.push(Entry {
                        kind: "message".into(),
                        id: rid.clone(),
                        parent_id: parent,
                        timestamp: msg_ts.clone(),
                        message: Some(Message {
                            role: Role::Tool,
                            content: vec![ContentBlock::ToolResult {
                                tool_use_id: call_id,
                                content: text,
                                is_error,
                            }],
                        }),
                        ..Default::default()
                    });
                    last_kept = Some(rid);
                }
            }
            "compaction" => {
                if let Some(summary) = data.get("summary").and_then(|s| s.as_str()) {
                    if !summary.trim().is_empty() {
                        let id = unique_id(&msg_id, &mut used);
                        let keep = data
                            .get("metadata")
                            .and_then(|m| m.get("keepID").or_else(|| m.get("keepId")))
                            .and_then(|k| k.as_str())
                            .map(|s| s.to_string());
                        let parent = last_kept.clone();
                        entries.push(Entry {
                            kind: "compaction".into(),
                            id: id.clone(),
                            parent_id: parent,
                            timestamp: msg_ts,
                            summary: Some(summary.to_string()),
                            first_kept_entry_id: keep,
                            tokens_before: None,
                            ..Default::default()
                        });
                        last_kept = Some(id);
                    }
                }
            }
            _ => {}
        }
    }
    if entries.is_empty() {
        return Ok(None);
    }
    let leaf = entries.last().map(|e| e.id.clone());
    Ok(Some(Session {
        header: Header {
            kind: "session".into(),
            id: session_id.to_string(),
            version: SESSION_VERSION,
            cwd,
            timestamp,
            name,
            model: model_spec,
            thinking: None,
            parent_session: None,
        },
        entries,
        leaf,
        path: PathBuf::new(),
        leaf_persisted: true,
    }))
}

fn unique_id(old: &str, used: &mut HashSet<String>) -> String {
    let mut id = if old.is_empty() {
        gen_id()
    } else {
        old.to_string()
    };
    while used.contains(&id) {
        id = gen_id();
    }
    used.insert(id.clone());
    id
}

fn ms_to_iso(ms: i64) -> String {
    util::iso_from_unix(ms.div_euclid(1000), (ms.rem_euclid(1000)) as u32)
}

fn import_opencode_config(path: &Path, report: &mut OpencodeReport) {
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return;
    };

    // Providers: provider.<id>.options.{baseURL, apiKey} and models.
    let mut providers: BTreeMap<String, Value> = BTreeMap::new();
    let mut keys: BTreeMap<String, String> = BTreeMap::new();
    if let Some(map) = v.get("provider").and_then(|p| p.as_object()) {
        for (id, p) in map {
            let opts = p.get("options").cloned().unwrap_or(Value::Null);
            let base = opts
                .get("baseURL")
                .or_else(|| opts.get("baseUrl"))
                .or_else(|| opts.get("base_url"))
                .and_then(|b| b.as_str())
                .unwrap_or("");
            if base.is_empty() {
                continue;
            }
            if let Some(key) = opts
                .get("apiKey")
                .and_then(|k| k.as_str())
                .filter(|k| !k.is_empty())
            {
                keys.insert(id.clone(), key.to_string());
            }
            let mut out = serde_json::Map::new();
            out.insert("baseUrl".into(), json!(base));
            out.insert("api".into(), json!("openai-completions"));
            if let Some(models) = p.get("models").and_then(|m| m.as_object()) {
                let list: Vec<Value> = models
                    .iter()
                    .map(|(alias, m)| {
                        let mid = m
                            .get("modelID")
                            .or_else(|| m.get("id"))
                            .and_then(|x| x.as_str())
                            .unwrap_or(alias)
                            .to_string();
                        let mut mo = serde_json::Map::new();
                        mo.insert("id".into(), json!(mid));
                        if let Some(c) = m
                            .get("limit")
                            .and_then(|l| l.get("context"))
                            .and_then(|x| x.as_u64())
                        {
                            mo.insert("contextWindow".into(), json!(c));
                        }
                        if let Some(o) = m
                            .get("limit")
                            .and_then(|l| l.get("output"))
                            .and_then(|x| x.as_u64())
                        {
                            mo.insert("maxTokens".into(), json!(o));
                        }
                        Value::Object(mo)
                    })
                    .collect();
                out.insert("models".into(), Value::Array(list));
            }
            providers.insert(id.clone(), Value::Object(out));
        }
    }
    if !providers.is_empty() {
        let path = paths::models_path();
        let mut root: Value = fs::read_to_string(&path)
            .ok()
            .and_then(|r| serde_json::from_str(&r).ok())
            .unwrap_or_else(|| json!({ "providers": {} }));
        if let Some(obj) = root.as_object_mut() {
            let dest = obj
                .entry("providers")
                .or_insert_with(|| Value::Object(serde_json::Map::new()));
            if let Some(dest) = dest.as_object_mut() {
                for (id, p) in providers {
                    dest.insert(id, p);
                    report.providers += 1;
                }
            }
        }
        let _ = fs::write(
            &path,
            serde_json::to_string_pretty(&root).unwrap_or_default(),
        );
    }
    if !keys.is_empty() {
        let mut auth = crate::config::AuthStore::load();
        for (id, key) in keys {
            auth.set(&id, &key);
            report.auth_keys += 1;
        }
        let _ = auth.save();
    }

    // MCP: mcp.servers.<name> local/remote.
    let mut mcp = crate::mcp::McpFile::load(&paths::mcp_path()).unwrap_or_default();
    if let Some(servers) = v
        .get("mcp")
        .and_then(|m| m.get("servers"))
        .and_then(|s| s.as_object())
    {
        for (name, cfg) in servers {
            let kind = cfg.get("type").and_then(|t| t.as_str()).unwrap_or("local");
            if kind == "remote" {
                let Some(url) = cfg.get("url").and_then(|u| u.as_str()) else {
                    continue;
                };
                let mut out = crate::mcp::McpServerConfig {
                    url: Some(url.to_string()),
                    enabled: cfg.get("enabled").and_then(|e| e.as_bool()),
                    ..Default::default()
                };
                if let Some(headers) = cfg.get("headers").and_then(|h| h.as_object()) {
                    out.headers = headers
                        .iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                        .collect();
                }
                mcp.servers.insert(name.clone(), out);
                report.mcp_servers += 1;
            } else {
                let Some(cmd) = cfg.get("command").and_then(|c| c.as_array()) else {
                    continue;
                };
                let words: Vec<String> = cmd
                    .iter()
                    .filter_map(|c| c.as_str().map(|s| s.to_string()))
                    .collect();
                let Some((command, args)) = words.split_first() else {
                    continue;
                };
                let mut out = crate::mcp::McpServerConfig {
                    command: Some(command.clone()),
                    args: args.to_vec(),
                    enabled: cfg.get("enabled").and_then(|e| e.as_bool()),
                    ..Default::default()
                };
                if let Some(env) = cfg
                    .get("environment")
                    .or_else(|| cfg.get("env"))
                    .and_then(|e| e.as_object())
                {
                    out.env = env
                        .iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                        .collect();
                }
                mcp.servers.insert(name.clone(), out);
                report.mcp_servers += 1;
            }
        }
        let _ = mcp.save(&paths::mcp_path());
    }
}
