//! Slash command execution for [`App`] — sessions, export, runtime.

use crate::app::{App, Overlay, PickerAction, PickerItem};
use crate::commands::{self, ParsedCommand};

impl App {
    /// Handle a composer line. Returns true when it was consumed as a command.
    pub fn execute_line(&mut self, line: &str) -> bool {
        let prefix = self.settings.prefix();
        if let Some(parsed) = commands::parse(line, &prefix) {
            self.execute_command(parsed);
            return true;
        }
        // prompt templates
        if let Some(rest) = line.trim().strip_prefix(&prefix) {
            let (name, args) = match rest.find(char::is_whitespace) {
                Some(i) => (&rest[..i], rest[i..].trim()),
                None => (rest, ""),
            };
            if let Some(t) = self.templates.iter().find(|t| t.name == name).cloned() {
                let expanded = crate::extensions::expand_template(&t.prompt, args);
                self.composer = expanded;
                self.cursor = self.composer.chars().count();
                return false; // caller should treat as submit
            }
            if name == "help" {
                self.show_text("Help", commands::help_text(&prefix, &self.templates));
                return true;
            }
        }
        if line.trim() == prefix.to_string() + "help" {
            self.show_text("Help", commands::help_text(&prefix, &self.templates));
            return true;
        }
        false
    }

    pub fn execute_command(&mut self, parsed: ParsedCommand) {
        if parsed.skill.is_some() {
            self.cmd_skill(&parsed.args);
            return;
        }
        match parsed.name.as_str() {
            "new" => self.cmd_new(),
            "resume" => self.cmd_resume(),
            "name" => self.cmd_name(parsed.args.trim()),
            "session" => {
                let body = self.session.stats().render();
                self.show_text("Session", body);
            }
            "tree" => self.cmd_tree(),
            "fork" => self.cmd_fork(),
            "clone" => self.cmd_clone(),
            "compact" => self.cmd_compact(parsed.args.trim()),
            "import" => self.cmd_import(parsed.args.trim()),
            "undo" => self.cmd_undo(),
            "redo" => self.cmd_redo(),
            "copy" => self.cmd_copy(),
            "export" => self.cmd_export(parsed.args.trim()),
            "share" => self.cmd_share(),
            "trust" => self.cmd_trust(),
            "mcp" => self.cmd_mcp(&parsed.args),
            "reload" => self.reload(),
            "hotkeys" => self.cmd_hotkeys(),
            "changelog" => self.cmd_changelog(),
            "quit" => self.quit = true,
            "settings" => self.open_settings(),
            "model" => self.cmd_model(parsed.args.trim()),
            "thinking" => self.cmd_thinking(parsed.args.trim()),
            "scoped-models" => self.cmd_scoped_models(),
            "login" => self.cmd_login(parsed.args.trim()),
            "logout" => self.cmd_logout(),
            other => self.error(format!("unknown command `{other}`")),
        }
    }

    pub fn show_text(&mut self, title: &str, body: String) {
        self.overlay = Some(Overlay::Text {
            title: title.to_string(),
            body,
            scroll: 0,
        });
    }

    fn cmd_new(&mut self) {
        if self.running {
            self.error("cannot start a new session while a turn is running");
            return;
        }
        match crate::session::Session::create(&self.cwd) {
            Ok(s) => {
                let _ = self.load_session(s);
                self.notice(format!(
                    "Started new session {}.",
                    &self.session.header.id[..8]
                ));
                self.status_line("new session");
            }
            Err(e) => self.error(format!("failed to create session: {e:#}")),
        }
    }

    fn cmd_resume(&mut self) {
        let sessions = crate::session::list_sessions(&self.cwd);
        if sessions.is_empty() {
            self.notice("No other sessions for this directory yet.");
            return;
        }
        let items: Vec<PickerItem> = sessions
            .into_iter()
            .map(|s| PickerItem {
                label: format!(
                    "{}  {}",
                    s.name
                        .clone()
                        .unwrap_or_else(|| s.id[..8.min(s.id.len())].to_string()),
                    crate::util::relative_age(&s.timestamp)
                ),
                hint: format!("{} msgs · {}", s.messages, s.preview),
                value: s.path.to_string_lossy().to_string(),
            })
            .collect();
        self.picker_action = Some(PickerAction::Resume);
        self.overlay = Some(Overlay::Picker {
            title: "Resume session".into(),
            items,
            index: 0,
            query: String::new(),
        });
    }

    fn cmd_name(&mut self, args: &str) {
        if args.is_empty() {
            let name = self
                .session
                .current_name()
                .unwrap_or_else(|| "(unnamed)".into());
            self.notice(format!("Session name: {name}"));
            return;
        }
        match self.session.set_name(args) {
            Ok(_) => self.notice(format!("Session renamed to `{args}`.")),
            Err(e) => self.error(format!("rename failed: {e:#}")),
        }
    }

    fn cmd_tree(&mut self) {
        let items: Vec<PickerItem> = self
            .session
            .entries
            .iter()
            .map(|e| {
                let depth = self
                    .session
                    .active_chain()
                    .iter()
                    .position(|c| c.id == e.id)
                    .map(|_| 0)
                    .unwrap_or(0);
                let indent = " ".repeat(depth);
                PickerItem {
                    label: format!("{indent}{} · {}", e.id, e.preview()),
                    hint: crate::util::pretty_ts(&e.timestamp),
                    value: e.id.clone(),
                }
            })
            .collect();
        self.picker_action = Some(PickerAction::Tree);
        self.overlay = Some(Overlay::Picker {
            title: "Session tree (select a node to check out)".into(),
            items,
            index: 0,
            query: String::new(),
        });
    }

    fn cmd_fork(&mut self) {
        let items: Vec<PickerItem> = self
            .session
            .active_chain()
            .into_iter()
            .filter(|e| {
                e.kind == "message"
                    && e.message
                        .as_ref()
                        .map(|m| m.role == crate::types::Role::User)
                        .unwrap_or(false)
            })
            .map(|e| PickerItem {
                label: format!("{} · {}", e.id, e.preview()),
                hint: crate::util::pretty_ts(&e.timestamp),
                value: e.id.clone(),
            })
            .collect();
        if items.is_empty() {
            self.notice("No user messages to fork from yet.");
            return;
        }
        self.picker_action = Some(PickerAction::Fork);
        self.overlay = Some(Overlay::Picker {
            title: "Fork from a user message".into(),
            items,
            index: 0,
            query: String::new(),
        });
    }

    fn cmd_clone(&mut self) {
        match self.session.clone_current() {
            Ok(new) => {
                let _ = self.load_session(new);
                self.notice(format!(
                    "Cloned session at its current position ({}).",
                    &self.session.header.id[..8]
                ));
            }
            Err(e) => self.error(format!("clone failed: {e:#}")),
        }
    }

    fn cmd_compact(&mut self, instructions: &str) {
        let messages = self.active_messages();
        if messages.is_empty() {
            self.notice("Nothing to compact yet.");
            return;
        }
        let (Some(provider), Some(model)) = (self.provider.clone(), self.model.clone()) else {
            self.error("Compaction needs a selected model. Use /model first.");
            return;
        };
        let tokens_before = crate::compact::tokens_of(&messages);
        self.status_line("compacting context…");
        let summary = match crate::compact::summarize(
            &provider,
            model.clone(),
            &messages,
            if instructions.is_empty() {
                None
            } else {
                Some(instructions)
            },
            self.settings.thinking,
        ) {
            Ok(s) => s,
            Err(e) => {
                self.error(format!("compaction failed: {e:#}"));
                return;
            }
        };
        let mut summary = summary;
        let mut frames_meta: Vec<serde_json::Value> = Vec::new();
        if self.settings.snapcompact && model.supports_vision() {
            let transcript = crate::compact::build_transcript(&messages);
            match crate::compact::snapcompact(&transcript, &model.id, 80) {
                Ok(outcome) => {
                    let dir = crate::paths::cache_dir()
                        .join("snapcompact")
                        .join(&self.session.header.id);
                    let _ = std::fs::create_dir_all(&dir);
                    for frame in &outcome.frames {
                        if frame.png.is_empty() {
                            continue;
                        }
                        let path = dir.join(format!("frame-{:03}.png", frame.index));
                        if std::fs::write(&path, &frame.png).is_ok() {
                            frames_meta.push(serde_json::json!({
                                "index": frame.index,
                                "path": path.to_string_lossy(),
                                "bytes": frame.png.len(),
                            }));
                        }
                    }
                    if !frames_meta.is_empty() {
                        summary.push_str(&format!(
                            "\n\n[snapcompact] {} bitmap frame(s) of the discarded history were rendered with shape `{}` and stored under {}. They are replayed to vision models alongside this summary.",
                            frames_meta.len(),
                            outcome.shape,
                            dir.display()
                        ));
                    }
                }
                Err(e) => self.notice(format!("snapcompact skipped: {e:#}")),
            }
        }
        let data = serde_json::json!({ "frames": frames_meta });
        // Append the compaction entry (carrying frame metadata) and move the leaf to it.
        // `None` as the kept boundary means every earlier turn is replaced by the summary.
        let parent = self.session.leaf.clone();
        match self.session.append(crate::session::Entry::compaction(
            &summary,
            None,
            tokens_before,
            parent.as_deref(),
        )) {
            Ok(id) => {
                if !frames_meta.is_empty() {
                    let _ = self.session.append(crate::session::Entry::custom(
                        "snapcompact",
                        data,
                        Some(&id),
                    ));
                }
            }
            Err(e) => {
                self.error(format!("failed to persist compaction: {e:#}"));
                return;
            }
        }
        let tokens_after = crate::types::estimate_tokens(&summary);
        self.rebuild_transcript();
        self.notice(format!(
            "Compacted context: ~{tokens_before} → ~{tokens_after} tokens ({} frames).",
            frames_meta.len()
        ));
    }

    fn cmd_import(&mut self, path: &str) {
        if path.is_empty() {
            self.error("usage: /import <path>");
            return;
        }
        let p = crate::tools::fs::resolve(&self.cwd, path);
        match crate::session::import_session(&p) {
            Ok(s) => {
                let id = s.header.id.clone();
                let cwd = s.header.cwd.clone();
                let _ = self.load_session(s);
                self.notice(format!("Imported session {id} (working directory {cwd})."));
            }
            Err(e) => self.error(format!("import failed: {e:#}")),
        }
    }

    fn cmd_undo(&mut self) {
        if self.running {
            self.error("cannot roll back while a turn is running");
            return;
        }
        if self.pending_rollback.is_some() {
            self.notice("A rollback is already staged — submit the prompt to commit or run /redo to cancel.");
            return;
        }
        let chain = self.session.active_chain();
        // Boundary = most recent user message on the active branch.
        let Some(boundary) = chain.iter().rev().find(|e| {
            e.kind == "message"
                && e.message
                    .as_ref()
                    .map(|m| m.role == crate::types::Role::User)
                    .unwrap_or(false)
        }) else {
            self.notice("Nothing to undo — no user message on this branch.");
            return;
        };
        let boundary_id = boundary.id.clone();
        let boundary_text = boundary
            .message
            .as_ref()
            .map(|m| m.text())
            .unwrap_or_default();
        let previous_leaf = self.session.leaf.clone();

        // Steps after the boundary: snapshot custom entries whose step_entry_id follows the boundary.
        let boundary_pos = chain.iter().position(|e| e.id == boundary_id).unwrap_or(0);
        let mut steps: Vec<(
            Option<crate::snapshots::Snapshot>,
            Option<crate::snapshots::Snapshot>,
            Vec<String>,
        )> = Vec::new();
        for e in chain.iter().skip(boundary_pos + 1) {
            if e.kind == "custom" && e.custom_type.as_deref() == Some("snapshot") {
                let d = e.data.clone().unwrap_or(serde_json::Value::Null);
                let before: Option<crate::snapshots::Snapshot> = serde_json::from_value(
                    d.get("before").cloned().unwrap_or(serde_json::Value::Null),
                )
                .ok();
                let after: Option<crate::snapshots::Snapshot> = serde_json::from_value(
                    d.get("after").cloned().unwrap_or(serde_json::Value::Null),
                )
                .ok();
                let changed: Vec<String> = d
                    .get("changed")
                    .and_then(|c| c.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                steps.push((before, after, changed));
            }
        }

        let mut affected: Vec<String> = Vec::new();
        for (_, _, changed) in &steps {
            for p in changed {
                if !affected.contains(p) {
                    affected.push(p.clone());
                }
            }
        }
        let earliest_before = steps.iter().find_map(|(b, _, _)| b.clone());
        let latest_after = steps.iter().rev().find_map(|(_, a, _)| a.clone());

        // Restore files to their state before the first reverted step.
        let mut report_text = String::from("no captured file changes\n");
        if let (Some(snaps), Some(target)) = (&self.snapshots, &earliest_before) {
            match snaps.restore(target, &affected) {
                Ok(r) => report_text = r.render(),
                Err(e) => report_text = format!("file restore failed: {e:#}\n"),
            }
        } else if !affected.is_empty() {
            report_text = "files could not be restored (snapshots unavailable)\n".into();
        }

        // Move the leaf back to the parent of the boundary message.
        let parent = self
            .session
            .entry(&boundary_id)
            .and_then(|e| e.parent_id.clone());
        match &parent {
            Some(pid) => {
                let _ = self.session.checkout(pid);
            }
            None => {
                self.session.leaf = None;
                self.session.write_leaf_state();
            }
        }
        self.pending_rollback = Some(crate::app::PendingRollback {
            boundary_id,
            previous_leaf,
            restored_prompt: boundary_text.clone(),
            affected_paths: affected.clone(),
            after_state: latest_after,
        });
        self.composer = boundary_text;
        self.cursor = self.composer.chars().count();
        self.rebuild_transcript();
        self.notice(format!(
            "Rollback staged. {}\nThe removed prompt is in the composer — edit and submit to commit, or run {}redo to cancel.",
            report_text.trim(),
            self.settings.prefix()
        ));
    }

    fn cmd_redo(&mut self) {
        let Some(pending) = self.pending_rollback.take() else {
            self.notice("No staged rollback to cancel.");
            return;
        };
        if let (Some(snaps), Some(target)) = (&self.snapshots, &pending.after_state) {
            match snaps.restore(target, &pending.affected_paths) {
                Ok(r) => self.notice(format!("Rollback cancelled — {}", r.render().trim())),
                Err(e) => self.error(format!("restore failed: {e:#}")),
            }
        } else {
            self.notice("Rollback cancelled (no files needed restoring).");
        }
        self.session.leaf = pending.previous_leaf.clone();
        self.session.write_leaf_state();
        self.composer.clear();
        self.cursor = 0;
        self.rebuild_transcript();
    }

    fn cmd_copy(&mut self) {
        match self.session.last_assistant_text() {
            Some(text) => {
                let copied = crate::app::copy_to_clipboard(&text);
                if copied {
                    self.notice(format!(
                        "Copied the last assistant message ({} chars).",
                        text.len()
                    ));
                } else {
                    self.error("Could not access the clipboard.");
                }
            }
            None => self.notice("No assistant message to copy yet."),
        }
    }

    fn cmd_export(&mut self, path: &str) {
        let target = if path.is_empty() {
            self.cwd.join(format!(
                "hoso-session-{}.html",
                &self.session.header.id[..8]
            ))
        } else {
            crate::tools::fs::resolve(&self.cwd, path)
        };
        let is_jsonl = target.extension().and_then(|e| e.to_str()) == Some("jsonl");
        let content = if is_jsonl {
            crate::export::jsonl(&self.session)
        } else {
            crate::export::to_html(&self.session, &self.theme)
        };
        if let Some(parent) = target.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::write(&target, content) {
            Ok(_) => self.notice(format!("Exported session to {}", target.display())),
            Err(e) => self.error(format!("export failed: {e}")),
        }
    }

    fn cmd_share(&mut self) {
        match crate::share::share(&self.session, &self.settings) {
            Ok(url) => self.notice(format!("Shared session: {url}")),
            Err(e) => self.error(format!("{e:#}")),
        }
    }

    fn cmd_skill(&mut self, args: &str) {
        let mut parts = args.splitn(2, ' ');
        let name = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("");
        match self.skills.iter().find(|s| s.name == name).cloned() {
            Some(skill) => {
                let expanded = crate::skills::expand_invocation(&skill, rest);
                self.composer = expanded;
                self.cursor = self.composer.chars().count();
                self.notice(format!(
                    "Loaded skill `{}`. Press Enter to send.",
                    skill.name
                ));
            }
            None => self.error(format!(
                "unknown skill `{name}` (available: {})",
                self.skills
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    fn cmd_trust(&mut self) {
        if self.project_trusted {
            self.trust.untrust(&self.cwd);
            self.project_trusted = false;
            let _ = self.trust.save();
            self.reload();
            self.notice(format!("Removed trust for {}.", self.cwd.display()));
        } else {
            self.trust.trust(&self.cwd);
            self.project_trusted = true;
            let _ = self.trust.save();
            self.settings.trust(&self.cwd);
            let _ = self.settings.save();
            self.reload();
            self.notice(format!(
                "Trusted {} — project skills, extensions, themes and MCP servers are now active.",
                self.cwd.display()
            ));
        }
    }

    fn cmd_mcp(&mut self, args: &str) {
        use crate::commands::McpAction;
        match commands::parse_mcp_args(args) {
            McpAction::List => {
                let mut body = String::new();
                if self.mcp.servers.is_empty() {
                    body.push_str("No MCP servers configured.\n\nAdd one with:\n  /mcp add <name> -- <command> [args...]\n  /mcp add <name> --url <url>\n");
                    body.push_str(&format!(
                        "User config: {}\n",
                        crate::paths::mcp_path().display()
                    ));
                }
                for (name, server) in &self.mcp.servers {
                    let status = if let Some(c) = self.mcp.clients.get(name) {
                        format!(
                            "connected · {} · {} tool(s){}",
                            if c.server_info.is_empty() {
                                "server".to_string()
                            } else {
                                c.server_info.clone()
                            },
                            c.tools.len(),
                            if c.protocol_version.is_empty() {
                                String::new()
                            } else {
                                format!(" · protocol {}", c.protocol_version)
                            }
                        )
                    } else if let Some(err) = self.mcp.errors.get(name) {
                        format!("error: {err}")
                    } else if !server.config.is_enabled() {
                        "disabled".to_string()
                    } else {
                        "not connected".to_string()
                    };
                    body.push_str(&format!(
                        "{} [{}, {}] exposure={} · {}\n",
                        name,
                        server.origin,
                        if server.config.is_enabled() {
                            "enabled"
                        } else {
                            "disabled"
                        },
                        server.config.exposure_mode(),
                        status
                    ));
                    if let Some(c) = self.mcp.clients.get(name) {
                        for t in &c.tools {
                            body.push_str(&format!("    - {}\n", t.name));
                        }
                    }
                    let transport = server
                        .config
                        .url
                        .clone()
                        .or_else(|| {
                            server.config.command.clone().map(|c| {
                                if server.config.args.is_empty() {
                                    c
                                } else {
                                    format!("{c} {}", server.config.args.join(" "))
                                }
                            })
                        })
                        .unwrap_or_default();
                    body.push_str(&format!("    transport: {transport}\n"));
                }
                body.push_str("\nSubcommands: /mcp add <name> -- <cmd>, /mcp add <name> --url <url>, /mcp enable|disable <name>,\n  /mcp reconnect [name], /mcp exposure <name> direct|deferred|hidden, /mcp signin <name>, /mcp remove <name>\n");
                self.show_text("MCP servers", body);
            }
            McpAction::AddStdio {
                name,
                command,
                args,
            } => {
                let cfg = crate::mcp::McpServerConfig {
                    command: Some(command),
                    args,
                    enabled: Some(true),
                    exposure: Some("direct".into()),
                    ..Default::default()
                };
                match crate::mcp::upsert_user_server(&name, cfg) {
                    Ok(_) => {
                        self.mcp
                            .connect_all(&self.cwd, &self.settings, self.project_trusted);
                        self.notice(format!("Added MCP server `{name}`."));
                    }
                    Err(e) => self.error(format!("failed to save mcp.json: {e:#}")),
                }
            }
            McpAction::AddHttp { name, url } => {
                let cfg = crate::mcp::McpServerConfig {
                    url: Some(url),
                    enabled: Some(true),
                    exposure: Some("direct".into()),
                    ..Default::default()
                };
                match crate::mcp::upsert_user_server(&name, cfg) {
                    Ok(_) => {
                        self.mcp
                            .connect_all(&self.cwd, &self.settings, self.project_trusted);
                        self.notice(format!("Added MCP server `{name}`."));
                    }
                    Err(e) => self.error(format!("failed to save mcp.json: {e:#}")),
                }
            }
            McpAction::Remove { name } => match crate::mcp::remove_user_server(&name) {
                Ok(true) => {
                    self.mcp.disconnect(&name);
                    self.mcp
                        .connect_all(&self.cwd, &self.settings, self.project_trusted);
                    self.notice(format!("Removed MCP server `{name}`."));
                }
                Ok(false) => self.notice(format!("No user-level server named `{name}`.")),
                Err(e) => self.error(format!("failed to update mcp.json: {e:#}")),
            },
            McpAction::Enable { name, enabled } => {
                if !self.mcp.servers.contains_key(&name) {
                    self.error(format!("unknown MCP server `{name}`"));
                    return;
                }
                self.mcp.set_enabled(&name, &mut self.settings, enabled);
                let _ = self.settings.save();
                if let Ok(mut file) = crate::mcp::McpFile::load(&crate::paths::mcp_path()) {
                    if let Some(cfg) = file.servers.get_mut(&name) {
                        cfg.enabled = Some(enabled);
                        let _ = file.save(&crate::paths::mcp_path());
                    }
                }
                self.notice(format!(
                    "MCP server `{name}` {}.",
                    if enabled { "enabled" } else { "disabled" }
                ));
            }
            McpAction::Reconnect { name } => match name {
                Some(n) => {
                    self.mcp.connect_one(&n);
                    if let Some(err) = self.mcp.errors.get(&n) {
                        self.error(format!("reconnect `{n}` failed: {err}"));
                    } else {
                        self.notice(format!("Reconnected `{n}`."));
                    }
                }
                None => {
                    self.mcp
                        .connect_all(&self.cwd, &self.settings, self.project_trusted);
                    self.notice(format!("Reconnected {} server(s).", self.mcp.clients.len()));
                }
            },
            McpAction::Exposure { name, exposure } => {
                if !matches!(exposure.as_str(), "direct" | "deferred" | "hidden") {
                    self.error("exposure must be direct, deferred or hidden");
                    return;
                }
                self.mcp.set_exposure(&name, &exposure);
                if let Ok(mut file) = crate::mcp::McpFile::load(&crate::paths::mcp_path()) {
                    if let Some(cfg) = file.servers.get_mut(&name) {
                        cfg.exposure = Some(exposure.clone());
                        let _ = file.save(&crate::paths::mcp_path());
                    }
                }
                self.notice(format!("MCP server `{name}` exposure set to {exposure}."));
            }
            McpAction::SignIn { name } => {
                let Some(server) = self.mcp.servers.get(&name) else {
                    self.error(format!("unknown MCP server `{name}`"));
                    return;
                };
                let env_var = server.config.bearer_token_env_var.clone();
                let authed = env_var
                    .as_ref()
                    .map(|v| std::env::var(v).map(|t| !t.is_empty()).unwrap_or(false))
                    .unwrap_or(false);
                if authed {
                    self.mcp.connect_one(&name);
                    self.notice(format!(
                        "Token for `{name}` found in {}.",
                        env_var.unwrap_or_default()
                    ));
                } else {
                    self.show_text(
                        "MCP sign in",
                        format!(
                            "Server `{name}` needs credentials.\n\nSet a bearer token environment variable and reference it in mcp.json:\n\n  \"{name}\": {{ \"url\": \"...\", \"bearerTokenEnvVar\": \"MY_TOKEN\" }}\n\nInteractive OAuth is not implemented yet. Static `headers` also work.\nThen run /mcp reconnect {name}."
                        ),
                    );
                }
            }
        }
    }

    fn cmd_hotkeys(&mut self) {
        let mut body = String::new();
        body.push_str(&format!("Leader key: {}\n\n", self.keymap.leader.label()));
        for (_, desc, combos) in self.keymap.table() {
            body.push_str(&format!("{:<28} {}\n", combos.join(", "), desc));
        }
        body.push_str("\nEdit ~/.hosoharness/keybinds.json or settings.keybinds to remap.\n");
        self.show_text("Keyboard shortcuts", body);
    }

    fn cmd_changelog(&mut self) {
        let user = crate::paths::changelog_path();
        let body = std::fs::read_to_string(&user).unwrap_or_else(|_| BUILTIN_CHANGELOG.to_string());
        self.show_text("Changelog", body);
    }
}

pub const BUILTIN_CHANGELOG: &str = "\
# HosoHarness changelog

## 0.1.0
- Initial release: Hoso-branded terminal agent harness in Rust.
- OpenAI-compatible and Anthropic streaming providers, auto-discovery of provider models.
- MCP servers (stdio + streamable HTTP), skills, themes, extensions/hooks, keybindings, templates.
- Context files (AGENTS.md, DESIGN.md and friends) with project trust.
- Sessions as tree-structured JSONL: /new /resume /name /session /tree /fork /clone /compact /import.
- Export and share: /copy /export /share.
- Snapshots stored in a private Git object database with /undo and /redo.
- Bitmap-frame compaction via oxi-snapcompact for vision models.
- Free web search through TinyFish with Parallel as fallback.
";
