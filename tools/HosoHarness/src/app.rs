//! Application state shared by the TUI and the non-interactive runner.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, channel};

use anyhow::Result;

use crate::agent::{AgentEvent, AgentRequest, AgentResult};
use crate::config::{AuthStore, Settings, ThinkingLevel, TrustStore};
use crate::context::{self, ContextFile};
use crate::extensions::{self, CommandTemplate, Extension};
use crate::keybinds::Keymap;
use crate::mcp::McpRegistry;
use crate::provider::{self, ModelInfo, Provider, Registry};
use crate::session::Session;
use crate::skills::{self, Skill};
use crate::snapshots::{Snapshot, Snapshots};
use crate::theme::Theme;
use crate::tools::web::WebContext;
use crate::types::{Message, Usage};
use crate::util;

#[derive(Debug, Clone)]
pub enum Item {
    User {
        text: String,
        attachments: Vec<String>,
    },
    Assistant {
        text: String,
        thinking: String,
        streaming: bool,
    },
    Tool {
        name: String,
        input: String,
        output: Option<String>,
        ok: bool,
    },
    Notice {
        text: String,
        error: bool,
    },
}

#[derive(Debug, Clone)]
pub enum Overlay {
    /// Scrollable text panel (help, session info, hotkeys, changelog, tree).
    Text {
        title: String,
        body: String,
        scroll: usize,
    },
    /// Single-select list with a typed search filter.
    Picker {
        title: String,
        items: Vec<PickerItem>,
        index: usize,
        query: String,
    },
    /// Multi-select list used by /scoped-models.
    MultiPicker {
        title: String,
        items: Vec<PickerItem>,
        index: usize,
    },
    /// Settings list where Enter cycles the value.
    Settings { index: usize },
}

#[derive(Debug, Clone)]
pub struct PickerItem {
    pub label: String,
    pub hint: String,
    pub value: String,
}

#[derive(Debug, Clone)]
pub enum PickerAction {
    Resume,
    Model,
    Fork,
    Tree,
    Mcp(String),
    Login,
    Logout,
}

#[derive(Debug, Clone)]
pub struct PendingRollback {
    /// Entry id of the user message being reverted.
    pub boundary_id: String,
    /// Leaf before the rollback (for /redo).
    pub previous_leaf: Option<String>,
    pub restored_prompt: String,
    pub affected_paths: Vec<String>,
    /// Snapshot to restore for cancelling the rollback (the state after the reverted steps).
    pub after_state: Option<Snapshot>,
}

pub enum WorkerMsg {
    Event(AgentEvent),
    Finished(AgentResult),
}

pub struct App {
    pub cwd: PathBuf,
    pub settings: Settings,
    pub theme: Theme,
    pub keymap: Keymap,
    pub trust: TrustStore,
    pub auth: AuthStore,
    pub project_trusted: bool,
    pub registry: Registry,
    pub provider: Option<Provider>,
    pub model: Option<ModelInfo>,
    pub session: Session,
    pub context_files: Vec<ContextFile>,
    pub skills: Vec<Skill>,
    pub extensions: Vec<Extension>,
    pub templates: Vec<CommandTemplate>,
    pub mcp: McpRegistry,
    /// Background provider discovery and MCP connections; applied by `poll_worker`.
    pub discovery_rx: Option<Receiver<Registry>>,
    pub mcp_rx: Option<Receiver<McpRegistry>>,
    pub web: WebContext,
    pub snapshots: Option<Snapshots>,

    pub composer: String,
    pub cursor: usize,
    pub items: Vec<Item>,
    pub scroll: usize,
    /// Active top-level tab (0 = Chat, 1 = Sessions, 2 = Models, 3 = Settings, 4 = Help).
    pub active_tab: usize,
    /// Selected item in the inline completion popup.
    pub comp_index: usize,
    /// Submitted prompts, newest last, for Ctrl+P / Ctrl+N recall.
    pub input_history: Vec<String>,
    pub history_pos: Option<usize>,
    pub history_draft: String,
    pub overlay: Option<Overlay>,
    pub picker_action: Option<PickerAction>,
    pub pending_rollback: Option<PendingRollback>,
    pub status: String,
    pub usage: Usage,
    pub quit: bool,
    /// Set by the first Ctrl+C while idle; a second Ctrl+C exits.
    pub quit_armed: bool,
    pub running: bool,
    pub cancel: Arc<AtomicBool>,
    pub worker_rx: Option<Receiver<WorkerMsg>>,
    /// Index in `items` of the assistant item currently streaming.
    pub streaming_item: Option<usize>,
    /// Step index → snapshot data gathered during the current turn.
    pub turn_snapshots: Vec<crate::snapshots::StepSnapshot>,
}

impl App {
    pub fn new(cwd: PathBuf, settings: Settings) -> Result<Self> {
        paths_ensure();
        let trust = TrustStore::load();
        let auth = AuthStore::load();
        let project_trusted = trust.is_trusted(&cwd);
        let theme = Theme::resolve(
            &settings.theme,
            Some(&cwd),
            crate::theme::terminal_is_dark(),
        )
        .unwrap_or_else(|_| Theme::hoso());
        let keymap = Keymap::new(&settings);
        // Build from local config and caches only; network probes run in the
        // background so a slow or unreachable provider cannot block launch.
        let registry = Registry::build(&settings, &auth, false);
        let discovery_rx = if settings.auto_discovery {
            let (tx, rx) = channel();
            let probe_settings = settings.clone();
            std::thread::spawn(move || {
                let auth = AuthStore::load();
                let _ = tx.send(Registry::build(&probe_settings, &auth, true));
            });
            Some(rx)
        } else {
            None
        };
        let mut model_error: Option<String> = None;
        let resolved = match settings.model.as_deref() {
            Some(spec) => match registry.find_model(spec) {
                Ok(pair) => Some(pair),
                Err(e) => {
                    model_error = Some(format!("configured model `{spec}` is unavailable: {e:#}"));
                    provider::resolve_initial_model(
                        &registry,
                        &Settings {
                            model: None,
                            ..settings.clone()
                        },
                    )
                }
            },
            None => provider::resolve_initial_model(&registry, &settings),
        };
        let (provider, model) = match resolved {
            Some((p, m)) => (Some(p), Some(m)),
            None => (None, None),
        };

        let context_files = context::discover(&cwd);
        let skills = skills::discover(&cwd, project_trusted);
        let extensions = extensions::discover(&cwd, &settings, project_trusted);
        let templates = templates_for(&cwd, &extensions, project_trusted);
        let mcp = McpRegistry::new();
        let mcp_rx = {
            let (tx, rx) = channel();
            let mcp_cwd = cwd.clone();
            let mcp_settings = settings.clone();
            std::thread::spawn(move || {
                let mut connected = McpRegistry::new();
                connected.connect_all(&mcp_cwd, &mcp_settings, project_trusted);
                let _ = tx.send(connected);
            });
            Some(rx)
        };
        let web = WebContext::new(settings.web_search.clone());
        let snapshots = if settings.snapshots {
            Snapshots::open(&cwd).ok().flatten()
        } else {
            None
        };

        // The session file is written lazily on the first appended entry so an
        // empty session does not shadow `--continue` in listings.
        let session = Session::new(&cwd);

        let mut app = App {
            cwd,
            settings,
            theme,
            keymap,
            trust,
            auth,
            project_trusted,
            registry,
            provider,
            model,
            session,
            context_files,
            skills,
            extensions,
            templates,
            mcp,
            discovery_rx,
            mcp_rx,
            web,
            snapshots,
            composer: String::new(),
            cursor: 0,
            items: Vec::new(),
            scroll: 0,
            active_tab: 0,
            comp_index: 0,
            input_history: Vec::new(),
            history_pos: None,
            history_draft: String::new(),
            overlay: None,
            picker_action: None,
            pending_rollback: None,
            status: String::new(),
            usage: Usage::default(),
            quit: false,
            quit_armed: false,
            running: false,
            cancel: Arc::new(AtomicBool::new(false)),
            worker_rx: None,
            streaming_item: None,
            turn_snapshots: Vec::new(),
        };
        app.notice(format!(
            "HosoHarness {} — {} model(s) across {} provider(s). Ctrl+X then H for help, or {} for commands.",
            env!("CARGO_PKG_VERSION"),
            app.registry.models().len(),
            app.registry.provider_ids().len(),
            app.settings.prefix()
        ));
        if let Some(m) = &app.model {
            // Record the startup model in the session header (no extra entry
            // until the user actually switches models).
            app.session.header.model = Some(m.key());
        }
        if let Some(e) = model_error {
            app.error(e);
        }
        if app.provider.is_none() {
            app.notice("No model configured. Set OPENAI_API_KEY / ANTHROPIC_API_KEY or use /login, then /model.");
        }
        Ok(app)
    }

    pub fn notice(&mut self, text: impl Into<String>) {
        self.items.push(Item::Notice {
            text: text.into(),
            error: false,
        });
    }

    pub fn error(&mut self, text: impl Into<String>) {
        let t = text.into();
        self.status = t.clone();
        self.items.push(Item::Notice {
            text: t,
            error: true,
        });
    }

    pub fn status_line(&mut self, text: impl Into<String>) {
        self.status = text.into();
    }

    /// Switch the top tab bar: 0 Chat, 1 Sessions, 2 Models, 3 Settings, 4 Help.
    pub fn activate_tab(&mut self, idx: usize) {
        self.active_tab = idx;
        let prefix = self.settings.prefix();
        match idx {
            0 => {
                self.overlay = None;
                self.picker_action = None;
            }
            1 => {
                let _ = self.execute_line(&format!("{prefix}resume"));
            }
            2 => {
                let _ = self.execute_line(&format!("{prefix}model"));
            }
            3 => self.open_settings(),
            4 => {
                let _ = self.execute_line(&format!("{prefix}help"));
            }
            _ => {}
        }
    }

    pub fn reload(&mut self) {
        self.project_trusted = self.trust.is_trusted(&self.cwd);
        self.theme = Theme::resolve(
            &self.settings.theme,
            Some(&self.cwd),
            crate::theme::terminal_is_dark(),
        )
        .unwrap_or_else(|_| Theme::hoso());
        self.keymap = Keymap::new(&self.settings);
        self.auth = AuthStore::load();
        self.registry = Registry::build_with(&self.settings, &self.auth, true, true);
        self.context_files = context::discover(&self.cwd);
        self.skills = skills::discover(&self.cwd, self.project_trusted);
        self.extensions = extensions::discover(&self.cwd, &self.settings, self.project_trusted);
        self.templates = templates_for(&self.cwd, &self.extensions, self.project_trusted);
        self.web = WebContext::new(self.settings.web_search.clone());
        self.mcp
            .connect_all(&self.cwd, &self.settings, self.project_trusted);
        self.snapshots = if self.settings.snapshots {
            Snapshots::open(&self.cwd).ok().flatten()
        } else {
            None
        };
        // Keep the selected model if it still exists.
        if let Some(m) = self.model.clone() {
            match self.registry.find_model(&m.key()) {
                Ok((p, mm)) => {
                    self.provider = Some(p);
                    self.model = Some(mm);
                }
                Err(_) => self.select_first_model(),
            }
        } else {
            self.select_first_model();
        }
        let payload = serde_json::json!({"event": "reload", "cwd": self.cwd});
        for o in extensions::run_hooks(
            &self.extensions,
            extensions::HookEvent::Reload,
            &payload,
            &self.cwd,
        ) {
            if !o.message().is_empty() {
                self.notice(format!("[{}] {}", o.hook, o.message()));
            }
        }
        let summary = format!(
            "Reloaded: {} model(s), {} skill(s), {} extension(s), {} template(s), {} MCP server(s), {} context file(s), theme `{}`.",
            self.registry.models().len(),
            self.skills.len(),
            self.extensions.len(),
            self.templates.len(),
            self.mcp.servers.len(),
            self.context_files.len(),
            self.theme.name
        );
        self.notice(summary);
    }

    fn select_first_model(&mut self) {
        match provider::resolve_initial_model(&self.registry, &self.settings) {
            Some((p, m)) => {
                self.provider = Some(p);
                self.model = Some(m);
            }
            None => {
                self.provider = None;
                self.model = None;
            }
        }
    }

    pub fn load_session(&mut self, session: Session) -> Result<()> {
        self.session = session;
        self.pending_rollback = None;
        self.rebuild_transcript();
        Ok(())
    }

    /// Rebuild the visible transcript from the session's active branch.
    pub fn rebuild_transcript(&mut self) {
        self.items.clear();
        self.streaming_item = None;
        let chain: Vec<crate::session::Entry> =
            self.session.active_chain().into_iter().cloned().collect();
        for e in &chain {
            match e.kind.as_str() {
                "message" => {
                    if let Some(m) = &e.message {
                        self.push_message_item(m);
                    }
                }
                "compaction" => {
                    if let Some(s) = &e.summary {
                        self.items.push(Item::Notice {
                            text: format!("── context compacted ──\n{}", util::shorten(s, 400)),
                            error: false,
                        });
                    }
                }
                _ => {}
            }
        }
        self.scroll = 0;
    }

    fn push_message_item(&mut self, m: &Message) {
        use crate::types::Role;
        match m.role {
            Role::User => {
                let images = m
                    .content
                    .iter()
                    .filter(|b| matches!(b, crate::types::ContentBlock::Image { .. }))
                    .count();
                let text = m.text();
                self.items.push(Item::User {
                    text: text.trim().to_string(),
                    attachments: if images > 0 {
                        vec![format!("{images} image(s)")]
                    } else {
                        vec![]
                    },
                });
            }
            Role::Assistant => {
                let text = m.text();
                let thinking = m.thinking();
                if !text.trim().is_empty() || !thinking.trim().is_empty() {
                    self.items.push(Item::Assistant {
                        text,
                        thinking,
                        streaming: false,
                    });
                }
                for (_, name, input) in m.tool_uses() {
                    self.items.push(Item::Tool {
                        name,
                        input: util::shorten(&input.to_string(), 120),
                        output: None,
                        ok: true,
                    });
                }
            }
            Role::Tool => {
                for b in &m.content {
                    if let crate::types::ContentBlock::ToolResult {
                        content, is_error, ..
                    } = b
                    {
                        // Attach to the most recent pending tool item.
                        if let Some(Item::Tool { output, ok, .. }) = self
                            .items
                            .iter_mut()
                            .rev()
                            .find(|i| matches!(i, Item::Tool { output: None, .. }))
                        {
                            *output = Some(content.clone());
                            *ok = !is_error;
                        }
                    }
                }
            }
            Role::System => {}
        }
    }

    pub fn active_messages(&self) -> Vec<Message> {
        let vision = self
            .model
            .as_ref()
            .map(|m| m.supports_vision())
            .unwrap_or(false);
        self.session.messages_for(vision)
    }

    pub fn composer_char_count(&self) -> usize {
        self.composer.chars().count()
    }

    pub fn insert_char(&mut self, c: char) {
        let idx = byte_index(&self.composer, self.cursor);
        self.composer.insert(idx, c);
        self.cursor += 1;
        self.comp_index = 0;
    }

    pub fn insert_str(&mut self, s: &str) {
        let idx = byte_index(&self.composer, self.cursor);
        self.composer.insert_str(idx, s);
        self.cursor += s.chars().count();
        self.comp_index = 0;
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let start = byte_index(&self.composer, self.cursor - 1);
        let end = byte_index(&self.composer, self.cursor);
        self.composer.replace_range(start..end, "");
        self.cursor -= 1;
        self.comp_index = 0;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.composer_char_count() {
            return;
        }
        let start = byte_index(&self.composer, self.cursor);
        let end = byte_index(&self.composer, self.cursor + 1);
        self.composer.replace_range(start..end, "");
        self.comp_index = 0;
    }

    /// Delete the word before the cursor (Ctrl+W).
    pub fn delete_word(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.composer.chars().collect();
        let mut start = self.cursor;
        while start > 0 && chars[start - 1].is_whitespace() {
            start -= 1;
        }
        while start > 0 && !chars[start - 1].is_whitespace() {
            start -= 1;
        }
        let s = byte_index(&self.composer, start);
        let e = byte_index(&self.composer, self.cursor);
        self.composer.replace_range(s..e, "");
        self.cursor = start;
        self.comp_index = 0;
    }

    /// Selected completion index, clamped to the list length.
    pub fn completion_index(&self, len: usize) -> usize {
        if len == 0 {
            0
        } else {
            self.comp_index.min(len - 1)
        }
    }

    /// Recall an earlier prompt into the composer (Ctrl+P).
    pub fn history_prev(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let pos = match self.history_pos {
            Some(p) => p,
            None => {
                self.history_draft = self.composer.clone();
                self.input_history.len()
            }
        };
        if pos == 0 {
            return;
        }
        let p = pos - 1;
        self.history_pos = Some(p);
        self.composer = self.input_history[p].clone();
        self.cursor = self.composer.chars().count();
        self.comp_index = 0;
    }

    /// Move forward in prompt history, or restore the draft (Ctrl+N).
    pub fn history_next(&mut self) {
        let Some(pos) = self.history_pos else { return };
        if pos + 1 >= self.input_history.len() {
            self.history_pos = None;
            self.composer = std::mem::take(&mut self.history_draft);
        } else {
            self.history_pos = Some(pos + 1);
            self.composer = self.input_history[pos + 1].clone();
        }
        self.cursor = self.composer.chars().count();
        self.comp_index = 0;
    }

    /// Text before the cursor on the current line, used for @ and slash completion.
    pub fn current_token(&self) -> String {
        let before: String = self.composer.chars().take(self.cursor).collect();
        before
            .rsplit(|c: char| c.is_whitespace())
            .next()
            .unwrap_or("")
            .to_string()
    }

    /// Send the composer text to the model.
    pub fn submit(&mut self) {
        if self.running {
            self.notice("A turn is still running — press Esc to cancel.");
            return;
        }
        let text = self.composer.trim().to_string();
        if text.is_empty() {
            return;
        }
        // Submitting commits a staged rollback.
        if self.pending_rollback.is_some() {
            self.pending_rollback = None;
        }
        self.composer.clear();
        self.cursor = 0;
        self.comp_index = 0;
        if self
            .input_history
            .last()
            .map(|h| h != &text)
            .unwrap_or(true)
        {
            self.input_history.push(text.clone());
            if self.input_history.len() > 200 {
                self.input_history.remove(0);
            }
        }
        self.history_pos = None;
        self.history_draft.clear();

        let (Some(provider), Some(model)) = (self.provider.clone(), self.model.clone()) else {
            self.error("No model selected. Use /login or /model first.");
            self.composer = text;
            return;
        };

        let tokens = crate::attachments::extract_tokens(&text);
        let (clean_text, attached_blocks) = if tokens.is_empty() {
            (text.clone(), Vec::new())
        } else {
            crate::attachments::build_content(&text, &tokens, &self.cwd)
        };
        let mut content = Vec::new();
        if !clean_text.trim().is_empty() {
            content.push(crate::types::ContentBlock::Text {
                text: clean_text.clone(),
            });
        }
        content.extend(attached_blocks);
        let user_msg = Message {
            role: crate::types::Role::User,
            content,
        };

        // Extension on_user_prompt hooks may rewrite the prompt or annotate it.
        let payload = serde_json::json!({
            "event": "user_prompt",
            "session_id": self.session.header.id,
            "cwd": self.cwd,
            "prompt": clean_text,
        });
        for o in extensions::run_hooks(
            &self.extensions,
            extensions::HookEvent::UserPrompt,
            &payload,
            &self.cwd,
        ) {
            if !o.ok {
                self.notice(format!("[{}] {}", o.hook, o.message()));
            }
        }

        if let Err(e) = self.session.append_message(user_msg.clone()) {
            self.error(format!("failed to persist message: {e:#}"));
            return;
        }
        self.push_message_item(&user_msg);
        self.scroll = 0;
        self.streaming_item = None;
        self.turn_snapshots.clear();

        let history = self.active_messages();
        let tools =
            crate::tools::specs(self.web.any_provider(), !self.skills.is_empty(), &self.mcp);
        let system = crate::agent::build_system_prompt(
            &self.cwd,
            &model,
            &self.context_files,
            &self.skills,
            &tools,
            self.project_trusted,
        );

        let agent_req = AgentRequest {
            session_id: self.session.header.id.clone(),
            provider,
            model,
            system,
            messages: history,
            tools,
            cwd: self.cwd.clone(),
            thinking: self.settings.thinking,
            max_steps: self.settings.max_steps,
            skills: self.skills.clone(),
            extensions: self.extensions.clone(),
            web: self.web.clone(),
            mcp: std::mem::take(&mut self.mcp),
            snapshots: self.snapshots.take(),
            capture_snapshots: self.settings.snapshots,
        };

        let (tx, rx) = channel::<WorkerMsg>();
        self.worker_rx = Some(rx);
        self.running = true;
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        std::thread::spawn(move || {
            // Bridge agent events into the worker channel, preserving order
            // (the forwarder is joined before Finished is sent).
            let (ev_tx, ev_rx) = channel::<AgentEvent>();
            let tx_fwd = tx.clone();
            let forwarder = std::thread::spawn(move || {
                for ev in ev_rx {
                    if tx_fwd.send(WorkerMsg::Event(ev)).is_err() {
                        break;
                    }
                }
            });
            let res = crate::agent::run(agent_req, ev_tx, cancel);
            let _ = forwarder.join();
            let _ = tx.send(WorkerMsg::Finished(res));
        });
        self.status_line(format!(
            "{} is thinking… (Esc to cancel)",
            self.model
                .as_ref()
                .map(|m| m.id.clone())
                .unwrap_or_default()
        ));
    }

    /// Drain worker messages. Returns true when something changed.
    pub fn poll_worker(&mut self) -> bool {
        let mut changed = false;
        if let Some(rx) = self.discovery_rx.take() {
            match rx.try_recv() {
                Ok(reg) => {
                    let current = self.model.as_ref().map(|m| m.key());
                    self.registry = reg;
                    if let Some(key) = current {
                        if let Ok((p, m)) = self.registry.find_model(&key) {
                            self.provider = Some(p);
                            self.model = Some(m);
                        }
                    } else if let Some((p, m)) =
                        provider::resolve_initial_model(&self.registry, &self.settings)
                    {
                        self.provider = Some(p);
                        self.model = Some(m);
                    }
                    changed = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => self.discovery_rx = Some(rx),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }
        if let Some(rx) = self.mcp_rx.take() {
            match rx.try_recv() {
                Ok(m) => {
                    self.mcp = m;
                    changed = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => self.mcp_rx = Some(rx),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {}
            }
        }
        let Some(rx) = self.worker_rx.take() else {
            return changed;
        };
        let mut finished = false;
        loop {
            match rx.try_recv() {
                Ok(WorkerMsg::Event(ev)) => {
                    changed = true;
                    self.handle_agent_event(ev);
                }
                Ok(WorkerMsg::Finished(res)) => {
                    changed = true;
                    finished = true;
                    self.finish_turn(res);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    if self.running {
                        // The worker died before it sent Finished; release the UI.
                        self.running = false;
                        self.streaming_item = None;
                        self.error("turn worker stopped unexpectedly");
                    }
                    finished = true;
                    break;
                }
            }
        }
        if !finished {
            self.worker_rx = Some(rx);
        }
        changed
    }

    fn handle_agent_event(&mut self, ev: AgentEvent) {
        match ev {
            AgentEvent::TextDelta(t) => {
                let idx = self.ensure_streaming_item();
                if let Some(Item::Assistant { text, .. }) = self.items.get_mut(idx) {
                    text.push_str(&t);
                }
            }
            AgentEvent::ThinkingDelta(t) => {
                let idx = self.ensure_streaming_item();
                if let Some(Item::Assistant { thinking, .. }) = self.items.get_mut(idx) {
                    thinking.push_str(&t);
                }
            }
            AgentEvent::ToolStart { name, input } => {
                self.items.push(Item::Tool {
                    name,
                    input: util::shorten(&input.to_string(), 160),
                    output: None,
                    ok: true,
                });
            }
            AgentEvent::ToolEnd {
                name: _,
                ok,
                output,
            } => {
                if let Some(Item::Tool {
                    output: o, ok: k, ..
                }) = self
                    .items
                    .iter_mut()
                    .rev()
                    .find(|i| matches!(i, Item::Tool { output: None, .. }))
                {
                    *o = Some(output);
                    *k = ok;
                }
            }
            AgentEvent::StepFinished {
                index,
                message,
                usage,
            } => {
                if let Some(Item::Assistant { streaming, .. }) =
                    self.streaming_item.and_then(|i| self.items.get_mut(i))
                {
                    *streaming = false;
                }
                self.streaming_item = None;
                self.usage.input_tokens += usage.input_tokens;
                self.usage.output_tokens += usage.output_tokens;
                let _ = (index, message);
            }
            AgentEvent::Notice(t) => self.notice(t),
            AgentEvent::Error(e) => self.error(e),
            AgentEvent::Done => {}
        }
    }

    fn ensure_streaming_item(&mut self) -> usize {
        if let Some(i) = self.streaming_item {
            return i;
        }
        self.items.push(Item::Assistant {
            text: String::new(),
            thinking: String::new(),
            streaming: true,
        });
        let i = self.items.len() - 1;
        self.streaming_item = Some(i);
        i
    }

    fn finish_turn(&mut self, res: AgentResult) {
        let error = res.error.clone();
        let cancelled = res.cancelled;
        crate::agent::commit_turn(&mut self.session, &res);
        self.mcp = res.mcp;
        self.turn_snapshots = res.steps;
        self.snapshots = if self.settings.snapshots {
            Snapshots::open(&self.cwd).ok().flatten()
        } else {
            None
        };
        self.running = false;
        self.streaming_item = None;
        if let Some(e) = error {
            self.error(format!("turn failed: {e}"));
        } else if cancelled {
            self.notice("Turn cancelled.");
        }
        let stats = self.session.stats();
        self.status_line(format!(
            "~{} tokens in context · session {} · {}",
            stats.tokens_estimate,
            &self.session.header.id[..8.min(self.session.header.id.len())],
            self.model
                .as_ref()
                .map(|m| m.id.clone())
                .unwrap_or_default()
        ));
        // Auto-compaction check.
        if let Some(m) = &self.model {
            let limit = m.context_window.unwrap_or(128_000);
            let pct = self.settings.compact_threshold_percent as u64;
            if limit > 0 && stats.tokens_estimate * 100 / limit >= pct {
                self.notice(format!(
                    "Context is at ~{}% of the model window — run {}compact to reduce it.",
                    stats.tokens_estimate * 100 / limit,
                    self.settings.prefix()
                ));
            }
        }
    }
}

fn templates_for(
    cwd: &Path,
    extensions: &[Extension],
    project_trusted: bool,
) -> Vec<CommandTemplate> {
    let mut out = extensions::discover_templates(cwd, project_trusted);
    for e in extensions {
        if e.enabled {
            out.extend(e.commands.clone());
        }
    }
    out
}

fn paths_ensure() {
    let _ = crate::paths::ensure_dirs();
}

pub fn byte_index(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

/// Copy text to the clipboard using a platform tool, falling back to OSC 52.
pub fn copy_to_clipboard(text: &str) -> bool {
    let mut ok = false;
    #[cfg(target_os = "windows")]
    {
        use std::io::Write;
        if let Ok(mut child) = std::process::Command::new("clip.exe")
            .stdin(std::process::Stdio::piped())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
            ok = true;
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::io::Write;
        if let Ok(mut child) = std::process::Command::new("pbcopy")
            .stdin(std::process::Stdio::piped())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
            ok = true;
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        use std::io::Write;
        for tool in ["wl-copy", "xclip", "xsel"] {
            let mut cmd = std::process::Command::new(tool);
            match tool {
                "xclip" => {
                    cmd.args(["-selection", "clipboard"]);
                }
                "xsel" => {
                    cmd.arg("--clipboard").arg("--input");
                }
                _ => {}
            }
            cmd.stdin(std::process::Stdio::piped());
            if let Ok(mut child) = cmd.spawn() {
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                let _ = child.wait();
                ok = true;
                break;
            }
        }
    }
    if !ok {
        use std::io::Write;
        let encoded = crate::attachments::base64(text.as_bytes());
        let seq = format!("\x1b]52;c;{encoded}\x07");
        let mut out = std::io::stdout();
        let _ = out.write_all(seq.as_bytes());
        let _ = out.flush();
        ok = true;
    }
    ok
}

/// Suggested default model label for status display.
pub fn model_label(model: Option<&ModelInfo>) -> String {
    match model {
        Some(m) => m.key(),
        None => "(no model)".into(),
    }
}

/// Thinking level display.
pub fn thinking_label(level: ThinkingLevel) -> &'static str {
    level.as_str()
}
