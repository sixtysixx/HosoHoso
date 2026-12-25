//! Model/settings commands, overlays and inline completion for [`App`].

use crossterm::event::KeyCode;

use crate::app::{App, Overlay, PickerAction, PickerItem};
use crate::config::ThinkingLevel;
use crate::provider;

pub const SETTINGS_COUNT: usize = 12;

impl App {
    pub fn open_settings(&mut self) {
        self.overlay = Some(Overlay::Settings { index: 0 });
    }

    pub fn settings_items(&self) -> Vec<(String, String, String)> {
        vec![
            (
                "Theme".into(),
                self.settings.theme.clone(),
                "colour palette for the UI and exports".into(),
            ),
            (
                "Snapshots".into(),
                on_off(self.settings.snapshots).into(),
                "capture file state per step for /undo".into(),
            ),
            (
                "Snapcompact".into(),
                on_off(self.settings.snapcompact).into(),
                "bitmap-frame compaction for vision models".into(),
            ),
            (
                "Auto-discovery".into(),
                on_off(self.settings.auto_discovery).into(),
                "probe provider model lists from env keys".into(),
            ),
            (
                "Slash prefix".into(),
                self.settings.prefix(),
                "character that introduces commands".into(),
            ),
            (
                "Leader key".into(),
                self.settings.leader_key.clone(),
                "prefix for leader shortcuts".into(),
            ),
            (
                "Thinking".into(),
                self.settings.thinking.as_str().into(),
                "default reasoning effort".into(),
            ),
            (
                "Compact threshold".into(),
                format!("{}%", self.settings.compact_threshold_percent),
                "context usage that warns to compact".into(),
            ),
            (
                "Max steps".into(),
                self.settings.max_steps.to_string(),
                "tool round trips per prompt".into(),
            ),
            (
                "Banner".into(),
                on_off(self.settings.show_banner).into(),
                "show the startup banner".into(),
            ),
            (
                "Model".into(),
                crate::app::model_label(self.model.as_ref()),
                "selected provider/model".into(),
            ),
            (
                "Scoped models".into(),
                format!("{} selected", self.settings.scoped_models.len()),
                "models used by interactive cycling".into(),
            ),
        ]
    }

    pub fn cycle_setting(&mut self, index: usize) {
        match index {
            0 => {
                let names = crate::theme::Theme::available(Some(&self.cwd));
                let cur = names
                    .iter()
                    .position(|n| n == &self.settings.theme)
                    .unwrap_or(0);
                let next = names[(cur + 1) % names.len()].clone();
                self.settings.theme = next.clone();
                match crate::theme::Theme::resolve(
                    &next,
                    Some(&self.cwd),
                    crate::theme::terminal_is_dark(),
                ) {
                    Ok(t) => self.theme = t,
                    Err(e) => self.error(format!("{e:#}")),
                }
            }
            1 => self.settings.snapshots = !self.settings.snapshots,
            2 => self.settings.snapcompact = !self.settings.snapcompact,
            3 => self.settings.auto_discovery = !self.settings.auto_discovery,
            4 => {
                let opts = ["/", "|", "!", ":", "."];
                let cur = opts
                    .iter()
                    .position(|o| *o == self.settings.slash_prefix)
                    .unwrap_or(0);
                self.settings.slash_prefix = opts[(cur + 1) % opts.len()].to_string();
            }
            5 => {
                let opts = ["ctrl+x", "ctrl+b", "ctrl+space", "alt+x"];
                let cur = opts
                    .iter()
                    .position(|o| *o == self.settings.leader_key)
                    .unwrap_or(0);
                self.settings.leader_key = opts[(cur + 1) % opts.len()].to_string();
                self.keymap = crate::keybinds::Keymap::new(&self.settings);
            }
            6 => {
                self.settings.thinking = self.settings.thinking.cycle();
                let t = self.settings.thinking.as_str().to_string();
                let _ = self.session.set_thinking(&t);
            }
            7 => {
                let opts = [60u8, 70, 75, 80, 85, 90, 95];
                let cur = opts
                    .iter()
                    .position(|o| *o == self.settings.compact_threshold_percent)
                    .unwrap_or(3);
                self.settings.compact_threshold_percent = opts[(cur + 1) % opts.len()];
            }
            8 => {
                let opts = [8u32, 12, 16, 24, 32, 48, 64];
                let cur = opts
                    .iter()
                    .position(|o| *o == self.settings.max_steps)
                    .unwrap_or(1);
                self.settings.max_steps = opts[(cur + 1) % opts.len()];
            }
            9 => self.settings.show_banner = !self.settings.show_banner,
            10 => {
                self.overlay = None;
                self.cmd_model("");
            }
            11 => {
                self.overlay = None;
                self.cmd_scoped_models();
            }
            _ => {}
        }
        if index != 10 && index != 11 {
            if let Err(e) = self.settings.save() {
                self.error(format!("failed to save settings: {e:#}"));
            } else {
                self.status_line("settings saved");
            }
        }
    }

    pub fn cmd_model(&mut self, spec: &str) {
        if spec.is_empty() {
            let models = self.registry.models();
            if models.is_empty() {
                self.error("No models discovered. Set a provider API key (e.g. OPENAI_API_KEY) or add one in models.json, then /reload.");
                return;
            }
            let items: Vec<PickerItem> = models
                .iter()
                .map(|m| PickerItem {
                    label: m.key(),
                    hint: format!(
                        "{}{}{}",
                        if m.supports_vision() { "vision " } else { "" },
                        if m.reasoning { "reasoning " } else { "" },
                        m.context_window
                            .map(|c| format!("{}k ctx", c / 1000))
                            .unwrap_or_default()
                    )
                    .trim()
                    .to_string(),
                    value: m.key(),
                })
                .collect();
            let current = self.model.as_ref().map(|m| m.key()).unwrap_or_default();
            let index = items.iter().position(|i| i.value == current).unwrap_or(0);
            self.picker_action = Some(PickerAction::Model);
            self.overlay = Some(Overlay::Picker {
                title: "Select model".into(),
                items,
                index,
                query: String::new(),
            });
            return;
        }
        match self.registry.find_model(spec) {
            Ok((p, m)) => {
                self.provider = Some(p);
                self.model = Some(m.clone());
                self.settings.model = Some(m.key());
                let _ = self.settings.save();
                let _ = self.session.set_model(&m.key());
                let id = m.id.clone();
                self.notice(format!("Model set to `{}`.", m.key()));
                self.status_line(format!("model: {id}"));
            }
            Err(e) => self.error(format!("{e:#}")),
        }
    }

    pub fn cmd_thinking(&mut self, arg: &str) {
        if arg.is_empty() {
            self.settings.thinking = self.settings.thinking.cycle();
        } else {
            match ThinkingLevel::parse(arg) {
                Some(l) => self.settings.thinking = l,
                None => {
                    self.error("thinking level must be one of: off, minimal, low, medium, high");
                    return;
                }
            }
        }
        let t = self.settings.thinking.as_str().to_string();
        let _ = self.settings.save();
        let _ = self.session.set_thinking(&t);
        self.notice(format!("Thinking level: {t}"));
    }

    pub fn cmd_scoped_models(&mut self) {
        let models = self.registry.models();
        if models.is_empty() {
            self.error("No models available.");
            return;
        }
        let items: Vec<PickerItem> = models
            .iter()
            .map(|m| {
                let key = m.key();
                let mark = if self.settings.scoped_models.contains(&key) {
                    "[x]"
                } else {
                    "[ ]"
                };
                PickerItem {
                    label: format!("{mark} {key}"),
                    hint: String::new(),
                    value: key,
                }
            })
            .collect();
        self.overlay = Some(Overlay::MultiPicker {
            title: "Scoped models (Enter toggles, Esc closes)".into(),
            items,
            index: 0,
        });
    }

    pub fn cmd_login(&mut self, args: &str) {
        let mut parts = args.split_whitespace();
        let provider = parts.next().map(|s| s.to_string());
        let key = parts.next().map(|s| s.to_string());
        match provider {
            None => {
                let mut items: Vec<PickerItem> = Vec::new();
                for b in provider::BUILTINS {
                    items.push(PickerItem {
                        label: b.id.to_string(),
                        hint: format!("{} · env {}", b.base_url, b.key_env),
                        value: b.id.to_string(),
                    });
                }
                for (id, p) in &self.registry.providers {
                    if !items.iter().any(|i| &i.value == id) {
                        items.push(PickerItem {
                            label: id.clone(),
                            hint: format!("custom · {}", p.base_url),
                            value: id.clone(),
                        });
                    }
                }
                self.picker_action = Some(PickerAction::Login);
                self.overlay = Some(Overlay::Picker {
                    title: "Add provider authentication".into(),
                    items,
                    index: 0,
                    query: String::new(),
                });
            }
            Some(prov) => self.login_with(&prov, key.as_deref()),
        }
    }

    pub fn login_with(&mut self, provider: &str, key: Option<&str>) {
        if let Some(k) = key.filter(|k| !k.trim().is_empty()) {
            self.auth.set(provider, k.trim());
            match self.auth.save() {
                Ok(_) => {
                    self.notice(format!("Saved API key for `{provider}`."));
                    self.reload();
                }
                Err(e) => self.error(format!("failed to save credentials: {e:#}")),
            }
            return;
        }
        // Otherwise pick up an environment variable for that provider.
        let env_name = provider::BUILTINS
            .iter()
            .find(|b| b.id == provider)
            .map(|b| b.key_env.to_string())
            .unwrap_or_else(|| {
                self.registry
                    .providers
                    .get(provider)
                    .and_then(|p| p.api_key_env.clone())
                    .unwrap_or_else(|| {
                        format!("{}_API_KEY", provider.to_uppercase().replace('-', "_"))
                    })
            });
        match std::env::var(&env_name) {
            Ok(v) if !v.trim().is_empty() => {
                self.auth.set(provider, v.trim());
                match self.auth.save() {
                    Ok(_) => {
                        self.notice(format!("Imported {env_name} into {} credentials.", provider));
                        self.reload();
                    }
                    Err(e) => self.error(format!("failed to save credentials: {e:#}")),
                }
            }
            _ => self.show_text(
                "Add provider authentication",
                format!(
                    "No credentials found for `{provider}`.\n\nEither:\n  · export {env_name}=... and run {}login {provider}\n  · run {}login {provider} <api-key> to save it to auth.json\n  · for a custom endpoint add a provider entry to {}",
                    self.settings.prefix(),
                    self.settings.prefix(),
                    crate::paths::models_path().display()
                ),
            ),
        }
    }

    pub fn cmd_logout(&mut self) {
        let keys: Vec<String> = self.auth.keys.keys().cloned().collect();
        if keys.is_empty() {
            self.notice("No saved provider credentials. Environment API keys are not stored by HosoHarness.");
            return;
        }
        let items: Vec<PickerItem> = keys
            .into_iter()
            .map(|k| PickerItem {
                label: k.clone(),
                hint: "saved in auth.json".into(),
                value: k,
            })
            .collect();
        self.picker_action = Some(PickerAction::Logout);
        self.overlay = Some(Overlay::Picker {
            title: "Remove provider authentication".into(),
            items,
            index: 0,
            query: String::new(),
        });
    }

    pub fn close_overlay(&mut self) {
        self.overlay = None;
        self.picker_action = None;
        self.active_tab = 0;
    }

    pub fn overlay_key(&mut self, code: KeyCode) -> bool {
        let Some(overlay) = self.overlay.clone() else {
            return false;
        };
        match overlay {
            Overlay::Text {
                title,
                body,
                scroll,
            } => match code {
                KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') => self.close_overlay(),
                KeyCode::Up | KeyCode::Char('k') => {
                    self.overlay = Some(Overlay::Text {
                        title,
                        body,
                        scroll: scroll.saturating_sub(1),
                    });
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.overlay = Some(Overlay::Text {
                        title,
                        body,
                        scroll: scroll + 1,
                    });
                }
                KeyCode::PageUp => {
                    self.overlay = Some(Overlay::Text {
                        title,
                        body,
                        scroll: scroll.saturating_sub(10),
                    });
                }
                KeyCode::PageDown => {
                    self.overlay = Some(Overlay::Text {
                        title,
                        body,
                        scroll: scroll + 10,
                    });
                }
                _ => {}
            },
            Overlay::Picker {
                title,
                items,
                index,
                mut query,
            } => match code {
                KeyCode::Esc => self.close_overlay(),
                KeyCode::Up => {
                    let count = filtered_picker(&items, &query).len();
                    let i = if count == 0 || index == 0 {
                        count.saturating_sub(1)
                    } else {
                        index - 1
                    };
                    self.overlay = Some(Overlay::Picker {
                        title,
                        items,
                        index: i,
                        query,
                    });
                }
                KeyCode::Down => {
                    let count = filtered_picker(&items, &query).len();
                    let i = if count == 0 {
                        0
                    } else if index + 1 >= count {
                        0
                    } else {
                        index + 1
                    };
                    self.overlay = Some(Overlay::Picker {
                        title,
                        items,
                        index: i,
                        query,
                    });
                }
                KeyCode::Backspace => {
                    query.pop();
                    self.overlay = Some(Overlay::Picker {
                        title,
                        items,
                        index: 0,
                        query,
                    });
                }
                KeyCode::Char(c) => {
                    query.push(c);
                    self.overlay = Some(Overlay::Picker {
                        title,
                        items,
                        index: 0,
                        query,
                    });
                }
                KeyCode::Enter => self.picker_confirm(),
                _ => {}
            },
            Overlay::MultiPicker {
                title,
                mut items,
                mut index,
            } => match code {
                KeyCode::Esc => self.close_overlay(),
                KeyCode::Up | KeyCode::Char('k') => {
                    index = if index == 0 {
                        items.len().saturating_sub(1)
                    } else {
                        index - 1
                    };
                    self.overlay = Some(Overlay::MultiPicker {
                        title,
                        items,
                        index,
                    });
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    index = if index + 1 >= items.len() {
                        0
                    } else {
                        index + 1
                    };
                    self.overlay = Some(Overlay::MultiPicker {
                        title,
                        items,
                        index,
                    });
                }
                KeyCode::Enter => {
                    if let Some(item) = items.get_mut(index) {
                        let key = item.value.clone();
                        if let Some(pos) =
                            self.settings.scoped_models.iter().position(|k| k == &key)
                        {
                            self.settings.scoped_models.remove(pos);
                            item.label = format!("[ ] {key}");
                        } else {
                            self.settings.scoped_models.push(key.clone());
                            item.label = format!("[x] {key}");
                        }
                        let _ = self.settings.save();
                    }
                    self.overlay = Some(Overlay::MultiPicker {
                        title,
                        items,
                        index,
                    });
                }
                _ => {}
            },
            Overlay::Settings { index } => match code {
                KeyCode::Esc => self.close_overlay(),
                KeyCode::Up | KeyCode::Char('k') => {
                    let i = if index == 0 {
                        SETTINGS_COUNT - 1
                    } else {
                        index - 1
                    };
                    self.overlay = Some(Overlay::Settings { index: i });
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    let i = (index + 1) % SETTINGS_COUNT;
                    self.overlay = Some(Overlay::Settings { index: i });
                }
                KeyCode::Enter | KeyCode::Right | KeyCode::Char(' ') => {
                    let was = self.overlay.clone();
                    self.cycle_setting(index);
                    if matches!(self.overlay, Some(Overlay::Settings { .. })) && was.is_some() {
                        self.overlay = Some(Overlay::Settings { index });
                    }
                }
                _ => {}
            },
        }
        true
    }

    pub fn picker_confirm(&mut self) {
        let Some(Overlay::Picker {
            items,
            index,
            query,
            ..
        }) = self.overlay.clone()
        else {
            return;
        };
        let filtered = filtered_picker(&items, &query);
        let Some(item) = filtered.get(index).cloned() else {
            self.close_overlay();
            return;
        };
        let action = self.picker_action.clone();
        self.close_overlay();
        match action {
            Some(PickerAction::Resume) => {
                match crate::session::Session::load(std::path::Path::new(&item.value)) {
                    Ok(s) => {
                        let id = s.header.id.clone();
                        let _ = self.load_session(s);
                        self.notice(format!("Resumed session {}.", &id[..8.min(id.len())]));
                    }
                    Err(e) => self.error(format!("failed to load session: {e:#}")),
                }
            }
            Some(PickerAction::Model) => self.cmd_model(&item.value),
            Some(PickerAction::Fork) => {
                let text = self
                    .session
                    .entry(&item.value)
                    .and_then(|e| e.message.as_ref().map(|m| m.text()))
                    .unwrap_or_default();
                match self.session.fork_before(&item.value) {
                    Ok(new) => {
                        let _ = self.load_session(new);
                        self.composer = text;
                        self.cursor = self.composer.chars().count();
                        self.notice("Forked into a new session — the prompt is in the composer.");
                    }
                    Err(e) => self.error(format!("fork failed: {e:#}")),
                }
            }
            Some(PickerAction::Tree) => match self.session.checkout(&item.value) {
                Ok(_) => {
                    self.rebuild_transcript();
                    self.notice(format!("Checked out entry {}.", item.value));
                }
                Err(e) => self.error(format!("checkout failed: {e:#}")),
            },
            Some(PickerAction::Login) => self.login_with(&item.value, None),
            Some(PickerAction::Logout) => {
                let prov = item.value.clone();
                self.auth.remove(&prov);
                match self.auth.save() {
                    Ok(_) => {
                        self.notice(format!("Removed saved credentials for `{prov}`."));
                        self.reload();
                    }
                    Err(e) => self.error(format!("failed to save credentials: {e:#}")),
                }
            }
            Some(PickerAction::Mcp(_)) | None => {}
        }
    }

    /// Completion candidates for the token under the cursor.
    /// Returns (insert_text, description) pairs.
    pub fn inline_completions(&self) -> Vec<(String, String)> {
        let token = self.current_token();
        if token.starts_with('@') && token.len() > 1 {
            let fragment = &token[1..];
            return crate::attachments::complete(&self.cwd, fragment)
                .into_iter()
                .map(|c| (format!("@{c}"), String::new()))
                .collect();
        }
        let prefix = self.settings.prefix();
        if token.starts_with(&prefix) {
            return crate::commands::complete(&token, &prefix, &self.templates);
        }
        Vec::new()
    }

    /// Replace the current token with a completion insertion.
    pub fn apply_completion(&mut self, insert: &str) {
        let token_len = self.current_token().chars().count();
        let start = self.cursor.saturating_sub(token_len);
        let s = crate::app::byte_index(&self.composer, start);
        let e = crate::app::byte_index(&self.composer, self.cursor);
        self.composer.replace_range(s..e, insert);
        self.cursor = start + insert.chars().count();
        self.comp_index = 0;
    }
}

fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

/// Items whose label, hint or value contains every whitespace-separated
/// term in `query`, case-insensitive. Keeps the original order.
pub fn filtered_picker(items: &[PickerItem], query: &str) -> Vec<PickerItem> {
    let terms: Vec<String> = query.split_whitespace().map(|t| t.to_lowercase()).collect();
    if terms.is_empty() {
        return items.to_vec();
    }
    items
        .iter()
        .filter(|item| {
            let hay = format!("{} {} {}", item.label, item.hint, item.value).to_lowercase();
            terms.iter().all(|t| hay.contains(t))
        })
        .cloned()
        .collect()
}
