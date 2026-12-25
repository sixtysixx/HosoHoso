//! Keybindings: chord parsing, defaults, `<leader>` sequences and user overrides.
//!
//! Combos are written as `ctrl+shift+p`, `alt+enter`, `f1`, `esc`, or
//! `leader+u` (the leader key comes from `settings.leader_key`, default
//! `ctrl+x`). Overrides come from `~/.hosoharness/keybinds.json` and
//! `settings.keybinds`, e.g. `{ "undo": "leader+z" }`.

use std::collections::HashMap;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use serde::{Deserialize, Serialize};

use crate::config::Settings;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Submit,
    Newline,
    Interrupt,
    Undo,
    Redo,
    Quit,
    Hotkeys,
    Settings,
    Reload,
    CopyLast,
    CycleModel,
    CycleThinking,
    AttachFile,
    ScrollUp,
    ScrollDown,
    PageUp,
    PageDown,
    Bottom,
    SessionTree,
    CommandPalette,
}

impl Action {
    pub fn key(&self) -> &'static str {
        match self {
            Action::Submit => "submit",
            Action::Newline => "newline",
            Action::Interrupt => "interrupt",
            Action::Undo => "undo",
            Action::Redo => "redo",
            Action::Quit => "quit",
            Action::Hotkeys => "hotkeys",
            Action::Settings => "settings",
            Action::Reload => "reload",
            Action::CopyLast => "copy_last",
            Action::CycleModel => "cycle_model",
            Action::CycleThinking => "cycle_thinking",
            Action::AttachFile => "attach_file",
            Action::ScrollUp => "scroll_up",
            Action::ScrollDown => "scroll_down",
            Action::PageUp => "page_up",
            Action::PageDown => "page_down",
            Action::Bottom => "bottom",
            Action::SessionTree => "session_tree",
            Action::CommandPalette => "command_palette",
        }
    }

    pub fn all() -> &'static [Action] {
        &[
            Action::Submit,
            Action::Newline,
            Action::Interrupt,
            Action::Undo,
            Action::Redo,
            Action::Quit,
            Action::Hotkeys,
            Action::Settings,
            Action::Reload,
            Action::CopyLast,
            Action::CycleModel,
            Action::CycleThinking,
            Action::AttachFile,
            Action::ScrollUp,
            Action::ScrollDown,
            Action::PageUp,
            Action::PageDown,
            Action::Bottom,
            Action::SessionTree,
            Action::CommandPalette,
        ]
    }

    pub fn description(&self) -> &'static str {
        match self {
            Action::Submit => "Submit the composer",
            Action::Newline => "Insert a newline in the composer",
            Action::Interrupt => "Interrupt / cancel the staged rollback or overlay",
            Action::Undo => "Stage the previous message rollback (/undo)",
            Action::Redo => "Cancel the staged rollback (/redo)",
            Action::Quit => "Quit HosoHarness",
            Action::Hotkeys => "Show active keyboard shortcuts (/hotkeys)",
            Action::Settings => "Open settings (/settings)",
            Action::Reload => {
                "Reload keybindings, extensions, skills, templates, themes and context files"
            }
            Action::CopyLast => "Copy the last assistant message (/copy)",
            Action::CycleModel => "Cycle through scoped models",
            Action::CycleThinking => "Cycle the thinking level",
            Action::AttachFile => "Attach a file with @",
            Action::ScrollUp => "Scroll transcript up",
            Action::ScrollDown => "Scroll transcript down",
            Action::PageUp => "Page transcript up",
            Action::PageDown => "Page transcript down",
            Action::Bottom => "Jump to the bottom of the transcript",
            Action::SessionTree => "Open the session tree",
            Action::CommandPalette => "Open the slash command palette",
        }
    }

    fn default_combos(&self) -> &'static [&'static str] {
        match self {
            Action::Submit => &["enter"],
            Action::Newline => &["shift+enter", "alt+enter", "ctrl+j"],
            Action::Interrupt => &["esc"],
            Action::Undo => &["leader+u"],
            Action::Redo => &["leader+r"],
            Action::Quit => &["ctrl+c"],
            Action::Hotkeys => &["f1"],
            Action::Settings => &["leader+s"],
            Action::Reload => &["leader+l"],
            Action::CopyLast => &["leader+c"],
            Action::CycleModel => &["leader+m"],
            Action::CycleThinking => &["leader+t"],
            Action::AttachFile => &["leader+o"],
            Action::ScrollUp => &["up"],
            Action::ScrollDown => &["down"],
            Action::PageUp => &["pageup"],
            Action::PageDown => &["pagedown"],
            Action::Bottom => &["end"],
            Action::SessionTree => &["leader+b"],
            Action::CommandPalette => &["leader+k"],
        }
    }
}

/// A normalized key chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Chord {
    pub modifiers: KeyModifiers,
    pub code: KeyCode,
}

impl Chord {
    pub fn from_event(ev: &KeyEvent) -> Option<Chord> {
        let mut modifiers = ev.modifiers;
        // Crossterm reports SHIFT for shifted letters; normalize to make
        // `shift+enter` and `enter` distinct but letters case-insensitive.
        if matches!(ev.code, KeyCode::Char(_)) {
            modifiers.remove(KeyModifiers::SHIFT);
        }
        modifiers.remove(KeyModifiers::NONE);
        Some(Chord {
            modifiers,
            code: ev.code,
        })
    }

    pub fn parse(spec: &str) -> Option<Chord> {
        let s = spec.trim().to_ascii_lowercase();
        let s = s.strip_prefix("leader+").map(|_| s.as_str()).unwrap_or(&s);
        let parts: Vec<&str> = s.split('+').filter(|p| !p.is_empty()).collect();
        if parts.is_empty() {
            return None;
        }
        let mut mods = KeyModifiers::NONE;
        let mut code = None;
        for part in parts {
            match part {
                "ctrl" | "control" => mods |= KeyModifiers::CONTROL,
                "shift" => mods |= KeyModifiers::SHIFT,
                "alt" | "meta" | "option" => mods |= KeyModifiers::ALT,
                "esc" | "escape" => code = Some(KeyCode::Esc),
                "enter" | "return" => code = Some(KeyCode::Enter),
                "tab" => code = Some(KeyCode::Tab),
                "backtab" => code = Some(KeyCode::BackTab),
                "space" => code = Some(KeyCode::Char(' ')),
                "backspace" => code = Some(KeyCode::Backspace),
                "delete" | "del" => code = Some(KeyCode::Delete),
                "insert" | "ins" => code = Some(KeyCode::Insert),
                "home" => code = Some(KeyCode::Home),
                "end" => code = Some(KeyCode::End),
                "pageup" | "pgup" => code = Some(KeyCode::PageUp),
                "pagedown" | "pgdn" => code = Some(KeyCode::PageDown),
                "up" => code = Some(KeyCode::Up),
                "down" => code = Some(KeyCode::Down),
                "left" => code = Some(KeyCode::Left),
                "right" => code = Some(KeyCode::Right),
                other => {
                    if let Some(n) = other.strip_prefix('f').and_then(|n| n.parse::<u8>().ok()) {
                        code = Some(KeyCode::F(n));
                    } else if other.chars().count() == 1 {
                        code = Some(KeyCode::Char(other.chars().next().unwrap()));
                    } else {
                        return None;
                    }
                }
            }
        }
        Some(Chord {
            modifiers: mods,
            code: code?,
        })
    }

    pub fn label(&self) -> String {
        let mut parts = Vec::new();
        if self.modifiers.contains(KeyModifiers::CONTROL) {
            parts.push("ctrl".to_string());
        }
        if self.modifiers.contains(KeyModifiers::ALT) {
            parts.push("alt".to_string());
        }
        if self.modifiers.contains(KeyModifiers::SHIFT) {
            parts.push("shift".to_string());
        }
        let key = match self.code {
            KeyCode::Char(' ') => "space".to_string(),
            KeyCode::Char(c) => c.to_string(),
            KeyCode::Enter => "enter".into(),
            KeyCode::Esc => "esc".into(),
            KeyCode::Tab => "tab".into(),
            KeyCode::BackTab => "shift+tab".into(),
            KeyCode::Backspace => "backspace".into(),
            KeyCode::Delete => "delete".into(),
            KeyCode::Insert => "insert".into(),
            KeyCode::Home => "home".into(),
            KeyCode::End => "end".into(),
            KeyCode::PageUp => "pageup".into(),
            KeyCode::PageDown => "pagedown".into(),
            KeyCode::Up => "up".into(),
            KeyCode::Down => "down".into(),
            KeyCode::Left => "left".into(),
            KeyCode::Right => "right".into(),
            KeyCode::F(n) => format!("f{n}"),
            _ => "?".into(),
        };
        parts.push(key);
        parts.join("+")
    }
}

/// Result of feeding a key chord to the keymap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolved {
    Action(Action),
    /// The leader key was pressed; the next chord completes the sequence.
    LeaderPending,
    Unbound,
}

#[derive(Debug, Clone)]
pub struct Keymap {
    pub leader: Chord,
    /// canonical combo label (with `leader+` prefix for leader sequences) -> action
    map: HashMap<String, Action>,
    pending_leader: bool,
    pub overrides: HashMap<Action, String>,
}

impl Keymap {
    pub fn new(settings: &Settings) -> Self {
        let leader = Chord::parse(&settings.leader_key).unwrap_or(Chord {
            modifiers: KeyModifiers::CONTROL,
            code: KeyCode::Char('x'),
        });
        let mut map = HashMap::new();
        for action in Action::all() {
            for combo in action.default_combos() {
                map.insert(combo.to_string(), *action);
            }
        }
        let mut overrides = HashMap::new();
        let file_overrides = Self::load_file_overrides();
        let mut merged = file_overrides;
        for (k, v) in &settings.keybinds {
            merged.insert(k.clone(), v.clone());
        }
        for (key, val) in merged {
            if let Some(action) = Action::all().iter().find(|a| a.key() == key) {
                // remove old bindings for this action, then set the new one
                map.retain(|_, a| a != action);
                map.insert(val.clone(), *action);
                overrides.insert(*action, val);
            }
        }
        Keymap {
            leader,
            map,
            pending_leader: false,
            overrides,
        }
    }

    fn load_file_overrides() -> HashMap<String, String> {
        let raw = match std::fs::read_to_string(crate::paths::keybinds_path()) {
            Ok(r) => r,
            Err(_) => return HashMap::new(),
        };
        serde_json::from_str::<HashMap<String, String>>(&raw).unwrap_or_default()
    }

    pub fn resolve(&mut self, chord: Chord) -> Resolved {
        if self.pending_leader {
            self.pending_leader = false;
            let label = format!("leader+{}", chord.label());
            if let Some(a) = self.map.get(&label) {
                return Resolved::Action(*a);
            }
            return Resolved::Unbound;
        }
        if chord == self.leader {
            self.pending_leader = true;
            return Resolved::LeaderPending;
        }
        match self.map.get(&chord.label()) {
            Some(a) => Resolved::Action(*a),
            None => Resolved::Unbound,
        }
    }

    pub fn cancel_leader(&mut self) {
        self.pending_leader = false;
    }

    pub fn is_pending_leader(&self) -> bool {
        self.pending_leader
    }

    /// Human-readable list of active shortcuts: (action, description, combos).
    pub fn table(&self) -> Vec<(Action, String, Vec<String>)> {
        let mut out = Vec::new();
        for action in Action::all() {
            let combos: Vec<String> = self
                .map
                .iter()
                .filter(|(_, a)| *a == action)
                .map(|(c, _)| Self::render_combo(c, &self.leader))
                .collect();
            let mut combos = combos;
            combos.sort();
            out.push((*action, action.description().to_string(), combos));
        }
        out
    }

    pub fn render_combo(combo: &str, leader: &Chord) -> String {
        if let Some(rest) = combo.strip_prefix("leader+") {
            format!("{} {rest}", leader.label())
        } else {
            combo.replace("ctrl+", "ctrl+").replace('+', "+")
        }
    }
}
