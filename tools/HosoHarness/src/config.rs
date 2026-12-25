//! Persistent user settings (`~/.hosoharness/settings.json`).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::paths;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Off,
    Minimal,
    Low,
    Medium,
    High,
}

impl ThinkingLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            ThinkingLevel::Off => "off",
            ThinkingLevel::Minimal => "minimal",
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => ThinkingLevel::Off,
            "minimal" | "min" => ThinkingLevel::Minimal,
            "low" => ThinkingLevel::Low,
            "medium" | "med" => ThinkingLevel::Medium,
            "high" | "max" => ThinkingLevel::High,
            _ => return None,
        })
    }
    pub fn cycle(&self) -> Self {
        match self {
            ThinkingLevel::Off => ThinkingLevel::Low,
            ThinkingLevel::Minimal => ThinkingLevel::Low,
            ThinkingLevel::Low => ThinkingLevel::Medium,
            ThinkingLevel::Medium => ThinkingLevel::High,
            ThinkingLevel::High => ThinkingLevel::Off,
        }
    }
    pub fn budget_tokens(&self) -> u64 {
        match self {
            ThinkingLevel::Off => 0,
            ThinkingLevel::Minimal => 512,
            ThinkingLevel::Low => 2048,
            ThinkingLevel::Medium => 8192,
            ThinkingLevel::High => 24576,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WebSearchSettings {
    /// Provider order, tried left to right when a key is available.
    pub providers: Vec<String>,
    pub tinyfish_key_env: String,
    pub parallel_key_env: String,
    pub max_results: u32,
}

impl Default for WebSearchSettings {
    fn default() -> Self {
        Self {
            providers: vec!["tinyfish".into(), "parallel".into()],
            tinyfish_key_env: "TINYFISH_API_KEY".into(),
            parallel_key_env: "PARALLEL_API_KEY".into(),
            max_results: 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Selected model as `provider/model`.
    pub model: Option<String>,
    pub thinking: ThinkingLevel,
    /// Built-in or custom theme name; `light/dark` for automatic pairs.
    pub theme: String,
    /// Character (or multi-char token) that introduces a slash command.
    pub slash_prefix: String,
    /// Leader key used by `<leader>u` / `<leader>r` style shortcuts.
    pub leader_key: String,
    /// Conversation + filesystem snapshots (`/undo`, `/redo`).
    pub snapshots: bool,
    /// Allow bitmap-frame compaction through `oxi-snapcompact` for vision models.
    pub snapcompact: bool,
    /// Discover providers/models from environment variables and `/v1/models`.
    pub auto_discovery: bool,
    /// Models available to interactive cycling (`/scoped-models`).
    pub scoped_models: Vec<String>,
    /// Canonical paths of projects the user granted trust to.
    pub trusted_projects: Vec<String>,
    pub web_search: WebSearchSettings,
    /// Trigger auto-compaction when the context estimate exceeds this percentage.
    pub compact_threshold_percent: u8,
    /// Maximum model <-> tool round trips per user prompt.
    pub max_steps: u32,
    /// Shortcut overrides appended to the built-in keymap (action -> combo).
    pub keybinds: BTreeMap<String, String>,
    /// Extension enable/disable state by extension name.
    pub extensions_enabled: BTreeMap<String, bool>,
    /// MCP server enable/disable state by server name (user-level default).
    pub mcp_enabled: BTreeMap<String, bool>,
    /// Endpoint used by `/share`; a self-hostable paste service.
    pub share_url: Option<String>,
    /// Show the startup banner.
    pub show_banner: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: None,
            thinking: ThinkingLevel::Off,
            theme: "hoso".into(),
            slash_prefix: "/".into(),
            leader_key: "ctrl+x".into(),
            snapshots: true,
            snapcompact: true,
            auto_discovery: true,
            scoped_models: Vec::new(),
            trusted_projects: Vec::new(),
            web_search: WebSearchSettings::default(),
            compact_threshold_percent: 80,
            max_steps: 24,
            keybinds: BTreeMap::new(),
            extensions_enabled: BTreeMap::new(),
            mcp_enabled: BTreeMap::new(),
            share_url: None,
            show_banner: true,
        }
    }
}

impl Settings {
    pub fn load() -> Self {
        Self::load_from(&paths::settings_path()).unwrap_or_default()
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let s: Settings = serde_json::from_str(&raw)
            .with_context(|| format!("invalid settings file {}", path.display()))?;
        Ok(s)
    }

    pub fn save(&self) -> Result<()> {
        paths::ensure_dirs().ok();
        let p = paths::settings_path();
        std::fs::write(&p, serde_json::to_string_pretty(self)?)
            .with_context(|| format!("writing {}", p.display()))
    }

    /// Prefix used for slash commands (defaults to `/` when blank).
    pub fn prefix(&self) -> String {
        if self.slash_prefix.trim().is_empty() {
            "/".into()
        } else {
            self.slash_prefix.clone()
        }
    }

    pub fn is_trusted(&self, cwd: &Path) -> bool {
        let canon = canonical_string(cwd);
        self.trusted_projects.iter().any(|p| p == &canon)
    }

    pub fn trust(&mut self, cwd: &Path) {
        let canon = canonical_string(cwd);
        if !self.trusted_projects.iter().any(|p| p == &canon) {
            self.trusted_projects.push(canon);
        }
    }
}

pub fn canonical_string(p: &Path) -> String {
    crate::paths::canonicalize_dir(p)
        .to_string_lossy()
        .to_string()
}

/// Project trust decisions live in `trust.json`, mirroring Pi's separation.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrustStore {
    #[serde(default)]
    pub trusted: Vec<String>,
}

impl TrustStore {
    pub fn load() -> Self {
        std::fs::read_to_string(paths::trust_path())
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }
    pub fn save(&self) -> Result<()> {
        paths::ensure_dirs().ok();
        std::fs::write(paths::trust_path(), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
    pub fn is_trusted(&self, cwd: &Path) -> bool {
        let c = canonical_string(cwd);
        self.trusted.contains(&c)
    }
    pub fn trust(&mut self, cwd: &Path) {
        let c = canonical_string(cwd);
        if !self.trusted.contains(&c) {
            self.trusted.push(c);
        }
    }
    pub fn untrust(&mut self, cwd: &Path) {
        let c = canonical_string(cwd);
        self.trusted.retain(|p| p != &c);
    }
}

/// Provider credentials saved by `/login` (`auth.json`).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AuthStore {
    /// provider id -> api key
    #[serde(default)]
    pub keys: BTreeMap<String, String>,
}

impl AuthStore {
    pub fn load() -> Self {
        std::fs::read_to_string(paths::auth_path())
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }
    pub fn save(&self) -> Result<()> {
        paths::ensure_dirs().ok();
        std::fs::write(paths::auth_path(), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
    pub fn get(&self, provider: &str) -> Option<&String> {
        self.keys.get(provider)
    }
    pub fn set(&mut self, provider: &str, key: &str) {
        self.keys.insert(provider.to_string(), key.to_string());
    }
    pub fn remove(&mut self, provider: &str) -> bool {
        self.keys.remove(provider).is_some()
    }
}
