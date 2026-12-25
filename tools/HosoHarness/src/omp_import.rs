//! Import existing oh-my-pi (`.omp/agent`) and Pi (`~/.pi/agent`) workspaces into HosoHarness.
//!
//! Imports custom providers (`custom-providers.json`, `models.yaml` with keys
//! moved to `auth.json`), MCP servers (`mcp.json`), skills (`managed-skills/`),
//! settings (`config.yml`) and tree-structured sessions (`sessions/**/*.jsonl`).
//! omp and Pi sessions are converted to HosoHarness JSONL: their `toolCall` /
//! `toolResult` messages become `tool_use` / `tool_result` blocks, and entries
//! HosoHarness does not model are skipped while keeping the parent chain intact.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Value, json};

use crate::config::{AuthStore, Settings, ThinkingLevel};
use crate::mcp::{McpFile, McpServerConfig};
use crate::paths;
use crate::session::{Entry, Header, SESSION_VERSION, Session};
use crate::types::{ContentBlock, Message, Role};
use crate::util;

/// Default omp agent directory: `~/.omp/agent`.
pub fn default_source() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".omp").join("agent"))
}

/// Default Pi agent directory: `~/.pi/agent` (omp's predecessor, same session format).
pub fn default_pi_source() -> Option<PathBuf> {
    dirs::home_dir().map(|h| h.join(".pi").join("agent"))
}

#[derive(Debug, Clone)]
pub struct ImportOptions {
    /// Convert and copy sessions under `<source>/sessions`.
    pub sessions: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self { sessions: true }
    }
}

#[derive(Debug, Default)]
pub struct ImportReport {
    pub source: PathBuf,
    pub providers: usize,
    pub auth_keys: usize,
    pub mcp_servers: usize,
    pub skills: usize,
    pub rules_skipped: usize,
    pub sessions: usize,
    pub sessions_skipped: usize,
    pub session_errors: Vec<String>,
    pub settings_updated: Vec<String>,
}

impl ImportReport {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Imported omp agent data from {}\n",
            self.source.display()
        ));
        out.push_str(&format!(
            "  Providers     {} ({} key(s) saved to auth.json)\n",
            self.providers, self.auth_keys
        ));
        out.push_str(&format!("  MCP servers   {}\n", self.mcp_servers));
        out.push_str(&format!("  Skills        {}\n", self.skills));
        out.push_str(&format!(
            "  Sessions      {} ({} skipped)\n",
            self.sessions, self.sessions_skipped
        ));
        if self.rules_skipped > 0 {
            out.push_str(&format!(
                "  Rules         {} not imported (conditional rules are omp-only)\n",
                self.rules_skipped
            ));
        }
        if !self.settings_updated.is_empty() {
            out.push_str(&format!(
                "  Settings      {}\n",
                self.settings_updated.join(", ")
            ));
        }
        for e in self.session_errors.iter().take(5) {
            out.push_str(&format!("  session error: {e}\n"));
        }
        if self.session_errors.len() > 5 {
            out.push_str(&format!(
                "  …and {} more session errors\n",
                self.session_errors.len() - 5
            ));
        }
        out
    }
}

/// Import an omp agent directory using default options.
pub fn import_agent_dir(src: &Path) -> Result<ImportReport> {
    import_agent_dir_with(src, ImportOptions::default())
}

/// Import an omp agent directory into the active HosoHarness home.
pub fn import_agent_dir_with(src: &Path, opts: ImportOptions) -> Result<ImportReport> {
    let src = paths::canonicalize_dir(src);
    if !src.is_dir() {
        bail!("not a directory: {}", src.display());
    }
    paths::ensure_dirs().ok();
    let mut report = ImportReport {
        source: src.clone(),
        ..Default::default()
    };
    import_providers(&src, &mut report)?;
    import_mcp(&src, &mut report)?;
    import_skills(&src, &mut report)?;
    import_settings(&src, &mut report)?;
    count_rules(&src, &mut report);
    if opts.sessions {
        import_sessions(&src, &mut report);
    }
    Ok(report)
}

/// Import a Pi agent directory (`~/.pi/agent`).
pub fn import_pi_agent_dir_with(src: &Path, opts: ImportOptions) -> Result<ImportReport> {
    let src = paths::canonicalize_dir(src);
    if !src.is_dir() {
        bail!("not a directory: {}", src.display());
    }
    paths::ensure_dirs().ok();
    let mut report = ImportReport {
        source: src.clone(),
        ..Default::default()
    };
    import_pi_providers(&src, &mut report)?;
    import_mcp(&src, &mut report)?;
    import_skills(&src, &mut report)?;
    import_pi_settings(&src, &mut report)?;
    import_pi_trust(&src);
    if opts.sessions {
        import_sessions(&src, &mut report);
    }
    Ok(report)
}

fn import_pi_providers(src: &Path, report: &mut ImportReport) -> Result<()> {
    let mut providers: BTreeMap<String, Value> = BTreeMap::new();
    let mut keys: BTreeMap<String, String> = BTreeMap::new();
    if let Ok(raw) = fs::read_to_string(src.join("models.json")) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if let Some(map) = v.get("providers").and_then(|p| p.as_object()) {
                for (id, p) in map {
                    if let Some(key) = p
                        .get("apiKey")
                        .or_else(|| p.get("api_key"))
                        .and_then(|k| k.as_str())
                    {
                        if !key.is_empty() {
                            keys.insert(id.clone(), key.to_string());
                        }
                    }
                    if let Some(norm) = normalize_omp_provider(id, p) {
                        providers.insert(id.clone(), norm);
                    }
                }
            }
        }
    }
    if let Ok(raw) = fs::read_to_string(src.join("auth.json")) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if let Some(map) = v.as_object() {
                for (id, entry) in map {
                    let key = entry
                        .get("apiKey")
                        .or_else(|| entry.get("access"))
                        .or_else(|| entry.get("key"))
                        .and_then(|k| k.as_str())
                        .unwrap_or("");
                    if !key.is_empty() && key != "dummy" {
                        keys.insert(id.clone(), key.to_string());
                    }
                }
            }
        }
    }
    save_providers(providers, report)?;
    save_keys(keys, report)?;
    Ok(())
}

fn import_pi_settings(src: &Path, report: &mut ImportReport) -> Result<()> {
    let Ok(raw) = fs::read_to_string(src.join("settings.json")) else {
        return Ok(());
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return Ok(());
    };
    let mut settings = Settings::load();
    let mut changed = false;
    let provider = v
        .get("defaultProvider")
        .and_then(|p| p.as_str())
        .unwrap_or("");
    let model = v.get("defaultModel").and_then(|m| m.as_str()).unwrap_or("");
    if !provider.is_empty() && !model.is_empty() && settings.model.is_none() {
        let spec = format!("{provider}/{model}");
        if known_provider(&spec) {
            settings.model = Some(spec.clone());
            report.settings_updated.push(format!("model={spec}"));
            changed = true;
        }
    }
    if let Some(level) = v.get("defaultThinkingLevel").and_then(|l| l.as_str()) {
        if level != "auto" {
            if let Some(t) = ThinkingLevel::parse(level) {
                if settings.thinking != t {
                    settings.thinking = t;
                    report
                        .settings_updated
                        .push(format!("thinking={}", t.as_str()));
                    changed = true;
                }
            }
        }
    }
    if changed {
        settings.save()?;
    }
    Ok(())
}

fn import_pi_trust(src: &Path) {
    let Ok(raw) = fs::read_to_string(src.join("trust.json")) else {
        return;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    let Some(map) = v.as_object() else { return };
    let mut store = crate::config::TrustStore::load();
    let mut changed = false;
    for (path, ok) in map {
        if ok.as_bool() == Some(true) && !store.is_trusted(Path::new(path)) {
            store.trust(Path::new(path));
            changed = true;
        }
    }
    if changed {
        let _ = store.save();
    }
}

fn save_providers(providers: BTreeMap<String, Value>, report: &mut ImportReport) -> Result<()> {
    if providers.is_empty() {
        return Ok(());
    }
    let path = paths::models_path();
    let mut root: Value = fs::read_to_string(&path)
        .ok()
        .and_then(|r| serde_json::from_str(&r).ok())
        .unwrap_or_else(|| json!({ "providers": {} }));
    if !root.is_object() {
        root = json!({ "providers": {} });
    }
    let obj = root.as_object_mut().unwrap();
    let dest = obj
        .entry("providers")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if !dest.is_object() {
        *dest = Value::Object(serde_json::Map::new());
    }
    let dest = dest.as_object_mut().unwrap();
    for (id, p) in providers {
        dest.insert(id, p);
        report.providers += 1;
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, serde_json::to_string_pretty(&root)?)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn save_keys(keys: BTreeMap<String, String>, report: &mut ImportReport) -> Result<()> {
    if keys.is_empty() {
        return Ok(());
    }
    let mut auth = AuthStore::load();
    for (id, key) in keys {
        auth.set(&id, &key);
        report.auth_keys += 1;
    }
    auth.save()?;
    Ok(())
}

fn import_providers(src: &Path, report: &mut ImportReport) -> Result<()> {
    let mut providers: BTreeMap<String, Value> = BTreeMap::new();
    let mut keys: BTreeMap<String, String> = BTreeMap::new();

    // omp writes provider definitions to custom-providers.json...
    let custom_path = src.join("custom-providers.json");
    if let Ok(raw) = fs::read_to_string(&custom_path) {
        match serde_json::from_str::<Value>(&raw) {
            Ok(v) => {
                if let Some(map) = v.get("providers").and_then(|p| p.as_object()) {
                    for (id, p) in map {
                        if let Some(norm) = normalize_omp_provider(id, p) {
                            providers.insert(id.clone(), norm);
                        }
                    }
                }
            }
            Err(e) => report
                .session_errors
                .push(format!("custom-providers.json: {e}")),
        }
    }

    // ...and/or models.yaml (plain YAML with a `providers:` map).
    let yaml_path = src.join("models.yaml");
    if let Ok(raw) = fs::read_to_string(&yaml_path) {
        for (id, p) in parse_models_yaml(&raw) {
            if let Some(range) = p.get("apiKey").and_then(|k| k.as_str()) {
                if !range.is_empty() {
                    keys.insert(id.clone(), range.to_string());
                }
            }
            let norm = normalize_omp_provider(&id, &p).or_else(|| {
                let mut o = serde_json::Map::new();
                if let Some(b) = p.get("baseUrl").and_then(|b| b.as_str()) {
                    o.insert("baseUrl".into(), json!(b));
                }
                if let Some(api) = p.get("api").and_then(|a| a.as_str()) {
                    o.insert("api".into(), json!(api));
                }
                if p.get("auth").and_then(|a| a.as_str()) == Some("none") {
                    o.insert("local".into(), json!(true));
                }
                if o.is_empty() {
                    None
                } else {
                    Some(Value::Object(o))
                }
            });
            if let Some(norm) = norm {
                providers.entry(id).or_insert(norm);
            }
        }
    }

    // omp keeps API keys separately in custom-providers-auth.json.
    let auth_src = src.join("custom-providers-auth.json");
    if let Ok(raw) = fs::read_to_string(&auth_src) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            if let Some(map) = v.as_object() {
                for (id, entry) in map {
                    let key = entry
                        .get("key")
                        .and_then(|k| k.as_str())
                        .or_else(|| entry.as_str())
                        .unwrap_or("");
                    if !key.is_empty() {
                        keys.insert(id.clone(), key.to_string());
                    }
                }
            }
        }
    }

    save_providers(providers, report)?;
    save_keys(keys, report)?;
    Ok(())
}

/// Normalize one omp provider entry to HosoHarness `models.json` shape.
fn normalize_omp_provider(id: &str, p: &Value) -> Option<Value> {
    let obj = p.as_object()?;
    let base = obj
        .get("baseUrl")
        .or_else(|| obj.get("base_url"))
        .and_then(|v| v.as_str())?;
    if base.trim().is_empty() {
        return None;
    }
    let mut out = serde_json::Map::new();
    out.insert("baseUrl".into(), json!(base));
    let api = obj
        .get("api")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "openai-completions".into());
    out.insert("api".into(), json!(api));
    let auth_none = obj.get("auth").and_then(|a| a.as_str()) == Some("none");
    if auth_none || obj.get("local").and_then(|l| l.as_bool()).unwrap_or(false) {
        out.insert("local".into(), json!(true));
    }
    if let Some(env) = obj
        .get("apiKeyEnv")
        .or_else(|| obj.get("apiKeyEnvVar"))
        .or_else(|| obj.get("api_key_env"))
        .and_then(|v| v.as_str())
    {
        out.insert("apiKeyEnv".into(), json!(env));
    }
    if let Some(headers) = obj.get("headers").and_then(|h| h.as_object()) {
        out.insert("headers".into(), Value::Object(headers.clone()));
    }
    if let Some(models) = obj.get("models").and_then(|m| m.as_array()) {
        let norm: Vec<Value> = models
            .iter()
            .filter_map(|m| normalize_omp_model(id, m))
            .collect();
        out.insert("models".into(), Value::Array(norm));
    }
    Some(Value::Object(out))
}

fn normalize_omp_model(_provider: &str, m: &Value) -> Option<Value> {
    let mut out = serde_json::Map::new();
    match m {
        Value::String(s) => {
            out.insert("id".into(), json!(s));
        }
        Value::Object(o) => {
            let id = o.get("id")?.as_str()?;
            out.insert("id".into(), json!(id));
            if let Some(name) = o.get("name").and_then(|v| v.as_str()) {
                out.insert("name".into(), json!(name));
            }
            if let Some(cw) = o.get("contextWindow").or_else(|| o.get("context_window")) {
                out.insert("contextWindow".into(), cw.clone());
            }
            if let Some(mt) = o.get("maxTokens").or_else(|| o.get("max_output")) {
                out.insert("maxTokens".into(), mt.clone());
            }
            let vision = o
                .get("vision")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| {
                    o.get("input")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().any(|x| x.as_str() == Some("image")))
                        .unwrap_or(false)
                });
            if vision {
                out.insert("vision".into(), json!(true));
            }
            if o.get("reasoning")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                out.insert("reasoning".into(), json!(true));
            }
        }
        _ => return None,
    }
    Some(Value::Object(out))
}

/// Minimal parser for omp's `models.yaml` provider map (no YAML crate needed).
fn parse_models_yaml(raw: &str) -> Vec<(String, Value)> {
    let mut out: Vec<(String, Value)> = Vec::new();
    let mut in_providers = false;
    let mut current: Option<(String, serde_json::Map<String, Value>)> = None;
    for line in raw.lines() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim();
        if indent == 0 {
            if let Some((id, map)) = current.take() {
                out.push((id, Value::Object(map)));
            }
            in_providers = trimmed == "providers:";
            continue;
        }
        if !in_providers {
            continue;
        }
        if indent <= 2 && trimmed.ends_with(':') {
            if let Some((id, map)) = current.take() {
                out.push((id, Value::Object(map)));
            }
            current = Some((
                trimmed.trim_end_matches(':').trim().to_string(),
                serde_json::Map::new(),
            ));
            continue;
        }
        if indent > 2 {
            if let Some((_, map)) = current.as_mut() {
                if let Some((k, v)) = trimmed.split_once(':') {
                    let k = k.trim();
                    let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
                    if !v.is_empty() && !k.is_empty() {
                        map.insert(k.to_string(), json!(v));
                    }
                }
            }
        }
    }
    if let Some((id, map)) = current.take() {
        out.push((id, Value::Object(map)));
    }
    out
}

fn import_mcp(src: &Path, report: &mut ImportReport) -> Result<()> {
    let path = src.join("mcp.json");
    let Ok(raw) = fs::read_to_string(&path) else {
        return Ok(());
    };
    let parsed: McpFile = match serde_json::from_str(&raw) {
        Ok(f) => f,
        Err(e) => {
            report.session_errors.push(format!("mcp.json: {e}"));
            return Ok(());
        }
    };
    if parsed.servers.is_empty() {
        return Ok(());
    }
    let dest_path = paths::mcp_path();
    let mut dest = McpFile::load(&dest_path).unwrap_or_default();
    for (name, cfg) in parsed.servers {
        let cfg: McpServerConfig = cfg;
        dest.servers.insert(name, cfg);
        report.mcp_servers += 1;
    }
    dest.save(&dest_path)?;
    Ok(())
}

/// Copy skill directories containing `SKILL.md` from `root` into the HosoHarness skills dir.
pub(crate) fn copy_skills_from(root: &Path) -> Result<usize> {
    let dest_root = paths::skills_dir();
    let mut count = 0;
    let rd = fs::read_dir(root)?;
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name();
        let dest = dest_root.join(&name);
        if p.is_dir() {
            if p.join("SKILL.md").is_file() {
                copy_dir_all(&p, &dest)?;
                count += 1;
            } else {
                for inner in fs::read_dir(&p).into_iter().flatten().flatten() {
                    let ip = inner.path();
                    if ip.join("SKILL.md").is_file() {
                        copy_dir_all(&ip, &dest.join(inner.file_name()))?;
                        count += 1;
                    }
                }
            }
        } else if p.extension().and_then(|s| s.to_str()) == Some("md") {
            fs::create_dir_all(&dest_root)?;
            if fs::copy(&p, dest_root.join(&name)).is_ok() {
                count += 1;
            }
        }
    }
    Ok(count)
}

fn import_skills(src: &Path, report: &mut ImportReport) -> Result<()> {
    let dest_root = paths::skills_dir();
    for sub in ["managed-skills", "skills"] {
        let root = src.join(sub);
        if !root.is_dir() {
            continue;
        }
        let rd = match fs::read_dir(&root) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name();
            let dest = dest_root.join(&name);
            if p.is_dir() {
                if !p.join("SKILL.md").is_file() {
                    // Nested skill dirs (e.g. category/skill)
                    for inner in fs::read_dir(&p).into_iter().flatten().flatten() {
                        let ip = inner.path();
                        if ip.join("SKILL.md").is_file() {
                            let idest = dest.join(inner.file_name());
                            copy_dir_all(&ip, &idest)?;
                            report.skills += 1;
                        }
                    }
                    continue;
                }
                copy_dir_all(&p, &dest)?;
                report.skills += 1;
            } else if p.extension().and_then(|s| s.to_str()) == Some("md") {
                fs::create_dir_all(&dest_root)?;
                if fs::copy(&p, dest_root.join(&name)).is_ok() {
                    report.skills += 1;
                }
            }
        }
    }
    Ok(())
}

fn count_rules(src: &Path, report: &mut ImportReport) {
    let rules = src.join("rules");
    if !rules.is_dir() {
        return;
    }
    let mut count = 0usize;
    for sub in [src.join("rules"), src.join("managed-rules")] {
        if let Ok(rd) = fs::read_dir(&sub) {
            count += rd.flatten().filter(|e| e.path().is_file()).count();
        }
    }
    if rules.is_dir() {
        report.rules_skipped = count;
    }
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for e in fs::read_dir(src)? {
        let e = e?;
        let p = e.path();
        let target = dst.join(e.file_name());
        if p.is_dir() {
            copy_dir_all(&p, &target)?;
        } else if p.is_file() {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

fn import_settings(src: &Path, report: &mut ImportReport) -> Result<()> {
    let raw = match fs::read_to_string(src.join("config.yml")) {
        Ok(r) => r,
        Err(_) => return Ok(()),
    };
    let mut settings = Settings::load();
    let mut changed = false;
    let mut section = String::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let (k, v) = match trimmed.split_once(':') {
            Some((k, v)) => (k.trim(), v.trim().trim_matches('"').trim_matches('\'')),
            None => continue,
        };
        if indent == 0 {
            section = k.to_string();
            match (k, v) {
                ("temperature", _) | ("topP", _) | ("topK", _) | ("minP", _) => {}
                ("defaultThinkingLevel", val) if !val.is_empty() && val != "auto" => {
                    if let Some(level) = ThinkingLevel::parse(val) {
                        if settings.thinking != level {
                            settings.thinking = level;
                            report
                                .settings_updated
                                .push(format!("thinking={}", level.as_str()));
                            changed = true;
                        }
                    }
                }
                ("theme", val) if !val.is_empty() && settings.theme == "hoso" => {
                    settings.theme = val.to_string();
                    report.settings_updated.push(format!("theme={val}"));
                    changed = true;
                }
                ("snapcompact", _) => {}
                _ => {}
            }
            continue;
        }
        if indent == 2 {
            if section == "modelRoles"
                && k == "default"
                && !v.is_empty()
                && settings.model.is_none()
            {
                if known_provider(v) {
                    settings.model = Some(v.to_string());
                    report.settings_updated.push(format!("model={v}"));
                    changed = true;
                } else {
                    report
                        .settings_updated
                        .push(format!("model={v} skipped (provider not imported)"));
                }
            }
            if section == "compaction" && k == "thresholdPercent" {
                if let Ok(pct) = v.parse::<u8>() {
                    let pct = pct.clamp(10, 95);
                    if settings.compact_threshold_percent != pct {
                        settings.compact_threshold_percent = pct;
                        report
                            .settings_updated
                            .push(format!("compact_threshold_percent={pct}"));
                        changed = true;
                    }
                }
            }
        }
    }
    if changed {
        settings.save()?;
    }
    Ok(())
}

/// True when a `provider/model` spec refers to an imported or built-in provider.
fn known_provider(spec: &str) -> bool {
    let Some((prov, _)) = spec.split_once('/') else {
        return false;
    };
    if crate::provider::BUILTINS.iter().any(|b| b.id == prov) {
        return true;
    }
    fs::read_to_string(paths::models_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| {
            v.get("providers")
                .and_then(|p| p.as_object())
                .map(|o| o.contains_key(prov))
        })
        .unwrap_or(false)
}

fn import_sessions(src: &Path, report: &mut ImportReport) {
    let root = src.join("sessions");
    if !root.is_dir() {
        return;
    }
    let mut files = Vec::new();
    collect_jsonl(&root, &mut files, 0);
    files.sort();
    let blob_root = if src.join("blobs").is_dir() {
        Some(src)
    } else {
        None
    };
    for f in files {
        if f.file_name().and_then(|s| s.to_str()) == Some("changes.jsonl") {
            continue;
        }
        if !looks_like_omp_session(&f) {
            continue;
        }
        match convert_and_write(&f, blob_root) {
            Ok(_) => report.sessions += 1,
            Err(e) => {
                report.sessions_skipped += 1;
                report
                    .session_errors
                    .push(format!("{}: {e:#}", f.display()));
            }
        }
    }
}

fn collect_jsonl(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 6 {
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

/// True when the file has an omp-style `{"type":"session", "id": ...}` header
/// anywhere in its leading lines (omp writes a `title` line before it).
pub fn looks_like_omp_session(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    for (i, line) in raw.lines().enumerate() {
        if i > 6 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if v.get("type").and_then(|t| t.as_str()) == Some("session")
                && v.get("id").and_then(|s| s.as_str()).is_some()
            {
                return true;
            }
        }
    }
    false
}

fn find_omp_root(path: &Path) -> Option<PathBuf> {
    let mut cur = path.parent();
    while let Some(dir) = cur {
        if dir.join("sessions").is_dir() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    default_source().filter(|p| p.is_dir())
}

/// Import one omp/Pi session file into the HosoHarness session store.
pub fn import_omp_session(src: &Path) -> Result<Session> {
    let root = find_omp_root(src);
    let blob_root = root.as_deref().filter(|r| r.join("blobs").is_dir());
    convert_and_write(src, blob_root)
}

fn convert_and_write(src: &Path, blob_root: Option<&Path>) -> Result<Session> {
    let session = convert_omp_session(src, blob_root)?;
    write_converted_session(session)
}

/// Persist an in-memory converted session into the store for its cwd.
pub(crate) fn write_converted_session(session: Session) -> Result<Session> {
    let dest_dir = paths::session_dir_for(Path::new(&session.header.cwd));
    fs::create_dir_all(&dest_dir)?;
    let stamp = session
        .header
        .timestamp
        .replace([':', '.', 'T', 'Z'], "-")
        .trim_matches('-')
        .to_string();
    let stamp = if stamp.is_empty() {
        util::now_iso().replace([':', '.'], "-")
    } else {
        stamp
    };
    let base = format!("{stamp}_{}", session.header.id);
    let mut dest = dest_dir.join(format!("{base}.jsonl"));
    let mut n = 1;
    while dest.exists() {
        dest = dest_dir.join(format!("{base}-{n}.jsonl"));
        n += 1;
    }
    let mut out = String::new();
    out.push_str(&serde_json::to_string(&session.header)?);
    out.push('\n');
    for e in &session.entries {
        out.push_str(&serde_json::to_string(e)?);
        out.push('\n');
    }
    fs::write(&dest, out).with_context(|| format!("writing {}", dest.display()))?;
    Session::load(&dest).with_context(|| format!("reloading {}", dest.display()))
}

/// Convert an omp session file into an in-memory HosoHarness [`Session`].
pub fn convert_omp_session(src: &Path, blob_root: Option<&Path>) -> Result<Session> {
    let raw = fs::read_to_string(src).with_context(|| format!("reading {}", src.display()))?;
    let values: Vec<Value> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect();
    if values.is_empty() {
        bail!("empty session file");
    }
    let header_v = values
        .iter()
        .find(|v| v.get("type").and_then(|t| t.as_str()) == Some("session"))
        .ok_or_else(|| anyhow!("no omp session header"))?;
    let id = header_v
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    if id.is_empty() {
        bail!("omp session header has no id");
    }
    let cwd = header_v
        .get("cwd")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(".")
        .to_string();
    let timestamp = header_v
        .get("timestamp")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(util::now_iso);

    // Title prelude / title_change entries give the session display name.
    let mut title: Option<String> = values
        .iter()
        .find(|v| v.get("type").and_then(|t| t.as_str()) == Some("title"))
        .and_then(|v| v.get("title").and_then(|t| t.as_str()))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    for v in &values {
        if v.get("type").and_then(|t| t.as_str()) == Some("title_change") {
            if let Some(t) = v
                .get("title")
                .and_then(|t| t.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                title = Some(t.to_string());
            }
        }
    }

    let mut entries: Vec<Entry> = Vec::new();
    // old entry id -> nearest kept HosoHarness entry id (None when skipped at root)
    let mut id_map: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut header_model: Option<String> = None;
    let mut header_thinking: Option<String> = None;

    for v in &values {
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if kind == "session" || kind == "title" {
            continue;
        }
        let old_id = v
            .get("id")
            .and_then(|i| i.as_str())
            .unwrap_or("")
            .to_string();
        let raw_parent = v
            .get("parentId")
            .and_then(|p| p.as_str())
            .map(|s| s.to_string());
        let parent: Option<String> = match &raw_parent {
            None => None,
            Some(pid) => match id_map.get(pid) {
                Some(new_id) => new_id.clone(),
                // Unknown parent: attach to the current tail so the branch stays reachable.
                None => entries.last().map(|e| e.id.clone()),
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
                    .unwrap_or_else(util::now_iso)
            });

        let mut entry: Option<Entry> = None;
        match kind {
            "message" => {
                if let Some(m) = v
                    .get("message")
                    .and_then(|m| omp_message_to_hoso(m, blob_root))
                {
                    entry = Some(Entry {
                        kind: "message".into(),
                        message: Some(m),
                        ..Default::default()
                    });
                }
            }
            "model_change" => {
                let model = v
                    .get("model")
                    .and_then(|m| m.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .or_else(|| {
                        let provider = v.get("provider").and_then(|p| p.as_str())?;
                        let id = v
                            .get("modelId")
                            .or_else(|| v.get("model_id"))
                            .and_then(|m| m.as_str())?;
                        if id.is_empty() {
                            None
                        } else {
                            Some(format!("{provider}/{id}"))
                        }
                    });
                if let Some(model) = model {
                    header_model = Some(model.clone());
                    entry = Some(Entry {
                        kind: "model_change".into(),
                        model: Some(model),
                        ..Default::default()
                    });
                }
            }
            "thinking_level_change" => {
                if let Some(level) = v
                    .get("thinkingLevel")
                    .or_else(|| v.get("thinking_level"))
                    .and_then(|m| m.as_str())
                    .filter(|s| !s.is_empty())
                {
                    let mapped = normalize_thinking(level);
                    header_thinking = Some(mapped.clone());
                    entry = Some(Entry {
                        kind: "thinking_change".into(),
                        thinking: Some(mapped),
                        ..Default::default()
                    });
                }
            }
            "title_change" => {
                if let Some(t) = v
                    .get("title")
                    .and_then(|t| t.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    entry = Some(Entry {
                        kind: "session_name".into(),
                        name: Some(t.trim().to_string()),
                        ..Default::default()
                    });
                }
            }
            "compaction" => {
                if let Some(summary) = v.get("summary").and_then(|s| s.as_str()) {
                    let tokens_before = v
                        .get("tokensBefore")
                        .or_else(|| v.get("tokens_before"))
                        .and_then(|t| t.as_u64());
                    entry = Some(Entry {
                        kind: "compaction".into(),
                        summary: Some(summary.to_string()),
                        tokens_before,
                        first_kept_entry_id: v
                            .get("firstKeptEntryId")
                            .or_else(|| v.get("first_kept_entry_id"))
                            .and_then(|f| f.as_str())
                            .map(|s| s.to_string()),
                        ..Default::default()
                    });
                }
            }
            "branch_summary" => {
                if let Some(summary) = v.get("summary").and_then(|s| s.as_str()) {
                    if !summary.trim().is_empty() {
                        entry = Some(Entry {
                            kind: "branch_summary".into(),
                            summary: Some(summary.to_string()),
                            ..Default::default()
                        });
                    }
                }
            }
            _ => {}
        }

        if let Some(mut e) = entry {
            e.parent_id = parent;
            e.timestamp = ts;
            // Preserve the omp entry id when unique (keeps trees traceable).
            let mut new_id = if old_id.is_empty() {
                gen_id()
            } else {
                old_id.clone()
            };
            while used_ids.contains(&new_id) {
                new_id = gen_id();
            }
            used_ids.insert(new_id.clone());
            e.id = new_id.clone();
            if !old_id.is_empty() {
                id_map.insert(old_id.clone(), Some(new_id.clone()));
            }
            entries.push(e);
        } else if !old_id.is_empty() {
            id_map.insert(old_id, parent);
        }
    }

    // Skipped parents were already remapped above.
    let leaf = entries.last().map(|e| e.id.clone());
    let header = Header {
        kind: "session".into(),
        id,
        version: SESSION_VERSION,
        cwd,
        timestamp,
        name: title,
        model: header_model,
        thinking: header_thinking,
        parent_session: None,
    };
    Ok(Session {
        header,
        entries,
        leaf,
        path: PathBuf::new(),
        leaf_persisted: true,
    })
}

pub(crate) fn gen_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..8].to_string()
}

fn normalize_thinking(level: &str) -> String {
    match level.trim().to_ascii_lowercase().as_str() {
        "none" | "0" => "off".into(),
        "min" | "minimal" => "minimal".into(),
        "med" | "medium" => "medium".into(),
        "max" | "xhigh" => "high".into(),
        other => other.to_string(),
    }
}

fn omp_message_to_hoso(m: &Value, blob_root: Option<&Path>) -> Option<Message> {
    let role = m.get("role").and_then(|r| r.as_str())?;
    match role {
        "user" => Some(Message {
            role: Role::User,
            content: convert_blocks(m.get("content"), blob_root),
        }),
        "assistant" => {
            let mut content = convert_blocks(m.get("content"), blob_root);
            if content.is_empty() {
                if let Some(err) = m
                    .get("errorMessage")
                    .or_else(|| m.get("error_message"))
                    .and_then(|e| e.as_str())
                {
                    content.push(ContentBlock::Text {
                        text: format!("[error] {err}"),
                    });
                }
            }
            Some(Message {
                role: Role::Assistant,
                content,
            })
        }
        "developer" | "system" => {
            let content = convert_blocks(m.get("content"), blob_root);
            if content.is_empty() {
                None
            } else {
                Some(Message {
                    role: Role::System,
                    content,
                })
            }
        }
        "toolResult" => {
            let tool_use_id = m
                .get("toolCallId")
                .or_else(|| m.get("tool_call_id"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let content = convert_blocks(m.get("content"), blob_root);
            let text = blocks_to_text(&content);
            let is_error = m.get("isError").and_then(|e| e.as_bool()).unwrap_or(false)
                || m.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false);
            Some(Message {
                role: Role::Tool,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id,
                    content: text,
                    is_error,
                }],
            })
        }
        "fileMention" => {
            let mut text = String::new();
            if let Some(files) = m.get("files").and_then(|f| f.as_array()) {
                for f in files {
                    let path = f.get("path").and_then(|p| p.as_str()).unwrap_or("file");
                    let content = f
                        .get("content")
                        .and_then(|c| c.as_str())
                        .unwrap_or("")
                        .to_string();
                    let content = if content.chars().count() > 60_000 {
                        content.chars().take(60_000).collect::<String>() + "\n…"
                    } else {
                        content
                    };
                    text.push_str(&format!(
                        "\n<attached-file path=\"{path}\">\n{content}\n</attached-file>\n"
                    ));
                }
            }
            if text.trim().is_empty() {
                return None;
            }
            Some(Message {
                role: Role::User,
                content: vec![ContentBlock::Text { text }],
            })
        }
        "custom" => {
            let content = match m.get("content") {
                Some(Value::String(s)) => vec![ContentBlock::Text { text: s.clone() }],
                Some(v) => convert_blocks(Some(v), blob_root),
                None => Vec::new(),
            };
            if content.is_empty() {
                None
            } else {
                Some(Message {
                    role: Role::System,
                    content,
                })
            }
        }
        _ => None,
    }
}

fn convert_blocks(content: Option<&Value>, blob_root: Option<&Path>) -> Vec<ContentBlock> {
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
                    "text" => {
                        if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                            if !t.is_empty() {
                                out.push(ContentBlock::Text {
                                    text: t.to_string(),
                                });
                            }
                        }
                    }
                    "thinking" => {
                        if let Some(t) = b
                            .get("thinking")
                            .or_else(|| b.get("text"))
                            .and_then(|t| t.as_str())
                        {
                            if !t.is_empty() {
                                out.push(ContentBlock::Thinking {
                                    thinking: t.to_string(),
                                });
                            }
                        }
                    }
                    "toolCall" | "tool_use" => {
                        let id = b
                            .get("id")
                            .and_then(|i| i.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(gen_id);
                        let name = b
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let input = b
                            .get("arguments")
                            .or_else(|| b.get("input"))
                            .cloned()
                            .map(|v| match v {
                                Value::String(s) => serde_json::from_str::<Value>(&s)
                                    .unwrap_or(json!({ "input": s })),
                                other => other,
                            })
                            .unwrap_or_else(|| json!({}));
                        out.push(ContentBlock::ToolUse { id, name, input });
                    }
                    "toolResult" | "tool_result" => {
                        let id = b
                            .get("tool_use_id")
                            .or_else(|| b.get("toolCallId"))
                            .or_else(|| b.get("id"))
                            .and_then(|i| i.as_str())
                            .unwrap_or("")
                            .to_string();
                        let text = b
                            .get("content")
                            .and_then(|c| c.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                blocks_to_text(&convert_blocks(b.get("content"), blob_root))
                            });
                        out.push(ContentBlock::ToolResult {
                            tool_use_id: id,
                            content: text,
                            is_error: false,
                        });
                    }
                    "image" => {
                        let Some(data) = b.get("data").and_then(|d| d.as_str()) else {
                            continue;
                        };
                        let media = b
                            .get("mimeType")
                            .or_else(|| b.get("media_type"))
                            .and_then(|m| m.as_str())
                            .unwrap_or("image/png")
                            .to_string();
                        if data.starts_with("blob:") {
                            if let Some(bytes) = resolve_blob(data, blob_root) {
                                if bytes.len() <= 8 * 1024 * 1024 {
                                    out.push(ContentBlock::Image {
                                        media_type: media,
                                        data: crate::attachments::base64(&bytes),
                                    });
                                }
                            }
                        } else if !data.is_empty() && data.len() <= 12_000_000 {
                            // Pi stores image blocks as raw base64.
                            out.push(ContentBlock::Image {
                                media_type: media,
                                data: data.to_string(),
                            });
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

fn blocks_to_text(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text } => Some(text.as_str()),
            ContentBlock::Thinking { thinking } => Some(thinking.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn resolve_blob(data: &str, blob_root: Option<&Path>) -> Option<Vec<u8>> {
    let root = blob_root?;
    let hash = data.strip_prefix("blob:sha256:").unwrap_or(data);
    // Guard against path traversal in malformed references.
    if hash.is_empty() || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let dir = root.join("blobs");
    for suffix in ["", ".png", ".webp", ".jpg", ".jpeg", ".gif", ".bin"] {
        let p = dir.join(format!("{hash}{suffix}"));
        if p.is_file() {
            return fs::read(p).ok();
        }
    }
    None
}
