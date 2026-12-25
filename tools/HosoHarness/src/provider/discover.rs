//! Model auto-discovery: query each configured provider's model-list endpoint.
//!
//! Results are cached in `~/.hosoharness/cache/models-<provider>.json` for 24h
//! and refreshed by `/reload`.

use std::collections::BTreeMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;

use super::{ApiKind, ModelInfo, Provider};

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .timeout_connect(Some(Duration::from_secs(3)))
        .build()
        .new_agent()
}

fn cache_path(provider: &str) -> std::path::PathBuf {
    crate::paths::cache_dir().join(format!("models-{provider}.json"))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_cache(provider: &str) -> Option<Vec<ModelInfo>> {
    let raw = std::fs::read_to_string(cache_path(provider)).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let fetched = v.get("fetched_at").and_then(|f| f.as_u64()).unwrap_or(0);
    if now_secs().saturating_sub(fetched) > 24 * 3600 {
        return None;
    }
    serde_json::from_value(v.get("models")?.clone()).ok()
}

fn write_cache(provider: &str, models: &[ModelInfo]) {
    let _ = crate::paths::ensure_dirs();
    let payload = serde_json::json!({"fetched_at": now_secs(), "models": models});
    let _ = std::fs::write(
        cache_path(provider),
        serde_json::to_string(&payload).unwrap_or_default(),
    );
}

/// Probe `{base}/models` for a provider. A fresh cache is used without a
/// network call; `force` refreshes it.
pub fn probe_models(p: &Provider, force: bool) -> Option<Vec<ModelInfo>> {
    if !force {
        if let Some(cached) = read_cache(&p.id) {
            return Some(cached);
        }
    }
    if std::env::var("HOSO_NO_PROBE").is_ok() {
        return read_cache(&p.id);
    }
    match fetch_models(p) {
        Some(models) if !models.is_empty() => {
            write_cache(&p.id, &models);
            Some(models)
        }
        _ => read_cache(&p.id),
    }
}

fn fetch_models(p: &Provider) -> Option<Vec<ModelInfo>> {
    let url = format!("{}/models", p.base_url.trim_end_matches('/'));
    let mut req = agent(Duration::from_secs(8))
        .get(&url)
        .header("accept", "application/json");
    match p.api {
        ApiKind::AnthropicMessages => {
            req = req.header("anthropic-version", "2023-06-01");
            if let Some(k) = &p.api_key {
                req = req.header("x-api-key", k);
            }
        }
        ApiKind::OpenAiCompletions => {
            if let Some(k) = &p.api_key {
                req = req.header("authorization", &format!("Bearer {k}"));
            }
        }
    }
    for (k, v) in &p.headers {
        req = req.header(k.as_str(), v.as_str());
    }
    let mut resp = req.call().ok()?;
    let text = resp.body_mut().read_to_string().ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    let items = v
        .get("data")
        .or_else(|| v.get("models"))
        .and_then(|d| d.as_array())
        .cloned()
        .unwrap_or_default();
    let mut models: Vec<ModelInfo> = Vec::new();
    for item in items {
        let (id, name) = match &item {
            Value::String(s) => (s.clone(), None),
            Value::Object(o) => {
                let id = o
                    .get("id")
                    .or_else(|| o.get("name"))
                    .or_else(|| o.get("model"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let name = o
                    .get("display_name")
                    .or_else(|| o.get("displayName"))
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string());
                // skip obviously non-chat endpoints
                let kind = o.get("type").and_then(|x| x.as_str()).unwrap_or("");
                if kind == "embedding" || kind == "rerank" {
                    continue;
                }
                (id, name)
            }
            _ => continue,
        };
        if id.is_empty() || id.starts_with("embedding") {
            continue;
        }
        models.push(ModelInfo {
            provider: p.id.clone(),
            vision: infer_vision(&id),
            reasoning: infer_reasoning(&id),
            id,
            name,
            context_window: None,
            max_output: None,
        });
    }
    // De-duplicate, keeping order.
    let mut seen = BTreeMap::new();
    models.retain(|m| seen.insert(m.id.clone(), ()).is_none());
    Some(models)
}

pub fn infer_vision(id: &str) -> bool {
    let id = id.to_ascii_lowercase();
    [
        "vision",
        "-vl",
        "gpt-4o",
        "gpt-4.1",
        "gpt-5",
        "claude",
        "gemini",
        "pixtral",
        "llava",
        "qwen2-vl",
        "qwen-vl",
        "internvl",
        "llama-4",
        "muse",
        "grok-2-vision",
        "grok-4",
    ]
    .iter()
    .any(|k| id.contains(k))
}

pub fn infer_reasoning(id: &str) -> bool {
    let id = id.to_ascii_lowercase();
    [
        "o1",
        "o3",
        "o4",
        "reason",
        "thinking",
        "r1",
        "qwq",
        "deepseek-r",
        "-r1",
        "claude-opus",
        "claude-sonnet-4",
        "gpt-5",
        "gemini-2.5",
    ]
    .iter()
    .any(|k| id.contains(k))
}
