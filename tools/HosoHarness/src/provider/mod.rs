//! Provider registry: built-in providers, auto-discovery, custom providers,
//! and the request/streaming interface implemented by the OpenAI and Anthropic
//! wire protocols.

pub mod anthropic;
pub mod discover;
pub mod openai;

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{AuthStore, Settings, ThinkingLevel};
use crate::types::{Message, StreamEvent, ToolSpec};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ApiKind {
    #[serde(alias = "openai", alias = "openai-completions", alias = "openai_chat")]
    OpenAiCompletions,
    #[serde(
        alias = "anthropic",
        alias = "anthropic-messages",
        alias = "anthropic_messages"
    )]
    AnthropicMessages,
}

impl Default for ApiKind {
    fn default() -> Self {
        ApiKind::OpenAiCompletions
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub provider: String,
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "contextWindow", alias = "context_window")]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub reasoning: bool,
    #[serde(default, alias = "maxTokens")]
    pub max_output: Option<u64>,
}

impl ModelInfo {
    /// Canonical `provider/model` key.
    pub fn key(&self) -> String {
        format!("{}/{}", self.provider, self.id)
    }
    pub fn label(&self) -> String {
        self.name.clone().unwrap_or_else(|| self.id.clone())
    }
    pub fn supports_vision(&self) -> bool {
        self.vision || self.id.contains("vision") || self.id.contains("-vl")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Builtin,
    Custom,
    Discovered,
}

#[derive(Debug, Clone)]
pub struct Provider {
    pub id: String,
    pub base_url: String,
    pub api: ApiKind,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub headers: Vec<(String, String)>,
    pub models: Vec<ModelInfo>,
    pub origin: Origin,
    /// Local providers (ollama, lmstudio, hosohoso) work without a key.
    pub local: bool,
}

impl Provider {
    pub fn has_credentials(&self) -> bool {
        self.api_key.is_some() || self.local
    }
}

/// Built-in provider table used for auto-discovery.
pub struct Builtin {
    pub id: &'static str,
    pub base_url: &'static str,
    pub key_env: &'static str,
    pub api: ApiKind,
    pub local: bool,
    /// Fallback model ids used when discovery fails or returns nothing.
    pub fallback: &'static [&'static str],
}

pub const BUILTINS: &[Builtin] = &[
    Builtin {
        id: "openai",
        base_url: "https://api.openai.com/v1",
        key_env: "OPENAI_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &["gpt-4.1", "gpt-4o"],
    },
    Builtin {
        id: "anthropic",
        base_url: "https://api.anthropic.com/v1",
        key_env: "ANTHROPIC_API_KEY",
        api: ApiKind::AnthropicMessages,
        local: false,
        fallback: &["claude-sonnet-4-5", "claude-opus-4-1"],
    },
    Builtin {
        id: "openrouter",
        base_url: "https://openrouter.ai/api/v1",
        key_env: "OPENROUTER_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &[],
    },
    Builtin {
        id: "deepseek",
        base_url: "https://api.deepseek.com/v1",
        key_env: "DEEPSEEK_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &["deepseek-chat", "deepseek-reasoner"],
    },
    Builtin {
        id: "groq",
        base_url: "https://api.groq.com/openai/v1",
        key_env: "GROQ_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &[],
    },
    Builtin {
        id: "mistral",
        base_url: "https://api.mistral.ai/v1",
        key_env: "MISTRAL_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &[],
    },
    Builtin {
        id: "xai",
        base_url: "https://api.x.ai/v1",
        key_env: "XAI_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &["grok-3"],
    },
    Builtin {
        id: "gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        key_env: "GEMINI_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &["gemini-2.5-pro", "gemini-2.5-flash"],
    },
    Builtin {
        id: "cerebras",
        base_url: "https://api.cerebras.ai/v1",
        key_env: "CEREBRAS_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &[],
    },
    Builtin {
        id: "together",
        base_url: "https://api.together.xyz/v1",
        key_env: "TOGETHER_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &[],
    },
    Builtin {
        id: "fireworks",
        base_url: "https://api.fireworks.ai/inference/v1",
        key_env: "FIREWORKS_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: false,
        fallback: &[],
    },
    Builtin {
        id: "hosohoso",
        base_url: "http://localhost:8000/v1",
        key_env: "HOSOHOSO_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: true,
        fallback: &[],
    },
    Builtin {
        id: "ollama",
        base_url: "http://localhost:11434/v1",
        key_env: "OLLAMA_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: true,
        fallback: &[],
    },
    Builtin {
        id: "lmstudio",
        base_url: "http://localhost:1234/v1",
        key_env: "LMSTUDIO_API_KEY",
        api: ApiKind::OpenAiCompletions,
        local: true,
        fallback: &[],
    },
];

/// A complete request to a provider.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: ModelInfo,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: Option<u32>,
    pub thinking: ThinkingLevel,
    pub temperature: Option<f32>,
}

impl ChatRequest {
    pub fn stream(&self, provider: &Provider, on_event: &mut dyn FnMut(StreamEvent)) -> Result<()> {
        match provider.api {
            ApiKind::OpenAiCompletions => openai::stream_chat(provider, self, on_event),
            ApiKind::AnthropicMessages => anthropic::stream_chat(provider, self, on_event),
        }
    }
}

/// Aggregated view of every configured and discovered provider.
#[derive(Default)]
pub struct Registry {
    pub providers: BTreeMap<String, Provider>,
    pub warnings: Vec<String>,
}

impl Registry {
    /// Build the registry from custom `models.json`, built-ins, saved auth and
    /// optional auto-discovery against `/v1/models`.
    pub fn build(settings: &Settings, auth: &AuthStore, probe: bool) -> Self {
        Self::build_with(settings, auth, probe, false)
    }

    /// Like [`Registry::build`]; `force_refresh` ignores fresh model caches
    /// and probes every provider again (used by `/reload`).
    pub fn build_with(
        settings: &Settings,
        auth: &AuthStore,
        probe: bool,
        force_refresh: bool,
    ) -> Self {
        let mut reg = Registry::default();
        reg.load_custom(auth);
        reg.load_builtins(settings, auth);
        if settings.auto_discovery && probe {
            reg.probe_all(force_refresh);
        }
        reg.fill_fallbacks();
        // Filter to providers that have credentials at all.
        reg.providers
            .retain(|_, p| p.has_credentials() || !p.models.is_empty());
        reg
    }

    fn load_custom(&mut self, auth: &AuthStore) {
        let path = crate::paths::models_path();
        let raw = match std::fs::read_to_string(&path) {
            Ok(r) => r,
            Err(_) => return,
        };
        #[derive(Deserialize, Default)]
        struct CustomFile {
            #[serde(default)]
            providers: BTreeMap<String, CustomProvider>,
        }
        #[derive(Deserialize)]
        struct CustomProvider {
            #[serde(alias = "baseUrl", alias = "base_url")]
            base_url: Option<String>,
            #[serde(default)]
            api: ApiKind,
            #[serde(alias = "apiKey", alias = "api_key", default)]
            api_key: Option<String>,
            #[serde(alias = "apiKeyEnv", alias = "api_key_env", default)]
            api_key_env: Option<String>,
            #[serde(default)]
            headers: BTreeMap<String, String>,
            #[serde(default)]
            models: Vec<Value>,
            #[serde(default)]
            local: bool,
        }
        let file: CustomFile = match serde_json::from_str(&raw) {
            Ok(f) => f,
            Err(e) => {
                self.warnings.push(format!("models.json: {e}"));
                return;
            }
        };
        for (id, cp) in file.providers {
            let base_url = cp
                .base_url
                .or_else(|| {
                    BUILTINS
                        .iter()
                        .find(|b| b.id == id)
                        .map(|b| b.base_url.to_string())
                })
                .unwrap_or_default();
            if base_url.is_empty() {
                self.warnings
                    .push(format!("provider `{id}`: missing baseUrl"));
                continue;
            }
            let api_key = cp
                .api_key
                .filter(|k| !k.is_empty())
                .or_else(|| cp.api_key_env.as_ref().and_then(|e| std::env::var(e).ok()))
                .or_else(|| auth.get(&id).cloned());
            let mut models = Vec::new();
            for m in cp.models {
                match m {
                    Value::String(s) => models.push(ModelInfo {
                        provider: id.clone(),
                        id: s,
                        name: None,
                        context_window: None,
                        vision: false,
                        reasoning: false,
                        max_output: None,
                    }),
                    Value::Object(o) => {
                        let mid = o
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("model")
                            .to_string();
                        let parse_u64 = |key: &str| {
                            o.get(key).and_then(|v| v.as_u64()).or_else(|| {
                                // support values like "200k" / "1m"
                                o.get(key).and_then(|v| v.as_str()).and_then(parse_size)
                            })
                        };
                        models.push(ModelInfo {
                            provider: id.clone(),
                            id: mid.clone(),
                            name: o
                                .get("name")
                                .or_else(|| o.get("displayName"))
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string()),
                            context_window: parse_u64("contextWindow")
                                .or_else(|| parse_u64("context_window")),
                            vision: o
                                .get("vision")
                                .or_else(|| o.get("supportsVision"))
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false),
                            reasoning: o
                                .get("reasoning")
                                .or_else(|| o.get("supportsReasoning"))
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false),
                            max_output: parse_u64("maxTokens").or_else(|| parse_u64("max_output")),
                        });
                    }
                    _ => {}
                }
            }
            self.providers.insert(
                id.clone(),
                Provider {
                    id,
                    base_url,
                    api: cp.api,
                    api_key,
                    api_key_env: cp.api_key_env,
                    headers: cp.headers.into_iter().collect(),
                    models,
                    origin: Origin::Custom,
                    local: cp.local,
                },
            );
        }
    }

    fn load_builtins(&mut self, _settings: &Settings, auth: &AuthStore) {
        for b in BUILTINS {
            if self.providers.contains_key(b.id) {
                continue;
            }
            let env_key = std::env::var(b.key_env).ok().filter(|k| !k.is_empty());
            let api_key = env_key.clone().or_else(|| auth.get(b.id).cloned());
            if api_key.is_none() && !b.local {
                continue;
            }
            let base_url = if b.id == "ollama" {
                std::env::var("OLLAMA_HOST")
                    .map(|h| format!("{}/v1", h.trim_end_matches('/')))
                    .unwrap_or_else(|_| b.base_url.to_string())
            } else if b.id == "hosohoso" {
                std::env::var("HOSOHO_BASE_URL").unwrap_or_else(|_| b.base_url.to_string())
            } else {
                b.base_url.to_string()
            };
            self.providers.insert(
                b.id.to_string(),
                Provider {
                    id: b.id.to_string(),
                    base_url,
                    api: b.api,
                    api_key,
                    api_key_env: Some(b.key_env.to_string()),
                    headers: Vec::new(),
                    models: Vec::new(),
                    origin: Origin::Builtin,
                    local: b.local,
                },
            );
        }
    }

    fn probe_all(&mut self, force_refresh: bool) {
        let ids: Vec<String> = self.providers.keys().cloned().collect();
        // Probe every provider at once so one slow or unreachable endpoint
        // cannot hold up startup for the others.
        let probed: Vec<(String, Option<Vec<ModelInfo>>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = ids
                .iter()
                .map(|id| {
                    let p = &self.providers[id];
                    scope.spawn(move || (id.clone(), discover::probe_models(p, force_refresh)))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| (String::new(), None)))
                .collect()
        });
        for (id, models) in probed {
            if let Some(models) = models {
                if let Some(p) = self.providers.get_mut(&id) {
                    p.models = models;
                    p.origin = Origin::Builtin;
                }
            }
        }
    }

    fn fill_fallbacks(&mut self) {
        for b in BUILTINS {
            if let Some(p) = self.providers.get_mut(b.id) {
                if p.models.is_empty() {
                    p.models = b
                        .fallback
                        .iter()
                        .map(|m| ModelInfo {
                            provider: b.id.to_string(),
                            id: m.to_string(),
                            name: None,
                            context_window: None,
                            vision: m.contains("4o")
                                || m.contains("gemini")
                                || m.contains("claude"),
                            reasoning: m.contains("reasoner")
                                || m.contains("o3")
                                || m.contains("o4"),
                            max_output: None,
                        })
                        .collect();
                }
            }
        }
    }

    pub fn provider(&self, id: &str) -> Option<&Provider> {
        self.providers.get(id)
    }

    pub fn models(&self) -> Vec<&ModelInfo> {
        let mut out: Vec<&ModelInfo> = self
            .providers
            .values()
            .filter(|p| p.has_credentials())
            .flat_map(|p| p.models.iter())
            .collect();
        out.sort_by_key(|m| m.key());
        out
    }

    pub fn find_model(&self, spec: &str) -> Result<(Provider, ModelInfo)> {
        if let Some((prov, model)) = spec.split_once('/') {
            if let Some(p) = self.providers.get(prov) {
                if let Some(m) = p.models.iter().find(|m| m.id == model) {
                    return Ok((p.clone(), m.clone()));
                }
                // Allow specifying an id that discovery has not listed.
                return Ok((
                    p.clone(),
                    ModelInfo {
                        provider: prov.to_string(),
                        id: model.to_string(),
                        name: None,
                        context_window: None,
                        vision: model.contains("vision") || model.contains("vl"),
                        reasoning: false,
                        max_output: None,
                    },
                ));
            }
            bail!(
                "unknown provider `{prov}` (known: {})",
                self.provider_ids().join(", ")
            );
        }
        // bare model id: search all providers
        let all = self.models();
        if let Some(m) = all.into_iter().find(|m| m.id == spec) {
            let p = self.providers.get(&m.provider).cloned().unwrap();
            return Ok((p, m.clone()));
        }
        bail!(
            "unknown model `{spec}`. Use `/model provider/model`. Available providers: {}",
            self.provider_ids().join(", ")
        )
    }

    pub fn provider_ids(&self) -> Vec<String> {
        self.providers
            .iter()
            .filter(|(_, p)| p.has_credentials())
            .map(|(k, _)| k.clone())
            .collect()
    }
}

fn parse_size(v: &str) -> Option<u64> {
    let v = v.trim().to_ascii_lowercase();
    let (num, mult) = match v.chars().last()? {
        'k' => (&v[..v.len() - 1], 1_000),
        'm' => (&v[..v.len() - 1], 1_000_000),
        _ => (v.as_str(), 1),
    };
    num.parse::<f64>().ok().map(|n| (n * mult as f64) as u64)
}

/// Resolve which model to use at startup.
pub fn resolve_initial_model(
    registry: &Registry,
    settings: &Settings,
) -> Option<(Provider, ModelInfo)> {
    if let Some(spec) = &settings.model {
        if let Ok(pair) = registry.find_model(spec) {
            return Some(pair);
        }
    }
    let models = registry.models();
    let first = models.first()?;
    let provider = registry.provider(&first.provider)?.clone();
    Some((provider, (*first).clone()))
}
