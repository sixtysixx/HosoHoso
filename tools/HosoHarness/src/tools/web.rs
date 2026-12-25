//! Web search and page fetch.
//!
//! Free providers are used by default:
//! - TinyFish (`TINYFISH_API_KEY`) — free tier, 30 req/min, 500 req/hour.
//! - Parallel (`PARALLEL_API_KEY`) — used as the fallback when a key is present.
//!
//! Provider order and env var names come from `settings.web_search`.

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

use crate::config::WebSearchSettings;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

impl SearchResult {
    pub fn render(&self) -> String {
        format!("- [{}]({})\n  {}", self.title, self.url, self.snippet)
    }
}

fn agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .build()
        .new_agent()
}

fn key_for(provider: &str, cfg: &WebSearchSettings) -> Option<String> {
    let var = match provider {
        "tinyfish" => &cfg.tinyfish_key_env,
        "parallel" => &cfg.parallel_key_env,
        _ => return None,
    };
    std::env::var(var).ok().filter(|k| !k.trim().is_empty())
}

/// Providers that currently have an API key available, in configured order.
pub fn available_providers(cfg: &WebSearchSettings) -> Vec<String> {
    cfg.providers
        .iter()
        .filter(|p| key_for(p, cfg).is_some())
        .cloned()
        .collect()
}

#[derive(Clone)]
pub struct WebContext {
    pub cfg: WebSearchSettings,
}

impl WebContext {
    pub fn new(cfg: WebSearchSettings) -> Self {
        Self { cfg }
    }

    pub fn any_provider(&self) -> bool {
        !available_providers(&self.cfg).is_empty()
    }

    pub fn search(
        &self,
        query: &str,
        max_results: u32,
        recency_minutes: Option<u32>,
    ) -> Result<Vec<SearchResult>> {
        let mut errors: Vec<String> = Vec::new();
        for provider in available_providers(&self.cfg) {
            let key = key_for(&provider, &self.cfg).unwrap();
            let res = match provider.as_str() {
                "tinyfish" => tinyfish_search(&key, query, max_results, recency_minutes),
                "parallel" => parallel_search(&key, query, max_results),
                other => Err(anyhow!("unknown web search provider `{other}`")),
            };
            match res {
                Ok(r) if !r.is_empty() => return Ok(r),
                Ok(_) => errors.push(format!("{provider}: no results")),
                Err(e) => errors.push(format!("{provider}: {e:#}")),
            }
        }
        if errors.is_empty() {
            bail!(
                "no web search provider configured. Set TINYFISH_API_KEY (free: https://agent.tinyfish.ai) or PARALLEL_API_KEY"
            );
        }
        bail!("web search failed — {}", errors.join("; "))
    }

    /// Fetch a URL as markdown. Uses TinyFish when keyed, else plain HTTP + HTML stripping.
    pub fn fetch(&self, url: &str) -> Result<String> {
        if let Some(key) = key_for("tinyfish", &self.cfg) {
            if let Ok(text) = tinyfish_fetch(&key, url) {
                if !text.trim().is_empty() {
                    return Ok(text);
                }
            }
        }
        let mut resp = agent(30)
            .get(url)
            .header(
                "user-agent",
                "HosoHarness/1.0 (+https://github.com/sixtysixx/HosoHarness)",
            )
            .call()
            .map_err(|e| anyhow!("fetch {url}: {e}"))?;
        let body = resp.body_mut().read_to_string()?;
        Ok(html_to_text(&body))
    }
}

fn tinyfish_search(
    key: &str,
    query: &str,
    max_results: u32,
    recency_minutes: Option<u32>,
) -> Result<Vec<SearchResult>> {
    let mut url = format!("https://api.search.tinyfish.ai?query={}", urlencode(query));
    if let Some(r) = recency_minutes {
        url.push_str(&format!("&recency_minutes={r}"));
    }
    let mut resp = agent(30)
        .get(&url)
        .header("X-API-Key", key)
        .header("accept", "application/json")
        .call()
        .map_err(|e| anyhow!("tinyfish search request failed: {e}"))?;
    let text = resp.body_mut().read_to_string()?;
    let v: Value =
        serde_json::from_str(&text).map_err(|e| anyhow!("tinyfish returned invalid JSON: {e}"))?;
    Ok(parse_results(&v, max_results))
}

fn tinyfish_fetch(key: &str, url: &str) -> Result<String> {
    let body = json!({"urls": [url], "format": "markdown", "ttl": 0});
    let mut resp = agent(45)
        .post("https://api.fetch.tinyfish.ai")
        .header("X-API-Key", key)
        .header("content-type", "application/json")
        .send_json(&body)
        .map_err(|e| anyhow!("tinyfish fetch failed: {e}"))?;
    let text = resp.body_mut().read_to_string()?;
    let v: Value = serde_json::from_str(&text)?;
    // Accept several plausible shapes.
    let content = v
        .get("results")
        .and_then(|r| r.as_array())
        .and_then(|arr| arr.first())
        .and_then(|first| {
            first
                .get("content")
                .or_else(|| first.get("markdown"))
                .or_else(|| first.get("text"))
                .and_then(|c| c.as_str())
        })
        .or_else(|| v.get("content").and_then(|c| c.as_str()))
        .or_else(|| v.get("markdown").and_then(|c| c.as_str()))
        .unwrap_or_default()
        .to_string();
    Ok(content)
}

fn parallel_search(key: &str, query: &str, max_results: u32) -> Result<Vec<SearchResult>> {
    let body = json!({
        "objective": query,
        "search_queries": keywords(query),
        "advanced_settings": {"max_results": max_results}
    });
    let mut resp = agent(45)
        .post("https://api.parallel.ai/v1/search")
        .header("x-api-key", key)
        .header("content-type", "application/json")
        .send_json(&body)
        .map_err(|e| anyhow!("parallel search request failed: {e}"))?;
    let text = resp.body_mut().read_to_string()?;
    let v: Value =
        serde_json::from_str(&text).map_err(|e| anyhow!("parallel returned invalid JSON: {e}"))?;
    Ok(parse_results(&v, max_results))
}

fn keywords(query: &str) -> Vec<String> {
    // Parallel wants short keyword queries (3-6 words).
    let words: Vec<&str> = query.split_whitespace().collect();
    if words.len() <= 6 {
        vec![query.to_string()]
    } else {
        vec![words.iter().take(6).cloned().collect::<Vec<_>>().join(" ")]
    }
}

fn parse_results(v: &Value, max_results: u32) -> Vec<SearchResult> {
    let items = v
        .get("results")
        .or_else(|| v.get("web").and_then(|w| w.get("results")))
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for item in items.into_iter().take(max_results as usize) {
        let title = item
            .get("title")
            .and_then(|t| t.as_str())
            .unwrap_or("(untitled)")
            .to_string();
        let url = item
            .get("url")
            .or_else(|| item.get("link"))
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        let mut snippet = item
            .get("snippet")
            .or_else(|| item.get("description"))
            .or_else(|| item.get("content"))
            .or_else(|| item.get("text"))
            .and_then(|t| t.as_str())
            .map(|s| s.to_string());
        if snippet.is_none() {
            if let Some(ex) = item.get("excerpts").and_then(|e| e.as_array()) {
                snippet = Some(
                    ex.iter()
                        .filter_map(|e| e.as_str())
                        .collect::<Vec<_>>()
                        .join(" … "),
                );
            }
        }
        let mut snippet = snippet.unwrap_or_default().replace('\n', " ");
        if snippet.chars().count() > 400 {
            snippet = snippet.chars().take(400).collect::<String>() + "…";
        }
        if let Some(date) = item.get("publish_date").and_then(|d| d.as_str()) {
            if !date.is_empty() {
                snippet = format!("[{date}] {snippet}");
            }
        }
        if url.is_empty() && title == "(untitled)" {
            continue;
        }
        out.push(SearchResult {
            title,
            url,
            snippet,
        });
    }
    out
}

pub fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Very small HTML → text converter (drops scripts/styles, keeps headings and links).
pub fn html_to_text(html: &str) -> String {
    let mut out = String::new();
    let lower = html.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    let mut skip_until: Option<&str> = None;
    while i < bytes.len() {
        if let Some(tag) = skip_until {
            if let Some(pos) = lower[i..].find(tag) {
                i += pos + tag.len();
                skip_until = None;
                continue;
            }
            break;
        }
        if html[i..].starts_with('<') {
            let end = match html[i..].find('>') {
                Some(e) => i + e,
                None => break,
            };
            let tag = lower[i + 1..end].trim().to_string();
            let name: String = tag
                .trim_start_matches('/')
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if name == "script" || name == "style" || name == "noscript" {
                skip_until = Some(if name == "script" {
                    "</script"
                } else if name == "style" {
                    "</style"
                } else {
                    "</noscript"
                });
            } else if matches!(
                name.as_str(),
                "p" | "div"
                    | "br"
                    | "li"
                    | "tr"
                    | "h1"
                    | "h2"
                    | "h3"
                    | "h4"
                    | "section"
                    | "article"
            ) {
                out.push('\n');
                if name.starts_with('h') {
                    out.push_str("## ");
                }
            }
            i = end + 1;
            continue;
        }
        out.push(html[i..].chars().next().unwrap());
        i += html[i..].chars().next().unwrap().len_utf8();
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    let mut cleaned = String::new();
    let mut blank = 0;
    for line in decoded.lines() {
        let l = line.trim();
        if l.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        cleaned.push_str(l);
        cleaned.push('\n');
    }
    cleaned
}
