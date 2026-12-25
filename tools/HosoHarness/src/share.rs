//! Session sharing via a self-hostable paste endpoint.
//!
//! Configure `share_url` in settings (or `HOSO_SHARE_URL`). HosoHarness POSTs
//! `{"id", "name", "jsonl"}` and expects `{"url": "https://..."}` back.

use anyhow::{Context, Result, anyhow, bail};
use serde_json::json;

use crate::config::Settings;
use crate::session::Session;

pub fn share_endpoint(settings: &Settings) -> Option<String> {
    settings
        .share_url
        .clone()
        .or_else(|| std::env::var("HOSO_SHARE_URL").ok())
        .filter(|u| !u.trim().is_empty())
}

pub fn share(session: &Session, settings: &Settings) -> Result<String> {
    let endpoint = share_endpoint(settings).ok_or_else(|| {
        anyhow!(
            "no share endpoint configured. Set `share_url` in ~/.hosoharness/settings.json or the HOSO_SHARE_URL environment variable."
        )
    })?;
    let payload = json!({
        "id": session.header.id,
        "name": session.current_name(),
        "cwd": session.header.cwd,
        "jsonl": crate::export::jsonl(session),
    });
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build()
        .new_agent();
    let mut resp = agent
        .post(&endpoint)
        .header("content-type", "application/json")
        .header("accept", "application/json")
        .send_json(&payload)
        .with_context(|| format!("uploading session to {endpoint}"))?;
    let text = resp.body_mut().read_to_string()?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| {
        format!(
            "unexpected share response: {}",
            text.chars().take(200).collect::<String>()
        )
    })?;
    if let Some(url) = v
        .get("url")
        .or_else(|| v.get("link"))
        .and_then(|u| u.as_str())
    {
        return Ok(url.to_string());
    }
    bail!("share endpoint did not return a `url`: {text}")
}
