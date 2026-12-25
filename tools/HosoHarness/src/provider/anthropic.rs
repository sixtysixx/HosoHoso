//! Anthropic `/v1/messages` streaming client.

use std::io::Read;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::config::ThinkingLevel;
use crate::types::{ContentBlock, Message, Role, StopReason, StreamEvent, Usage};

use super::{ChatRequest, Provider};

fn build_messages(req: &ChatRequest) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for m in &req.messages {
        match m.role {
            Role::System => {}
            Role::User => {
                let blocks = user_blocks(m, false);
                if !blocks.is_empty() {
                    out.push(json!({"role":"user","content": blocks}));
                }
            }
            Role::Tool => {
                let blocks = user_blocks(m, true);
                if !blocks.is_empty() {
                    out.push(json!({"role":"user","content": blocks}));
                }
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                for b in &m.content {
                    match b {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            blocks.push(json!({"type":"text","text": text}))
                        }
                        ContentBlock::ToolUse { id, name, input } => blocks.push(
                            json!({"type":"tool_use","id": id, "name": name, "input": input}),
                        ),
                        _ => {}
                    }
                }
                if !blocks.is_empty() {
                    out.push(json!({"role":"assistant","content": blocks}));
                }
            }
        }
    }
    out
}

fn user_blocks(m: &Message, tool_results: bool) -> Vec<Value> {
    let mut blocks = Vec::new();
    for b in &m.content {
        match b {
            ContentBlock::Text { text } if !text.is_empty() => {
                blocks.push(json!({"type":"text","text": text}))
            }
            ContentBlock::Image { media_type, data } => blocks.push(json!({
                "type":"image",
                "source": {"type":"base64","media_type": media_type,"data": data}
            })),
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } if tool_results => blocks.push(json!({
                "type":"tool_result",
                "tool_use_id": tool_use_id,
                "content": content,
                "is_error": is_error
            })),
            _ => {}
        }
    }
    blocks
}

fn system_text(req: &ChatRequest) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(sys) = &req.system {
        if !sys.trim().is_empty() {
            parts.push(sys.clone());
        }
    }
    for m in &req.messages {
        if m.role == Role::System {
            let t = m.text();
            if !t.trim().is_empty() {
                parts.push(t);
            }
        }
    }
    parts.join("\n\n")
}

pub fn stream_chat(
    provider: &Provider,
    req: &ChatRequest,
    on_event: &mut dyn FnMut(StreamEvent),
) -> Result<()> {
    let url = format!("{}/messages", provider.base_url.trim_end_matches('/'));
    let thinking_budget = req.thinking.budget_tokens();
    let mut max_tokens = req.max_tokens.unwrap_or(8192) as u64;
    if thinking_budget > 0 {
        max_tokens = max_tokens.max(thinking_budget + 4096);
    }
    let system = system_text(req);
    let mut body = json!({
        "model": req.model.id,
        "max_tokens": max_tokens,
        "messages": build_messages(req),
        "stream": true,
    });
    if !system.is_empty() {
        body["system"] = json!(system);
    }
    if !req.tools.is_empty() {
        body["tools"] = Value::Array(
            req.tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters
                    })
                })
                .collect(),
        );
    }
    if let Some(t) = req.temperature {
        body["temperature"] = json!(t);
    }
    if thinking_budget > 0 {
        body["thinking"] = json!({"type":"enabled","budget_tokens": thinking_budget});
    } else if matches!(req.thinking, ThinkingLevel::Off) {
    }

    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(std::time::Duration::from_secs(10)))
        .build()
        .new_agent();
    let mut request = agent
        .post(&url)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .header("anthropic-version", "2023-06-01");
    if let Some(key) = &provider.api_key {
        request = request.header("x-api-key", key);
    }
    for (k, v) in &provider.headers {
        request = request.header(k.as_str(), v.as_str());
    }
    let mut resp = match request.send_json(&body) {
        Ok(r) => r,
        Err(e) => {
            let msg = super::openai::describe_error(&e, &url);
            on_event(StreamEvent::Failed(msg.clone()));
            bail!(msg);
        }
    };

    let mut usage = Usage::default();
    let mut stop: Option<StopReason> = None;
    // index -> (id, name, partial_json)
    let mut tools: Vec<(usize, String, String, String)> = Vec::new();
    let mut raw: Vec<u8> = Vec::new();
    let mut event_name = String::new();
    let mut reader = resp.body_mut().as_reader();
    let mut chunk = [0u8; 4096];
    'outer: loop {
        let n = reader
            .read(&mut chunk)
            .context("reading Anthropic SSE stream")?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..n]);
        while let Some(pos) = raw.iter().position(|b| *b == b'\n') {
            let line_bytes: Vec<u8> = raw.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
            if line.is_empty() {
                continue;
            }
            if let Some(ev) = line.strip_prefix("event:") {
                event_name = ev.trim().to_string();
                continue;
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let kind = v
                .get("type")
                .and_then(|t| t.as_str())
                .unwrap_or(event_name.as_str())
                .to_string();
            match kind.as_str() {
                "error" => {
                    let msg = v
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|m| m.as_str())
                        .unwrap_or("Anthropic stream error")
                        .to_string();
                    on_event(StreamEvent::Failed(msg.clone()));
                    bail!("{msg}");
                }
                "message_start" => {
                    if let Some(u) = v.get("message").and_then(|m| m.get("usage")) {
                        usage.input_tokens = u
                            .get("input_tokens")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(usage.input_tokens);
                    }
                }
                "content_block_start" => {
                    let index = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                    if let Some(cb) = v.get("content_block") {
                        if cb.get("type").and_then(|t| t.as_str()) == Some("tool_use") {
                            let id = cb
                                .get("id")
                                .and_then(|i| i.as_str())
                                .unwrap_or("")
                                .to_string();
                            let name = cb
                                .get("name")
                                .and_then(|n| n.as_str())
                                .unwrap_or("")
                                .to_string();
                            on_event(StreamEvent::ToolUseStart {
                                id: id.clone(),
                                name: name.clone(),
                            });
                            tools.push((index, id, name, String::new()));
                        } else if cb.get("type").and_then(|t| t.as_str()) == Some("text") {
                            if let Some(t) = cb.get("text").and_then(|t| t.as_str()) {
                                if !t.is_empty() {
                                    on_event(StreamEvent::TextDelta(t.to_string()));
                                }
                            }
                        }
                    }
                }
                "content_block_delta" => {
                    let index = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                    if let Some(delta) = v.get("delta") {
                        match delta.get("type").and_then(|t| t.as_str()) {
                            Some("text_delta") => {
                                if let Some(t) = delta.get("text").and_then(|t| t.as_str()) {
                                    on_event(StreamEvent::TextDelta(t.to_string()));
                                }
                            }
                            Some("thinking_delta") => {
                                if let Some(t) = delta.get("thinking").and_then(|t| t.as_str()) {
                                    on_event(StreamEvent::ThinkingDelta(t.to_string()));
                                }
                            }
                            Some("input_json_delta") => {
                                if let Some(p) = delta.get("partial_json").and_then(|t| t.as_str())
                                {
                                    if let Some(slot) = tools.iter_mut().find(|t| t.0 == index) {
                                        slot.3.push_str(p);
                                        on_event(StreamEvent::ToolUseDelta {
                                            id: slot.1.clone(),
                                            partial_json: p.to_string(),
                                        });
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "content_block_stop" => {
                    let index = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                    if let Some(pos) = tools.iter().position(|t| t.0 == index) {
                        let (_, id, name, args) = tools.remove(pos);
                        let input: Value = serde_json::from_str(&args).unwrap_or_else(|_| {
                            if args.trim().is_empty() {
                                json!({})
                            } else {
                                json!({"__raw": args})
                            }
                        });
                        on_event(StreamEvent::ToolUseEnd { id, name, input });
                    }
                }
                "message_delta" => {
                    if let Some(d) = v.get("delta") {
                        if let Some(reason) = d.get("stop_reason").and_then(|r| r.as_str()) {
                            stop = Some(match reason {
                                "tool_use" => StopReason::ToolUse,
                                "max_tokens" => StopReason::MaxTokens,
                                "refusal" => StopReason::Refused,
                                _ => StopReason::EndTurn,
                            });
                        }
                    }
                    if let Some(u) = v.get("usage") {
                        if let Some(o) = u.get("output_tokens").and_then(|x| x.as_u64()) {
                            usage.output_tokens = o;
                        }
                    }
                }
                "message_stop" => break 'outer,
                _ => {}
            }
            event_name.clear();
        }
    }

    let stop = stop.unwrap_or(StopReason::EndTurn);
    on_event(StreamEvent::Done { stop, usage });
    Ok(())
}
