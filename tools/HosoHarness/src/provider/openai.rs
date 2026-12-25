//! OpenAI-compatible `/chat/completions` streaming client.
//!
//! Works with OpenAI, OpenRouter, DeepSeek, Groq, Mistral, xAI, Gemini's
//! OpenAI compatibility layer, ollama, llama.cpp, vLLM, LM Studio, HosoHoso
//! and any other OpenAI-compatible endpoint.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::config::ThinkingLevel;
use crate::types::{ContentBlock, Role, StopReason, StreamEvent, Usage};

use super::{ChatRequest, Provider};

fn build_messages(req: &ChatRequest) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    if let Some(sys) = &req.system {
        if !sys.trim().is_empty() {
            out.push(json!({"role":"system","content": sys}));
        }
    }
    for m in &req.messages {
        match m.role {
            Role::System => out.push(json!({"role":"system","content": m.text()})),
            Role::User => {
                let has_image = m
                    .content
                    .iter()
                    .any(|b| matches!(b, ContentBlock::Image { .. }));
                if has_image {
                    let mut parts = Vec::new();
                    for b in &m.content {
                        match b {
                            ContentBlock::Text { text } => {
                                parts.push(json!({"type":"text","text": text}))
                            }
                            ContentBlock::Image { media_type, data } => parts.push(json!({
                                "type":"image_url",
                                "image_url": {"url": format!("data:{media_type};base64,{data}")}
                            })),
                            _ => {}
                        }
                    }
                    out.push(json!({"role":"user","content": parts}));
                } else {
                    out.push(json!({"role":"user","content": m.text()}));
                }
            }
            Role::Assistant => {
                let text = m.text();
                let calls: Vec<Value> = m
                    .tool_uses()
                    .into_iter()
                    .map(|(id, name, input)| {
                        json!({
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": input.to_string()}
                        })
                    })
                    .collect();
                if calls.is_empty() {
                    out.push(json!({"role":"assistant","content": text}));
                } else {
                    let content = if text.is_empty() {
                        Value::Null
                    } else {
                        json!(text)
                    };
                    out.push(json!({"role":"assistant","content": content, "tool_calls": calls}));
                }
            }
            Role::Tool => {
                for b in &m.content {
                    if let ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } = b
                    {
                        let mut c = content.clone();
                        if *is_error {
                            c = format!("ERROR: {c}");
                        }
                        out.push(json!({
                            "role":"tool",
                            "tool_call_id": tool_use_id,
                            "content": c
                        }));
                    }
                }
            }
        }
    }
    out
}

fn build_body(req: &ChatRequest) -> Value {
    let mut body = json!({
        "model": req.model.id,
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": build_messages(req),
    });
    if !req.tools.is_empty() {
        body["tools"] = Value::Array(
            req.tools
                .iter()
                .map(|t| {
                    json!({
                        "type":"function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters
                        }
                    })
                })
                .collect(),
        );
    }
    if let Some(mt) = req.max_tokens {
        body["max_tokens"] = json!(mt);
    }
    if let Some(t) = req.temperature {
        body["temperature"] = json!(t);
    }
    match req.thinking {
        ThinkingLevel::Off => {}
        lvl => {
            body["reasoning_effort"] = json!(match lvl {
                ThinkingLevel::Minimal => "minimal",
                ThinkingLevel::Low => "low",
                ThinkingLevel::Medium => "medium",
                ThinkingLevel::High => "high",
                ThinkingLevel::Off => "none",
            });
        }
    }
    body
}

pub fn stream_chat(
    provider: &Provider,
    req: &ChatRequest,
    on_event: &mut dyn FnMut(StreamEvent),
) -> Result<()> {
    let url = format!(
        "{}/chat/completions",
        provider.base_url.trim_end_matches('/')
    );
    let body = build_body(req);
    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(std::time::Duration::from_secs(10)))
        .build()
        .new_agent();
    let mut request = agent
        .post(&url)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream");
    if let Some(key) = &provider.api_key {
        request = request.header("authorization", &format!("Bearer {key}"));
    }
    for (k, v) in &provider.headers {
        request = request.header(k.as_str(), v.as_str());
    }
    let mut resp = match request.send_json(&body) {
        Ok(r) => r,
        Err(e) => {
            let msg = describe_error(&e, &url);
            on_event(StreamEvent::Failed(msg.clone()));
            bail!(msg);
        }
    };

    let mut accum: Vec<ToolAccum> = Vec::new();
    let mut usage = Usage::default();
    let mut stop: Option<StopReason> = None;
    let mut saw_done = false;

    let mut reader = resp.body_mut().as_reader();
    let mut raw = Vec::new();
    use std::io::Read;
    // Read incrementally and process complete lines.
    let mut chunk = [0u8; 4096];
    loop {
        let n = reader.read(&mut chunk).context("reading SSE stream")?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..n]);
        // Find newlines; keep the remainder.
        while let Some(pos) = raw.iter().position(|b| *b == b'\n') {
            let line_bytes: Vec<u8> = raw.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                saw_done = true;
                break;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(err) = v.get("error") {
                let msg = err
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("provider error")
                    .to_string();
                on_event(StreamEvent::Failed(msg.clone()));
                bail!("{msg}");
            }
            if let Some(u) = v.get("usage") {
                if !u.is_null() {
                    usage.input_tokens = u
                        .get("prompt_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(usage.input_tokens);
                    usage.output_tokens = u
                        .get("completion_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(usage.output_tokens);
                }
            }
            let Some(choice) = v.get("choices").and_then(|c| c.get(0)) else {
                continue;
            };
            if let Some(delta) = choice.get("delta") {
                if let Some(text) = delta.get("content").and_then(|t| t.as_str()) {
                    if !text.is_empty() {
                        on_event(StreamEvent::TextDelta(text.to_string()));
                    }
                }
                let reasoning = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|t| t.as_str());
                if let Some(t) = reasoning {
                    if !t.is_empty() {
                        on_event(StreamEvent::ThinkingDelta(t.to_string()));
                    }
                }
                if let Some(calls) = delta.get("tool_calls").and_then(|c| c.as_array()) {
                    for call in calls {
                        let idx = call.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                        while accum.len() <= idx {
                            accum.push(ToolAccum::default());
                        }
                        let slot = &mut accum[idx];
                        if let Some(id) = call.get("id").and_then(|i| i.as_str()) {
                            if !id.is_empty() {
                                slot.id = id.to_string();
                            }
                        }
                        if let Some(f) = call.get("function") {
                            if let Some(name) = f.get("name").and_then(|n| n.as_str()) {
                                if !slot.name.is_empty() && slot.name != name && !name.is_empty() {
                                    // New call reusing the same index.
                                    slot.args.clear();
                                }
                                if !name.is_empty() {
                                    slot.name = name.to_string();
                                }
                            }
                            if let Some(args) = f.get("arguments").and_then(|a| a.as_str()) {
                                slot.args.push_str(args);
                                if !slot.id.is_empty() {
                                    on_event(StreamEvent::ToolUseDelta {
                                        id: slot.id.clone(),
                                        partial_json: args.to_string(),
                                    });
                                }
                            }
                        }
                        if !slot.announced && !slot.name.is_empty() && !slot.id.is_empty() {
                            slot.announced = true;
                            on_event(StreamEvent::ToolUseStart {
                                id: slot.id.clone(),
                                name: slot.name.clone(),
                            });
                        }
                    }
                }
            }
            if let Some(reason) = choice.get("finish_reason").and_then(|r| r.as_str()) {
                stop = Some(match reason {
                    "tool_calls" | "function_call" => StopReason::ToolUse,
                    "length" => StopReason::MaxTokens,
                    "content_filter" => StopReason::Refused,
                    _ => StopReason::EndTurn,
                });
            }
        }
        if saw_done {
            break;
        }
    }

    for slot in accum.into_iter() {
        if slot.name.is_empty() {
            continue;
        }
        let id = if slot.id.is_empty() {
            format!("call_{}", uuid::Uuid::new_v4().simple())
        } else {
            slot.id
        };
        let input: Value = serde_json::from_str(&slot.args).unwrap_or_else(|_| {
            if slot.args.trim().is_empty() {
                json!({})
            } else {
                json!({"__raw": slot.args})
            }
        });
        on_event(StreamEvent::ToolUseEnd {
            id,
            name: slot.name,
            input,
        });
    }
    let stop = stop.unwrap_or(StopReason::EndTurn);
    on_event(StreamEvent::Done { stop, usage });
    Ok(())
}

#[derive(Default)]
struct ToolAccum {
    id: String,
    name: String,
    args: String,
    announced: bool,
}

pub fn describe_error(e: &ureq::Error, url: &str) -> String {
    match e {
        ureq::Error::StatusCode(code) => format!("HTTP {code} from {url}"),
        other => format!("request to {url} failed: {other}"),
    }
}
