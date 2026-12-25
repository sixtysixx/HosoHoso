//! Model Context Protocol (MCP) client support.
//!
//! Reads `~/.hosoharness/mcp.json` and (for trusted projects) `<project>/.hoso/mcp.json`.
//! Supports stdio servers and streamable-HTTP servers, tool discovery and calls,
//! plus enable/disable/exposure management surfaced through `/mcp`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::Settings;
use crate::paths;
use crate::types::ToolSpec;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct McpServerConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    #[serde(
        rename = "bearerTokenEnvVar",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub bearer_token_env_var: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<String>,
    #[serde(
        rename = "toolExposure",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub tool_exposure: Option<Vec<String>>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

impl McpServerConfig {
    /// A partial override (only enabling/exposure) keeps the base server's transport.
    fn is_partial(&self) -> bool {
        self.command.is_none() && self.url.is_none() && self.kind.is_none()
    }
    fn merge_over(&self, base: &McpServerConfig) -> McpServerConfig {
        if !self.is_partial() {
            return self.clone();
        }
        let mut out = base.clone();
        if self.enabled.is_some() {
            out.enabled = self.enabled;
        }
        if self.exposure.is_some() {
            out.exposure = self.exposure.clone();
        }
        if self.tool_exposure.is_some() {
            out.tool_exposure = self.tool_exposure.clone();
        }
        out
    }
    pub fn is_enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }
    pub fn exposure_mode(&self) -> &str {
        self.exposure.as_deref().unwrap_or("direct")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct McpFile {
    #[serde(rename = "mcpServers", default)]
    pub servers: BTreeMap<String, McpServerConfig>,
}

impl McpFile {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        let f: McpFile =
            serde_json::from_str(&raw).with_context(|| format!("parsing {}", path.display()))?;
        Ok(f)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Effective server configuration after merging user, project and settings.
#[derive(Debug, Clone)]
pub struct ResolvedServer {
    pub name: String,
    pub config: McpServerConfig,
    pub origin: &'static str,
}

pub fn resolve_servers(
    cwd: &Path,
    settings: &Settings,
    project_trusted: bool,
) -> Vec<ResolvedServer> {
    let user = McpFile::load(&paths::mcp_path()).unwrap_or_default();
    let project = if project_trusted {
        McpFile::load(&paths::project_paths(cwd).mcp).unwrap_or_default()
    } else {
        McpFile::default()
    };
    let mut out: Vec<ResolvedServer> = Vec::new();
    for (name, cfg) in &user.servers {
        let mut cfg = cfg.clone();
        if let Some(p) = project.servers.get(name) {
            cfg = p.merge_over(&cfg);
        }
        if let Some(en) = settings.mcp_enabled.get(name) {
            cfg.enabled = Some(*en);
        }
        out.push(ResolvedServer {
            name: name.clone(),
            config: cfg,
            origin: "user",
        });
    }
    for (name, cfg) in &project.servers {
        if user.servers.contains_key(name) {
            continue;
        }
        let mut cfg = cfg.clone();
        if let Some(en) = settings.mcp_enabled.get(name) {
            cfg.enabled = Some(*en);
        }
        out.push(ResolvedServer {
            name: name.clone(),
            config: cfg,
            origin: "project",
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Add or update a server entry in the user-level `mcp.json`.
pub fn upsert_user_server(name: &str, cfg: McpServerConfig) -> Result<()> {
    let path = paths::mcp_path();
    let mut file = McpFile::load(&path).unwrap_or_default();
    file.servers.insert(name.to_string(), cfg);
    file.save(&path)
}

pub fn remove_user_server(name: &str) -> Result<bool> {
    let path = paths::mcp_path();
    let mut file = McpFile::load(&path).unwrap_or_default();
    let removed = file.servers.remove(name).is_some();
    file.save(&path)?;
    Ok(removed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(rename = "inputSchema", default)]
    pub input_schema: Value,
}

enum Transport {
    Stdio {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    },
    Http {
        url: String,
        headers: Vec<(String, String)>,
        session_id: Option<String>,
    },
}

pub struct McpClient {
    pub name: String,
    pub config: McpServerConfig,
    transport: Transport,
    next_id: u64,
    pub server_info: String,
    pub protocol_version: String,
    pub tools: Vec<McpTool>,
    pub connected: bool,
    pub last_error: Option<String>,
}

impl McpClient {
    pub fn connect(name: &str, config: &McpServerConfig) -> Result<Self> {
        let transport = if let Some(url) = &config.url {
            let mut headers: Vec<(String, String)> = config
                .headers
                .iter()
                .map(|(k, v)| (k.clone(), expand_env(v)))
                .collect();
            if let Some(env_var) = &config.bearer_token_env_var {
                if let Ok(tok) = std::env::var(env_var) {
                    headers.push(("Authorization".into(), format!("Bearer {tok}")));
                }
            }
            Transport::Http {
                url: url.clone(),
                headers,
                session_id: None,
            }
        } else if let Some(command) = &config.command {
            let mut cmd = Command::new(command);
            cmd.args(&config.args);
            for (k, v) in &config.env {
                cmd.env(k, expand_env(v));
            }
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = cmd
                .spawn()
                .with_context(|| format!("spawning MCP server `{name}` ({command})"))?;
            let stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
            let stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
            Transport::Stdio {
                child,
                stdin,
                stdout: BufReader::new(stdout),
            }
        } else {
            bail!("MCP server `{name}` has neither `command` nor `url`");
        };

        let mut client = McpClient {
            name: name.to_string(),
            config: config.clone(),
            transport,
            next_id: 0,
            server_info: String::new(),
            protocol_version: String::new(),
            tools: Vec::new(),
            connected: false,
            last_error: None,
        };
        let init = client.request(
            "initialize",
            json!({
                "protocolVersion": "2025-06-18",
                "capabilities": { "tools": {}, "roots": { "listChanged": false } },
                "clientInfo": { "name": "hosoharness", "version": env!("CARGO_PKG_VERSION") }
            }),
        )?;
        client.protocol_version = init
            .get("protocolVersion")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        if let Some(info) = init.get("serverInfo") {
            let n = info.get("name").and_then(|v| v.as_str()).unwrap_or(name);
            let v = info.get("version").and_then(|v| v.as_str()).unwrap_or("");
            client.server_info = if v.is_empty() {
                n.to_string()
            } else {
                format!("{n} {v}")
            };
        }
        client.notify("notifications/initialized", json!({}))?;
        client.connected = true;
        client.refresh_tools()?;
        Ok(client)
    }

    pub fn refresh_tools(&mut self) -> Result<()> {
        let resp = self.request("tools/list", json!({}))?;
        let tools: Vec<McpTool> = resp
            .get("tools")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .unwrap_or_default()
            .unwrap_or_default();
        self.tools = tools;
        Ok(())
    }

    pub fn call_tool(&mut self, tool: &str, args: &Value) -> Result<String> {
        let resp = self.request("tools/call", json!({ "name": tool, "arguments": args }))?;
        if let Some(err) = resp.get("error") {
            bail!("{}", err);
        }
        let is_error = resp
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let text = render_content(resp.get("content"));
        if is_error {
            bail!("{text}");
        }
        Ok(text)
    }

    fn next_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let msg = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        self.write_message(&msg)
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id();
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        match &mut self.transport {
            Transport::Stdio { stdin, stdout, .. } => {
                let line = serde_json::to_string(&msg)?;
                writeln!(stdin, "{line}")?;
                stdin.flush()?;
                loop {
                    let mut buf = String::new();
                    let n = stdout.read_line(&mut buf)?;
                    if n == 0 {
                        bail!("MCP server `{}` closed stdout", self.name);
                    }
                    let trimmed = buf.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                        if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                            if let Some(err) = val.get("error") {
                                bail!("MCP error from `{}`: {err}", self.name);
                            }
                            return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                        }
                    }
                }
            }
            Transport::Http {
                url,
                headers,
                session_id,
            } => {
                let body = serde_json::to_string(&msg)?;
                let parsed = http_rpc(url, headers, session_id.as_deref(), &body)?;
                Ok(parsed.get("result").cloned().unwrap_or(Value::Null))
            }
        }
    }

    fn write_message(&mut self, msg: &Value) -> Result<()> {
        match &mut self.transport {
            Transport::Stdio { stdin, .. } => {
                let line = serde_json::to_string(msg)?;
                writeln!(stdin, "{line}")?;
                stdin.flush()?;
                Ok(())
            }
            Transport::Http {
                url,
                headers,
                session_id,
            } => {
                let body = serde_json::to_string(msg)?;
                http_rpc(url, headers, session_id.as_deref(), &body)?;
                Ok(())
            }
        }
    }

    pub fn close(&mut self) {
        if let Transport::Stdio { child, .. } = &mut self.transport {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.connected = false;
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        self.close();
    }
}

fn expand_env(v: &str) -> String {
    // Expand `${VAR}` references.
    let mut out = String::new();
    let mut rest = v;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        match after.find('}') {
            Some(j) => {
                let name = &after[..j];
                out.push_str(&std::env::var(name).unwrap_or_default());
                rest = &after[j + 1..];
            }
            None => {
                out.push_str("${");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn render_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item.get("type").and_then(|t| t.as_str()) {
                Some("text") => item
                    .get("text")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string(),
                Some(kind) => format!("[{kind}]"),
                None => item.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn http_rpc(
    url: &str,
    headers: &[(String, String)],
    session_id: Option<&str>,
    body: &str,
) -> Result<Value> {
    let mut req = ureq::post(url)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    for (k, v) in headers {
        req = req.header(k.as_str(), v.as_str());
    }
    if let Some(sid) = session_id {
        req = req.header("mcp-session-id", sid);
    }
    let mut resp = match req.send(body) {
        Ok(r) => r,
        Err(e) => {
            // ureq returns Err for status codes; surface the body when possible.
            bail!("MCP HTTP request to {url} failed: {e}");
        }
    };
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let text = resp.body_mut().read_to_string()?;
    if ctype.contains("text/event-stream") {
        for line in text.lines() {
            if let Some(data) = line.strip_prefix("data:") {
                let d = data.trim();
                if d.is_empty() || d == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(d) {
                    if v.get("id").is_some() {
                        return Ok(v);
                    }
                }
            }
        }
        bail!("no JSON-RPC response in SSE stream from {url}");
    }
    let v: Value = serde_json::from_str(&text).with_context(|| {
        format!(
            "invalid JSON from {url}: {}",
            text.chars().take(200).collect::<String>()
        )
    })?;
    Ok(v)
}

/// Live set of MCP connections owned by the session.
#[derive(Default)]
pub struct McpRegistry {
    pub servers: BTreeMap<String, ResolvedServer>,
    pub clients: BTreeMap<String, McpClient>,
    pub errors: BTreeMap<String, String>,
}

impl McpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve configuration and (re)connect all enabled servers.
    pub fn connect_all(&mut self, cwd: &Path, settings: &Settings, project_trusted: bool) {
        self.clients.clear();
        self.errors.clear();
        self.servers = resolve_servers(cwd, settings, project_trusted)
            .into_iter()
            .map(|s| (s.name.clone(), s))
            .collect();
        let names: Vec<String> = self.servers.keys().cloned().collect();
        // Connect all enabled servers at once so a slow one does not delay
        // the others or the TUI.
        let results: Vec<(String, Option<Result<McpClient>>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = names
                .iter()
                .filter_map(|name| {
                    let server = self.servers.get(name)?;
                    if !server.config.is_enabled() {
                        return None;
                    }
                    let name = name.clone();
                    let config = server.config.clone();
                    Some(scope.spawn(move || {
                        let res = McpClient::connect(&name, &config);
                        (name, Some(res))
                    }))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| (String::new(), None)))
                .collect()
        });
        for (name, result) in results {
            match result {
                Some(Ok(client)) => {
                    self.errors.remove(&name);
                    self.clients.insert(name, client);
                }
                Some(Err(e)) => {
                    self.errors.insert(name, format!("{e:#}"));
                }
                None => {}
            }
        }
    }

    pub fn connect_one(&mut self, name: &str) {
        let Some(server) = self.servers.get(name).cloned() else {
            self.errors
                .insert(name.to_string(), "unknown server".into());
            return;
        };
        if !server.config.is_enabled() {
            self.clients.remove(name);
            self.errors.remove(name);
            return;
        }
        if self.clients.contains_key(name) {
            if let Some(c) = self.clients.get_mut(name) {
                c.close();
            }
            self.clients.remove(name);
        }
        match McpClient::connect(name, &server.config) {
            Ok(client) => {
                self.errors.remove(name);
                self.clients.insert(name.to_string(), client);
            }
            Err(e) => {
                self.errors.insert(name.to_string(), format!("{e:#}"));
            }
        }
    }

    pub fn disconnect(&mut self, name: &str) {
        if let Some(mut c) = self.clients.remove(name) {
            c.close();
        }
    }

    pub fn set_enabled(&mut self, name: &str, settings: &mut Settings, enabled: bool) {
        settings.mcp_enabled.insert(name.to_string(), enabled);
        if let Some(s) = self.servers.get_mut(name) {
            s.config.enabled = Some(enabled);
        }
        if enabled {
            self.connect_one(name);
        } else {
            self.disconnect(name);
        }
    }

    pub fn set_exposure(&mut self, name: &str, exposure: &str) {
        if let Some(s) = self.servers.get_mut(name) {
            s.config.exposure = Some(exposure.to_string());
        }
    }

    /// Tool specs advertised to the model, honoring exposure modes.
    pub fn tool_specs(&self) -> Vec<ToolSpec> {
        let mut out = Vec::new();
        for (name, client) in &self.clients {
            let Some(server) = self.servers.get(name) else {
                continue;
            };
            let allowed: Option<&Vec<String>> = server.config.tool_exposure.as_ref();
            match server.config.exposure_mode() {
                "off" | "hidden" => {}
                "deferred" => {
                    let listing = client
                        .tools
                        .iter()
                        .map(|t| format!("- {}: {}", t.name, t.description))
                        .collect::<Vec<_>>()
                        .join("\n");
                    out.push(ToolSpec {
                        name: format!("mcp__{}__invoke", sanitize(name)),
                        description: format!(
                            "MCP server `{name}` tools (deferred exposure). Call with {{\"tool\": \"<name>\", \"arguments\": {{...}}}}.\nAvailable tools:\n{listing}"
                        ),
                        parameters: json!({
                            "type": "object",
                            "properties": {
                                "tool": {"type": "string"},
                                "arguments": {"type": "object"}
                            },
                            "required": ["tool"]
                        }),
                    });
                }
                _ => {
                    for tool in &client.tools {
                        if let Some(list) = allowed {
                            if !list.contains(&tool.name) {
                                continue;
                            }
                        }
                        out.push(ToolSpec {
                            name: format!("mcp__{}__{}", sanitize(name), sanitize(&tool.name)),
                            description: format!("[MCP {}] {}", name, tool.description),
                            parameters: if tool.input_schema.is_object() {
                                tool.input_schema.clone()
                            } else {
                                json!({"type": "object", "properties": {}})
                            },
                        });
                    }
                }
            }
        }
        out
    }

    /// Dispatch an `mcp__<server>__<tool>` call.
    pub fn call(&mut self, server: &str, tool: &str, args: &Value) -> Result<String> {
        let client = self
            .clients
            .get_mut(server)
            .ok_or_else(|| anyhow!("MCP server `{server}` is not connected"))?;
        if tool == "invoke"
            && self.servers.get(server).map(|s| s.config.exposure_mode()) == Some("deferred")
        {
            let inner = args
                .get("tool")
                .and_then(|t| t.as_str())
                .ok_or_else(|| anyhow!("missing `tool`"))?;
            let inner_args = args.get("arguments").cloned().unwrap_or(json!({}));
            return client.call_tool(inner, &inner_args);
        }
        // Tool names may have been sanitized; find the matching real name.
        let real = client
            .tools
            .iter()
            .find(|t| t.name == tool || sanitize(&t.name) == tool)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| tool.to_string());
        client.call_tool(&real, args)
    }

    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }
}

pub fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Parse `mcp__<server>__<tool>` into its parts.
pub fn parse_tool_name(name: &str) -> Option<(String, String)> {
    let rest = name.strip_prefix("mcp__")?;
    let (server, tool) = rest.split_once("__")?;
    Some((server.to_string(), tool.to_string()))
}
