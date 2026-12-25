//! Extensions and hooks.
//!
//! An extension is a directory with an `extension.toml` manifest:
//!
//! ```toml
//! name = "guardrail"
//! description = "Blocks writes outside src/"
//! version = "0.1.0"
//!
//! [hooks]
//! on_user_prompt = "hooks/check.sh"
//! on_tool_call = "hooks/guard.sh"
//! on_tool_result = "hooks/audit.sh"
//! on_agent_end = "hooks/notify.sh"
//!
//! [[commands]]
//! name = "audit"
//! description = "Audit the diff"
//! prompt = "Review `git diff` and list risks."
//! ```
//!
//! Hooks are shell commands that receive a JSON payload on stdin and
//! `HOSO_HOOK`, `HOSO_CWD`, `HOSO_SESSION_ID`, `HOSO_EXT_DIR` in the
//! environment. A non-zero exit from `on_tool_call` vetoes the tool call; its
//! stdout/stderr become the denial reason returned to the model.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::Settings;
use crate::paths;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    SessionStart,
    SessionEnd,
    UserPrompt,
    ToolCall,
    ToolResult,
    AgentEnd,
    FileChange,
    Reload,
}

impl HookEvent {
    pub fn parse(s: &str) -> Option<Self> {
        Some(
            match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                "session_start" => HookEvent::SessionStart,
                "session_end" => HookEvent::SessionEnd,
                "user_prompt" => HookEvent::UserPrompt,
                "tool_call" | "pre_tool" => HookEvent::ToolCall,
                "tool_result" | "post_tool" => HookEvent::ToolResult,
                "agent_end" | "agent_stop" => HookEvent::AgentEnd,
                "file_change" => HookEvent::FileChange,
                "reload" => HookEvent::Reload,
                _ => return None,
            },
        )
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            HookEvent::SessionStart => "on_session_start",
            HookEvent::SessionEnd => "on_session_end",
            HookEvent::UserPrompt => "on_user_prompt",
            HookEvent::ToolCall => "on_tool_call",
            HookEvent::ToolResult => "on_tool_result",
            HookEvent::AgentEnd => "on_agent_end",
            HookEvent::FileChange => "on_file_change",
            HookEvent::Reload => "on_reload",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct ManifestCommand {
    name: String,
    #[serde(default)]
    description: Option<String>,
    prompt: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
struct Manifest {
    name: Option<String>,
    description: Option<String>,
    version: Option<String>,
    hooks: BTreeMap<String, String>,
    commands: Vec<ManifestCommand>,
}

#[derive(Debug, Clone)]
pub struct Extension {
    pub name: String,
    pub description: String,
    pub version: Option<String>,
    pub dir: PathBuf,
    /// event name (snake_case, e.g. `on_tool_call`) -> hook command
    pub hooks: BTreeMap<String, String>,
    pub commands: Vec<CommandTemplate>,
    pub enabled: bool,
}

#[derive(Debug, Clone)]
pub struct CommandTemplate {
    pub name: String,
    pub description: String,
    pub prompt: String,
    /// `None` for built-in templates.
    pub extension: Option<String>,
}

impl Extension {
    pub fn hook(&self, event: HookEvent) -> Option<&String> {
        self.hooks.get(event.as_str())
    }
}

fn load_extension(dir: &Path, settings: &Settings) -> Option<Extension> {
    let manifest_path = dir.join("extension.toml");
    let raw = std::fs::read_to_string(&manifest_path).ok()?;
    let manifest: Manifest = toml::from_str(&raw).ok()?;
    let name = manifest
        .name
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            dir.file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
        })?;
    let enabled = settings
        .extensions_enabled
        .get(&name)
        .copied()
        .unwrap_or(true);
    let commands = manifest
        .commands
        .iter()
        .map(|c| CommandTemplate {
            name: c.name.clone(),
            description: c.description.clone().unwrap_or_default(),
            prompt: c.prompt.clone(),
            extension: Some(name.clone()),
        })
        .collect();
    Some(Extension {
        name,
        description: manifest.description.unwrap_or_default(),
        version: manifest.version,
        dir: dir.to_path_buf(),
        hooks: manifest.hooks,
        commands,
        enabled,
    })
}

/// Discover extensions from the user dir and (when trusted) the project dir.
pub fn discover(cwd: &Path, settings: &Settings, project_trusted: bool) -> Vec<Extension> {
    let mut dirs: Vec<PathBuf> = vec![paths::extensions_dir()];
    if project_trusted {
        dirs.push(paths::project_paths(cwd).extensions);
    }
    let mut out: Vec<Extension> = Vec::new();
    for root in dirs {
        let rd = match std::fs::read_dir(&root) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for e in entries {
            if e.is_dir() {
                if let Some(ext) = load_extension(&e, settings) {
                    if let Some(existing) = out.iter_mut().find(|x| x.name == ext.name) {
                        *existing = ext;
                    } else {
                        out.push(ext);
                    }
                }
            }
        }
    }
    out
}

/// User prompt templates: `~/.hosoharness/templates/<name>.md`.
pub fn discover_templates(cwd: &Path, project_trusted: bool) -> Vec<CommandTemplate> {
    let mut dirs: Vec<PathBuf> = vec![paths::home().join("templates")];
    if project_trusted {
        dirs.push(paths::project_paths(cwd).base.join("templates"));
    }
    let mut out = Vec::new();
    for d in dirs {
        let rd = match std::fs::read_dir(&d) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        files.sort();
        for f in files {
            if f.extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            let raw = match std::fs::read_to_string(&f) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let (fields, body) = crate::frontmatter::parse(&raw);
            let name = fields
                .get("name")
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    f.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("template")
                        .to_string()
                });
            out.push(CommandTemplate {
                name,
                description: fields
                    .get("description")
                    .cloned()
                    .unwrap_or_else(|| "Prompt template".into()),
                prompt: body.trim().to_string(),
                extension: None,
            });
        }
    }
    out
}

/// Expand `$ARGUMENTS`, `$1`..`$9` placeholders in a template prompt.
pub fn expand_template(prompt: &str, args: &str) -> String {
    let words: Vec<&str> = args.split_whitespace().collect();
    let mut out = prompt.replace("$ARGUMENTS", args).replace("{{args}}", args);
    for (i, w) in words.iter().enumerate().take(9) {
        out = out.replace(&format!("${}", i + 1), w);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookOutcome {
    pub hook: String,
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
}

impl HookOutcome {
    pub fn message(&self) -> String {
        let mut s = String::new();
        if !self.stdout.trim().is_empty() {
            s.push_str(self.stdout.trim());
        }
        if !self.stderr.trim().is_empty() {
            if !s.is_empty() {
                s.push('\n');
            }
            s.push_str(self.stderr.trim());
        }
        s
    }
}

fn shell_command(line: &str) -> Command {
    if cfg!(windows) {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".into());
        let mut c = Command::new(comspec);
        c.arg("/C").arg(line);
        c
    } else {
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(line);
        c
    }
}

/// Resolve the hook command: a path relative to the extension directory runs
/// that file directly (through the shell), anything else runs as a shell line.
fn resolve_hook_line(ext_dir: &Path, hook: &str) -> String {
    let candidate = ext_dir.join(hook);
    if candidate.is_file() {
        let p = candidate.to_string_lossy().replace('\\', "/");
        if cfg!(windows) {
            format!("\"{p}\"")
        } else {
            format!("sh \"{p}\"")
        }
    } else {
        hook.to_string()
    }
}

/// Run one extension hook with a JSON payload on stdin.
pub fn run_hook(
    ext: &Extension,
    event: HookEvent,
    payload: &serde_json::Value,
    cwd: &Path,
) -> Option<HookOutcome> {
    if !ext.enabled {
        return None;
    }
    let hook = ext.hook(event)?;
    let line = resolve_hook_line(&ext.dir, hook);
    let mut cmd = shell_command(&line);
    cmd.current_dir(cwd)
        .env("HOSO_HOOK", event.as_str())
        .env("HOSO_CWD", cwd)
        .env("HOSO_EXT_DIR", &ext.dir)
        .env(
            "HOSO_SESSION_ID",
            std::env::var("HOSO_SESSION_ID").unwrap_or_default(),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Some(HookOutcome {
                hook: format!("{}:{}", ext.name, event.as_str()),
                ok: false,
                exit_code: None,
                stdout: String::new(),
                stderr: format!("failed to spawn hook: {e}"),
                timed_out: false,
            });
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(
            serde_json::to_string(payload)
                .unwrap_or_default()
                .as_bytes(),
        );
        let _ = stdin.flush();
    }
    let timeout = Duration::from_millis(
        std::env::var("HOSO_HOOK_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15_000),
    );
    let start = Instant::now();
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if start.elapsed() > timeout {
                    timed_out = true;
                    let _ = child.kill();
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => break,
        }
    }
    let output = child.wait_with_output().ok();
    let (code, stdout, stderr) = match output {
        Some(o) => (
            o.status.code(),
            String::from_utf8_lossy(&o.stdout).to_string(),
            String::from_utf8_lossy(&o.stderr).to_string(),
        ),
        None => (None, String::new(), String::new()),
    };
    Some(HookOutcome {
        hook: format!("{}:{}", ext.name, event.as_str()),
        ok: code == Some(0) && !timed_out,
        exit_code: code,
        stdout,
        stderr,
        timed_out,
    })
}

/// Run `event` across all enabled extensions, collecting outcomes.
pub fn run_hooks(
    extensions: &[Extension],
    event: HookEvent,
    payload: &serde_json::Value,
    cwd: &Path,
) -> Vec<HookOutcome> {
    extensions
        .iter()
        .filter_map(|e| run_hook(e, event, payload, cwd))
        .collect()
}

/// Create a starter extension directory so users have a working example.
pub fn scaffold(name: &str) -> Result<PathBuf> {
    let dir = paths::extensions_dir().join(name);
    std::fs::create_dir_all(dir.join("hooks"))?;
    let manifest = format!(
        "name = \"{name}\"\ndescription = \"Describe what this extension does\"\nversion = \"0.1.0\"\n\n[hooks]\n# on_user_prompt = \"hooks/prompt.sh\"\n# on_tool_call = \"hooks/guard.sh\"\n# on_agent_end = \"hooks/notify.sh\"\n"
    );
    std::fs::write(dir.join("extension.toml"), manifest).context("writing extension.toml")?;
    Ok(dir)
}
