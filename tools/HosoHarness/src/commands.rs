//! Slash command registry, parsing and completion.
//!
//! Commands are introduced by the configured slash prefix (default `/`, e.g.
//! set `"slash_prefix": "|"` in settings to use `|new`).

use crate::config::Settings;

#[derive(Debug, Clone, Copy)]
pub struct CommandDef {
    pub name: &'static str,
    pub group: &'static str,
    pub args: &'static str,
    pub description: &'static str,
}

pub const GROUPS: &[&str] = &[
    "Sessions and context",
    "Export and share",
    "Runtime and project",
    "Models and settings",
    "Snapshots",
];

/// The built-in command set.
pub const COMMANDS: &[CommandDef] = &[
    // Sessions and context
    CommandDef {
        name: "new",
        group: "Sessions and context",
        args: "",
        description: "Start a new session",
    },
    CommandDef {
        name: "resume",
        group: "Sessions and context",
        args: "",
        description: "Resume another session",
    },
    CommandDef {
        name: "name",
        group: "Sessions and context",
        args: "[name]",
        description: "Set the session display name, or show the current name when omitted",
    },
    CommandDef {
        name: "session",
        group: "Sessions and context",
        args: "",
        description: "Show current session information and statistics",
    },
    CommandDef {
        name: "tree",
        group: "Sessions and context",
        args: "",
        description: "Navigate the session tree",
    },
    CommandDef {
        name: "fork",
        group: "Sessions and context",
        args: "",
        description: "Create a new session from an earlier user message",
    },
    CommandDef {
        name: "clone",
        group: "Sessions and context",
        args: "",
        description: "Duplicate the current session at its current position",
    },
    CommandDef {
        name: "compact",
        group: "Sessions and context",
        args: "[instructions]",
        description: "Compact the current context, optionally with custom instructions",
    },
    CommandDef {
        name: "import",
        group: "Sessions and context",
        args: "<path>",
        description: "Import a JSONL session, preserving its ID and working directory",
    },
    CommandDef {
        name: "undo",
        group: "Snapshots",
        args: "",
        description: "Stage the previous message rollback and restore affected files",
    },
    CommandDef {
        name: "redo",
        group: "Snapshots",
        args: "",
        description: "Cancel the staged rollback and restore the conversation and files",
    },
    // Export and share
    CommandDef {
        name: "copy",
        group: "Export and share",
        args: "",
        description: "Copy the last assistant message",
    },
    CommandDef {
        name: "export",
        group: "Export and share",
        args: "[path]",
        description: "Export the session as HTML or JSONL",
    },
    CommandDef {
        name: "share",
        group: "Export and share",
        args: "",
        description: "Upload the session and return a viewer link",
    },
    // Runtime and project
    CommandDef {
        name: "trust",
        group: "Runtime and project",
        args: "",
        description: "Save a project trust decision for future HosoHarness processes",
    },
    CommandDef {
        name: "mcp",
        group: "Runtime and project",
        args: "[subcommand]",
        description: "Manage MCP servers: sign in, reconnect, enable or disable, and change exposure",
    },
    CommandDef {
        name: "reload",
        group: "Runtime and project",
        args: "",
        description: "Reload keybindings, extensions, skills, templates, themes, and context files",
    },
    CommandDef {
        name: "hotkeys",
        group: "Runtime and project",
        args: "",
        description: "Show active keyboard shortcuts",
    },
    CommandDef {
        name: "changelog",
        group: "Runtime and project",
        args: "",
        description: "Show changelog entries",
    },
    CommandDef {
        name: "quit",
        group: "Runtime and project",
        args: "",
        description: "Quit HosoHarness",
    },
    // Models and settings
    CommandDef {
        name: "settings",
        group: "Models and settings",
        args: "",
        description: "Open settings",
    },
    CommandDef {
        name: "model",
        group: "Models and settings",
        args: "[provider/model]",
        description: "Select a model",
    },
    CommandDef {
        name: "thinking",
        group: "Models and settings",
        args: "[level]",
        description: "Set the thinking level",
    },
    CommandDef {
        name: "scoped-models",
        group: "Models and settings",
        args: "",
        description: "Configure the models used by interactive cycling",
    },
    CommandDef {
        name: "login",
        group: "Models and settings",
        args: "[provider]",
        description: "Add provider authentication",
    },
    CommandDef {
        name: "logout",
        group: "Models and settings",
        args: "",
        description: "Remove provider authentication",
    },
];

pub fn find(name: &str) -> Option<&'static CommandDef> {
    COMMANDS.iter().find(|c| c.name == name)
}

#[derive(Debug, Clone)]
pub struct ParsedCommand {
    pub name: String,
    pub args: String,
    /// For `/skill:<name>` invocations.
    pub skill: Option<String>,
}

/// Parse a composer line as a slash command with the configured prefix.
pub fn parse(input: &str, prefix: &str) -> Option<ParsedCommand> {
    let trimmed = input.trim_start();
    let rest = trimmed.strip_prefix(prefix)?;
    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
        return None;
    }
    let (name, args) = match rest.find(char::is_whitespace) {
        Some(i) => (&rest[..i], rest[i..].trim()),
        None => (rest, ""),
    };
    if let Some(skill) = name.strip_prefix("skill:") {
        if !skill.is_empty() {
            return Some(ParsedCommand {
                name: "skill".into(),
                args: format!("{skill} {args}").trim().to_string(),
                skill: Some(skill.to_string()),
            });
        }
    }
    if find(name).is_some() {
        return Some(ParsedCommand {
            name: name.to_string(),
            args: args.to_string(),
            skill: None,
        });
    }
    None
}

/// Completion candidates for the current composer input.
/// Returns `(insert_text, description)` pairs.
pub fn complete(
    input: &str,
    prefix: &str,
    templates: &[crate::extensions::CommandTemplate],
) -> Vec<(String, String)> {
    let trimmed = input.trim_start();
    let Some(rest) = trimmed.strip_prefix(prefix) else {
        return Vec::new();
    };
    if rest.contains(char::is_whitespace) {
        return Vec::new();
    }
    let needle = rest.to_lowercase();
    let mut out: Vec<(String, String)> = Vec::new();
    for c in COMMANDS {
        if c.name.starts_with(&needle) {
            let insert = if c.args.is_empty() {
                format!("{prefix}{} ", c.name)
            } else {
                format!("{prefix}{} ", c.name)
            };
            out.push((
                insert,
                format!("{} — {}", c.args, c.description)
                    .trim_start_matches(" — ")
                    .to_string(),
            ));
        }
    }
    for t in templates {
        if t.name.to_lowercase().starts_with(&needle) {
            out.push((format!("{prefix}{} ", t.name), t.description.clone()));
        }
    }
    for extra in ["help", "skill:"] {
        if extra.starts_with(&needle)
            && !out
                .iter()
                .any(|(i, _)| i.starts_with(&format!("{prefix}{extra}")))
        {
            out.push((
                format!("{prefix}{extra}"),
                if extra == "help" {
                    "List all commands"
                } else {
                    "Load a skill by name"
                }
                .to_string(),
            ));
        }
    }
    out
}

/// Render the full command reference, grouped like the docs.
pub fn help_text(prefix: &str, templates: &[crate::extensions::CommandTemplate]) -> String {
    let mut out = String::new();
    out.push_str(&format!("Commands (prefix `{prefix}`)\n"));
    for group in GROUPS {
        out.push_str(&format!("\n{group}\n"));
        for c in COMMANDS.iter().filter(|c| c.group == *group) {
            let usage = if c.args.is_empty() {
                format!("{prefix}{}", c.name)
            } else {
                format!("{prefix}{} {}", c.name, c.args)
            };
            out.push_str(&format!("  {usage:<28} {}\n", c.description));
        }
    }
    if !templates.is_empty() {
        out.push_str("\nTemplates and extension commands\n");
        for t in templates {
            out.push_str(&format!("  {prefix}{:<28} {}\n", t.name, t.description));
        }
    }
    out.push_str(&format!(
        "\n  {prefix}skill:<name> [args]         Force-load a skill\n"
    ));
    out
}

/// Grouped command list for the palette overlay: (group, usage, description).
pub fn palette(
    prefix: &str,
    templates: &[crate::extensions::CommandTemplate],
) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for group in GROUPS {
        for c in COMMANDS.iter().filter(|c| c.group == *group) {
            let usage = if c.args.is_empty() {
                format!("{prefix}{}", c.name)
            } else {
                format!("{prefix}{} {}", c.name, c.args)
            };
            out.push((group.to_string(), usage, c.description.to_string()));
        }
    }
    for t in templates {
        out.push((
            "Templates".into(),
            format!("{prefix}{}", t.name),
            t.description.clone(),
        ));
    }
    out
}

/// Effective prefix for a settings object.
pub fn prefix_of(settings: &Settings) -> String {
    settings.prefix()
}

/// Parse `/mcp` arguments into a subcommand.
#[derive(Debug, Clone, PartialEq)]
pub enum McpAction {
    List,
    AddStdio {
        name: String,
        command: String,
        args: Vec<String>,
    },
    AddHttp {
        name: String,
        url: String,
    },
    Remove {
        name: String,
    },
    Enable {
        name: String,
        enabled: bool,
    },
    Reconnect {
        name: Option<String>,
    },
    Exposure {
        name: String,
        exposure: String,
    },
    SignIn {
        name: String,
    },
}

pub fn parse_mcp_args(args: &str) -> McpAction {
    let parts: Vec<&str> = args.split_whitespace().collect();
    match parts.first().copied() {
        None | Some("list") | Some("ls") => McpAction::List,
        Some("reconnect") => McpAction::Reconnect {
            name: parts.get(1).map(|s| s.to_string()),
        },
        Some("enable") => McpAction::Enable {
            name: parts.get(1).unwrap_or(&"").to_string(),
            enabled: true,
        },
        Some("disable") => McpAction::Enable {
            name: parts.get(1).unwrap_or(&"").to_string(),
            enabled: false,
        },
        Some("exposure") => McpAction::Exposure {
            name: parts.get(1).unwrap_or(&"").to_string(),
            exposure: parts.get(2).unwrap_or(&"direct").to_string(),
        },
        Some("signin") | Some("login") | Some("auth") => McpAction::SignIn {
            name: parts.get(1).unwrap_or(&"").to_string(),
        },
        Some("remove") | Some("rm") | Some("delete") => McpAction::Remove {
            name: parts.get(1).unwrap_or(&"").to_string(),
        },
        Some("add") => {
            let rest = args.trim_start_matches("add").trim();
            if let Some((name, tail)) = rest.split_once(char::is_whitespace) {
                let tail = tail.trim();
                if let Some(url) = tail.strip_prefix("--url").map(|s| s.trim().to_string()) {
                    McpAction::AddHttp {
                        name: name.to_string(),
                        url,
                    }
                } else if let Some(cmd) = tail.strip_prefix("--") {
                    let mut words = shell_words::split(cmd).unwrap_or_default();
                    if words.is_empty() {
                        McpAction::List
                    } else {
                        let command = words.remove(0);
                        McpAction::AddStdio {
                            name: name.to_string(),
                            command,
                            args: words,
                        }
                    }
                } else {
                    let mut words = shell_words::split(tail).unwrap_or_default();
                    if words.is_empty() {
                        McpAction::List
                    } else {
                        let command = words.remove(0);
                        McpAction::AddStdio {
                            name: name.to_string(),
                            command,
                            args: words,
                        }
                    }
                }
            } else {
                McpAction::List
            }
        }
        _ => McpAction::List,
    }
}
