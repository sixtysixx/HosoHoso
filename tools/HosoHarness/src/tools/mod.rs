//! Tool registry: schema advertised to the model and dispatch to implementations.

pub mod fs;
pub mod web;

use std::path::Path;

use serde_json::{Value, json};

use crate::mcp::{McpRegistry, parse_tool_name};
use crate::skills::Skill;
use crate::types::ToolSpec;
use web::WebContext;

pub struct ToolRuntime<'a> {
    pub cwd: &'a Path,
    pub skills: &'a [Skill],
    pub web: &'a WebContext,
    pub mcp: &'a mut McpRegistry,
}

#[derive(Debug, Clone)]
pub struct ToolOutcome {
    pub content: String,
    pub is_error: bool,
}

impl ToolOutcome {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
        }
    }
    pub fn err(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
        }
    }
}

fn schema(props: Value, required: Vec<&str>) -> Value {
    json!({
        "type": "object",
        "properties": props,
        "required": required
    })
}

/// Tool specs advertised to the model, including MCP tools.
pub fn specs(include_web: bool, has_skills: bool, mcp: &McpRegistry) -> Vec<ToolSpec> {
    let mut out = vec![
        ToolSpec {
            name: "read_file".into(),
            description: "Read a text file with line numbers. Use `offset`/`limit` for large files.".into(),
            parameters: schema(
                json!({
                    "path": {"type":"string","description":"File path (relative to the working directory, or absolute)"},
                    "offset": {"type":"integer","description":"1-based starting line"},
                    "limit": {"type":"integer","description":"Maximum number of lines (default 400)"}
                }),
                vec!["path"],
            ),
        },
        ToolSpec {
            name: "write_file".into(),
            description: "Create or overwrite a file with the given content. Parent directories are created.".into(),
            parameters: schema(
                json!({
                    "path": {"type":"string"},
                    "content": {"type":"string"}
                }),
                vec!["path", "content"],
            ),
        },
        ToolSpec {
            name: "edit_file".into(),
            description: "Replace an exact text occurrence in a file. Prefer this over write_file for edits. Fails when old_string is missing or ambiguous unless replace_all is true.".into(),
            parameters: schema(
                json!({
                    "path": {"type":"string"},
                    "old_string": {"type":"string"},
                    "new_string": {"type":"string"},
                    "replace_all": {"type":"boolean"}
                }),
                vec!["path", "old_string", "new_string"],
            ),
        },
        ToolSpec {
            name: "list_dir".into(),
            description: "List files and directories under a path.".into(),
            parameters: schema(
                json!({
                    "path": {"type":"string"},
                    "depth": {"type":"integer","description":"Recursion depth (1-4)"}
                }),
                vec![],
            ),
        },
        ToolSpec {
            name: "glob".into(),
            description: "Find files matching a glob pattern (`**`, `*`, `?`).".into(),
            parameters: schema(
                json!({
                    "pattern": {"type":"string"},
                    "path": {"type":"string","description":"Directory to search (default .)"}
                }),
                vec!["pattern"],
            ),
        },
        ToolSpec {
            name: "grep".into(),
            description: "Search file contents with a literal substring or regex-free pattern. Returns path:line: text.".into(),
            parameters: schema(
                json!({
                    "pattern": {"type":"string"},
                    "path": {"type":"string"},
                    "glob": {"type":"string"},
                    "ignore_case": {"type":"boolean"}
                }),
                vec!["pattern"],
            ),
        },
        ToolSpec {
            name: "bash".into(),
            description: "Run a shell command in the working directory (cmd /C on Windows, /bin/sh elsewhere). Returns stdout, stderr and exit code.".into(),
            parameters: schema(
                json!({
                    "command": {"type":"string"},
                    "timeout_ms": {"type":"integer"}
                }),
                vec!["command"],
            ),
        },
    ];
    if has_skills {
        out.push(ToolSpec {
            name: "load_skill".into(),
            description: "Load the full instructions of a skill by name.".into(),
            parameters: schema(json!({"name": {"type":"string"}}), vec!["name"]),
        });
    }
    if include_web {
        out.push(ToolSpec {
            name: "web_search".into(),
            description: "Search the web. Uses the free TinyFish provider, with Parallel as fallback, when their API keys are configured.".into(),
            parameters: schema(
                json!({
                    "query": {"type":"string"},
                    "max_results": {"type":"integer"},
                    "recency_minutes": {"type":"integer","description":"Only return results newer than this many minutes"}
                }),
                vec!["query"],
            ),
        });
        out.push(ToolSpec {
            name: "fetch_url".into(),
            description: "Fetch a URL and return its content as markdown/text.".into(),
            parameters: schema(json!({"url": {"type":"string"}}), vec!["url"]),
        });
    }
    out.extend(mcp.tool_specs());
    out
}

pub fn dispatch(name: &str, args: &Value, rt: &mut ToolRuntime) -> ToolOutcome {
    let result = match name {
        "read_file" => fs::read_file(rt.cwd, args),
        "write_file" => fs::write_file(rt.cwd, args),
        "edit_file" => fs::edit_file(rt.cwd, args),
        "list_dir" => fs::list_dir(rt.cwd, args),
        "glob" => fs::glob(rt.cwd, args),
        "grep" => fs::grep(rt.cwd, args),
        "bash" => fs::bash(rt.cwd, args),
        "web_search" => {
            let q = match fs::arg_str(args, "query") {
                Ok(q) => q,
                Err(e) => return ToolOutcome::err(format!("{e:#}")),
            };
            let max = args
                .get("max_results")
                .and_then(|v| v.as_u64())
                .unwrap_or(rt.web.cfg.max_results as u64) as u32;
            let recency = args
                .get("recency_minutes")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            rt.web.search(&q, max, recency).map(|results| {
                let mut s = format!("{} result(s) for `{q}`\n\n", results.len());
                for r in &results {
                    s.push_str(&r.render());
                    s.push('\n');
                }
                s
            })
        }
        "fetch_url" => fs::arg_str(args, "url").and_then(|u| rt.web.fetch(&u)),
        "load_skill" => {
            let name = match fs::arg_str(args, "name") {
                Ok(n) => n,
                Err(e) => return ToolOutcome::err(format!("{e:#}")),
            };
            match rt.skills.iter().find(|s| s.name == name) {
                Some(skill) => skill.load_body().map(|b| {
                    format!(
                        "# Skill: {}\n\n{}\n\n(skill directory: {})",
                        skill.name,
                        b,
                        skill.dir.display()
                    )
                }),
                None => Err(anyhow::anyhow!(
                    "unknown skill `{name}` (available: {})",
                    rt.skills
                        .iter()
                        .map(|s| s.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            }
        }
        other => {
            if let Some((server, tool)) = parse_tool_name(other) {
                rt.mcp.call(&server, &tool, args)
            } else {
                Err(anyhow::anyhow!("unknown tool `{other}`"))
            }
        }
    };
    match result {
        Ok(content) => ToolOutcome::ok(content),
        Err(e) => ToolOutcome::err(format!("{e:#}")),
    }
}
