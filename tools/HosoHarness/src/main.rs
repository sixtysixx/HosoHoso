//! HosoHarness CLI entry point.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use hosoharness::app::{App, Item};
use hosoharness::config::Settings;

#[derive(Parser, Debug)]
#[command(
    name = "hh",
    bin_name = "hh",
    version,
    about = "HosoHarness (細) — terminal coding agent harness",
    long_about = "HosoHarness is a Rust coding-agent harness: OpenAI/Anthropic providers with auto-discovery, MCP servers, skills, themes, extensions/hooks, keybindings, tree-structured sessions, snapshots (/undo, /redo) and bitmap-frame compaction."
)]
struct Cli {
    /// Prompt text. Without --print the TUI opens with the prompt prefilled.
    prompt: Vec<String>,
    /// Non-interactive: run the prompt and print the answer, then exit.
    #[arg(short, long)]
    print: bool,
    /// Model as provider/model (overrides settings for this run).
    #[arg(short, long)]
    model: Option<String>,
    /// Theme name (`hoso`, `hoso-light`, `dark`, `light`, `system`, `light/dark`, or custom).
    #[arg(long, alias = "use-theme")]
    theme: Option<String>,
    /// Working directory (defaults to the current directory).
    #[arg(long)]
    cwd: Option<PathBuf>,
    /// Slash command prefix for this run (e.g. `/` or `|`).
    #[arg(long)]
    prefix: Option<String>,
    /// Resume the most recent session for the working directory.
    #[arg(short = 'c', long)]
    r#continue: bool,
    /// Resume a specific session JSONL file.
    #[arg(long)]
    session: Option<PathBuf>,
    /// Disable filesystem snapshots for this run.
    #[arg(long)]
    no_snapshots: bool,
    /// Disable snapcompact bitmap-frame compaction for this run.
    #[arg(long)]
    no_snapcompact: bool,
    /// Disable provider/model auto-discovery for this run.
    #[arg(long)]
    no_discovery: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Manage MCP servers from the command line.
    Mcp {
        #[command(subcommand)]
        action: McpCommand,
    },
    /// Inspect sessions.
    Session {
        #[command(subcommand)]
        action: SessionCommand,
    },
    /// Import an oh-my-pi agent workspace (.omp/agent): providers, API keys,
    /// MCP servers, skills, settings and sessions.
    ImportOmp {
        /// omp agent directory (defaults to ~/.omp/agent).
        path: Option<PathBuf>,
        /// Skip importing sessions.
        #[arg(long)]
        no_sessions: bool,
    },
    /// Import a Pi agent workspace (~/.pi/agent): providers, MCP, skills, settings and sessions.
    ImportPi {
        /// Pi agent directory (defaults to ~/.pi/agent).
        path: Option<PathBuf>,
        /// Skip importing sessions.
        #[arg(long)]
        no_sessions: bool,
    },
    /// Import opencode sessions and config from its data directory (~/.local/share/opencode).
    ImportOpencode {
        /// opencode data directory or opencode.db (defaults to ~/.local/share/opencode).
        path: Option<PathBuf>,
        /// Skip importing sessions.
        #[arg(long)]
        no_sessions: bool,
    },
    /// Import Claude Code sessions and skills (~/.claude).
    ImportClaude {
        /// Claude data directory, projects directory, or a session JSONL (defaults to ~/.claude/projects).
        path: Option<PathBuf>,
        /// Skip importing sessions.
        #[arg(long)]
        no_sessions: bool,
    },
    /// Import Codex CLI sessions (~/.codex/sessions).
    ImportCodex {
        /// Codex home, sessions directory, or a rollout JSONL (defaults to ~/.codex).
        path: Option<PathBuf>,
        /// Skip importing sessions.
        #[arg(long)]
        no_sessions: bool,
    },
    /// List themes, skills, extensions and discovered models.
    List,
}

#[derive(Subcommand, Debug)]
enum McpCommand {
    List,
    /// Add a stdio server: hoso mcp add <name> -- <command> [args...]
    Add {
        name: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// Add a streamable HTTP server.
    AddHttp {
        name: String,
        url: String,
    },
    Remove {
        name: String,
    },
    Enable {
        name: String,
    },
    Disable {
        name: String,
    },
}

#[derive(Subcommand, Debug)]
enum SessionCommand {
    List,
    Show { path: PathBuf },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if let Some(cmd) = &cli.command {
        return run_subcommand(cmd, &cli);
    }

    let cwd = match &cli.cwd {
        Some(p) => hosoharness::paths::canonicalize_dir(p),
        None => hosoharness::paths::canonicalize_dir(&std::env::current_dir()?),
    };

    let mut settings = Settings::load();
    if let Some(m) = &cli.model {
        settings.model = Some(m.clone());
    }
    if let Some(t) = &cli.theme {
        settings.theme = t.clone();
    }
    if let Some(p) = &cli.prefix {
        settings.slash_prefix = p.clone();
    }
    if cli.no_snapshots {
        settings.snapshots = false;
    }
    if cli.no_snapcompact {
        settings.snapcompact = false;
    }
    if cli.no_discovery {
        settings.auto_discovery = false;
    }

    let mut app = App::new(cwd.clone(), settings)?;

    if let Some(path) = &cli.session {
        let s = hosoharness::session::Session::load(path)?;
        app.load_session(s)?;
        app.notice(format!("Resumed {}", path.display()));
    } else if cli.r#continue {
        if let Some(first) = hosoharness::session::list_sessions(&cwd).into_iter().next() {
            match hosoharness::session::Session::load(&first.path) {
                Ok(s) => {
                    let name = first.name.clone().unwrap_or_else(|| first.id.clone());
                    app.load_session(s)?;
                    app.notice(format!("Resumed session {name}."));
                }
                Err(e) => app.error(format!("could not resume: {e:#}")),
            }
        } else {
            app.notice("No previous session found for this directory.");
        }
    }

    let prompt = cli.prompt.join(" ").trim().to_string();

    if cli.print {
        if prompt.is_empty() {
            eprintln!("--print requires a prompt");
            std::process::exit(2);
        }
        app.composer = prompt;
        app.cursor = app.composer.chars().count();
        if app.execute_line(&app.composer.clone()) {
            // A command was executed in print mode; print its notices.
            print_items(&app);
            return Ok(());
        }
        app.submit();
        while app.running {
            app.poll_worker();
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        app.poll_worker();
        print_items(&app);
        return Ok(());
    }

    if !prompt.is_empty() {
        app.composer = prompt;
        app.cursor = app.composer.chars().count();
    }

    hosoharness::tui::run(&mut app)
}

fn print_items(app: &App) {
    use hosoharness::app::{Item, Overlay};
    if let Some(Overlay::Text { body, .. }) = &app.overlay {
        println!("{body}");
        return;
    }
    for item in &app.items {
        match item {
            Item::User { text, .. } => println!("❯ {text}"),
            Item::Assistant { text, .. } => println!("{text}"),
            Item::Tool {
                name, output, ok, ..
            } => {
                if let Some(o) = output {
                    let status = if *ok { "ok" } else { "error" };
                    let first = o.lines().take(3).collect::<Vec<_>>().join("\n  ");
                    eprintln!("[tool {name} · {status}]\n  {first}");
                }
            }
            Item::Notice { text, error } => {
                if *error {
                    eprintln!("error: {text}")
                } else {
                    eprintln!("{text}")
                }
            }
        }
    }
}

fn run_subcommand(cmd: &Command, cli: &Cli) -> Result<()> {
    use hosoharness::{config::Settings, mcp, paths, provider};
    let settings = Settings::load();
    let cwd = cli.cwd.clone().unwrap_or(std::env::current_dir()?);
    match cmd {
        Command::Mcp { action } => match action {
            McpCommand::List => {
                let auth = hosoharness::config::AuthStore::load();
                let reg = provider::Registry::build(&settings, &auth, false);
                let trusted = hosoharness::config::TrustStore::load().is_trusted(&cwd);
                let servers = mcp::resolve_servers(&cwd, &settings, trusted);
                if servers.is_empty() {
                    println!(
                        "No MCP servers configured ({})",
                        paths::mcp_path().display()
                    );
                }
                for s in servers {
                    let transport = s
                        .config
                        .url
                        .clone()
                        .or_else(|| s.config.command.clone())
                        .unwrap_or_default();
                    println!(
                        "{:<16} {:<8} {:<9} exposure={:<9} {}",
                        s.name,
                        s.origin,
                        if s.config.is_enabled() {
                            "enabled"
                        } else {
                            "disabled"
                        },
                        s.config.exposure_mode(),
                        transport
                    );
                }
                let _ = reg;
            }
            McpCommand::Add { name, command } => {
                let mut words: Vec<String> = Vec::new();
                let mut rest = command.clone();
                if rest.first().map(|s| s == "--").unwrap_or(false) {
                    rest.remove(0);
                }
                words.extend(rest);
                let (cmd, args) = match words.split_first() {
                    Some((c, a)) => (Some(c.clone()), a.to_vec()),
                    None => (None, Vec::new()),
                };
                let Some(cmd) = cmd else {
                    eprintln!("usage: hh mcp add <name> -- <command> [args...]");
                    std::process::exit(2);
                };
                let cfg = mcp::McpServerConfig {
                    command: Some(cmd),
                    args,
                    enabled: Some(true),
                    exposure: Some("direct".into()),
                    ..Default::default()
                };
                mcp::upsert_user_server(name, cfg)?;
                println!(
                    "Added MCP server `{name}` to {}",
                    paths::mcp_path().display()
                );
            }
            McpCommand::AddHttp { name, url } => {
                let cfg = mcp::McpServerConfig {
                    url: Some(url.clone()),
                    enabled: Some(true),
                    exposure: Some("direct".into()),
                    ..Default::default()
                };
                mcp::upsert_user_server(name, cfg)?;
                println!("Added MCP server `{name}` ({url})");
            }
            McpCommand::Remove { name } => {
                let removed = mcp::remove_user_server(name)?;
                println!(
                    "{}",
                    if removed {
                        "Removed"
                    } else {
                        "No such server:"
                    }
                );
                println!("{name}");
            }
            McpCommand::Enable { name } => set_enabled(name, true)?,
            McpCommand::Disable { name } => set_enabled(name, false)?,
        },
        Command::Session { action } => match action {
            SessionCommand::List => {
                let sessions = hosoharness::session::list_sessions(&cwd);
                if sessions.is_empty() {
                    println!("No sessions for {}", cwd.display());
                }
                for s in sessions {
                    println!(
                        "{}  {}  {} msgs  {}",
                        &s.id[..8.min(s.id.len())],
                        s.name.unwrap_or_else(|| "(unnamed)".into()),
                        s.messages,
                        s.path.display()
                    );
                }
            }
            SessionCommand::Show { path } => {
                let s = hosoharness::session::Session::load(path)?;
                println!("{}", s.stats().render());
                println!("\nTree:\n{}", s.render_tree());
                println!("Active branch:");
                for e in s.active_chain() {
                    println!("  {} {}", e.id, e.preview());
                }
            }
        },
        Command::ImportOmp { path, no_sessions } => {
            let src = match path
                .clone()
                .or_else(hosoharness::omp_import::default_source)
            {
                Some(p) => p,
                None => {
                    eprintln!(
                        "could not determine the omp agent directory; pass a path explicitly"
                    );
                    std::process::exit(2);
                }
            };
            let opts = hosoharness::omp_import::ImportOptions {
                sessions: !*no_sessions,
            };
            let report = hosoharness::omp_import::import_agent_dir_with(&src, opts)?;
            print!("{}", report.render());
        }
        Command::ImportPi { path, no_sessions } => {
            let src = match path
                .clone()
                .or_else(hosoharness::omp_import::default_pi_source)
            {
                Some(p) => p,
                None => {
                    eprintln!("could not determine the Pi agent directory; pass a path explicitly");
                    std::process::exit(2);
                }
            };
            let opts = hosoharness::omp_import::ImportOptions {
                sessions: !*no_sessions,
            };
            let report = hosoharness::omp_import::import_pi_agent_dir_with(&src, opts)?;
            print!("{}", report.render());
        }
        Command::ImportOpencode { path, no_sessions } => {
            let src = match path
                .clone()
                .or_else(hosoharness::opencode_import::default_source)
            {
                Some(p) => p,
                None => {
                    eprintln!(
                        "could not determine the opencode data directory; pass a path explicitly"
                    );
                    std::process::exit(2);
                }
            };
            let opts = hosoharness::opencode_import::OpencodeOptions {
                sessions: !*no_sessions,
            };
            let report = hosoharness::opencode_import::import_opencode_dir_with(&src, opts, None)?;
            print!("{}", report.render());
        }
        Command::ImportClaude { path, no_sessions } => {
            let src = match path
                .clone()
                .or_else(hosoharness::claude_import::default_source)
            {
                Some(p) => p,
                None => {
                    eprintln!(
                        "could not determine the Claude Code directory; pass a path explicitly"
                    );
                    std::process::exit(2);
                }
            };
            let opts = hosoharness::omp_import::ImportOptions {
                sessions: !*no_sessions,
            };
            let report = hosoharness::claude_import::import_claude_dir_with(&src, opts)?;
            print!("{}", report.render());
        }
        Command::ImportCodex { path, no_sessions } => {
            let src = match path
                .clone()
                .or_else(hosoharness::codex_import::default_source)
            {
                Some(p) => p,
                None => {
                    eprintln!("could not determine the Codex directory; pass a path explicitly");
                    std::process::exit(2);
                }
            };
            let opts = hosoharness::omp_import::ImportOptions {
                sessions: !*no_sessions,
            };
            let report = hosoharness::codex_import::import_codex_dir_with(&src, opts)?;
            print!("{}", report.render());
        }
        Command::List => {
            let auth = hosoharness::config::AuthStore::load();
            let reg = provider::Registry::build(&settings, &auth, false);
            println!(
                "Themes:     {}",
                hosoharness::theme::Theme::available(Some(&cwd)).join(", ")
            );
            let trusted = hosoharness::config::TrustStore::load().is_trusted(&cwd);
            let skills = hosoharness::skills::discover(&cwd, trusted);
            println!(
                "Skills:     {}",
                if skills.is_empty() {
                    "(none)".to_string()
                } else {
                    skills
                        .iter()
                        .map(|s| s.name.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            );
            let exts = hosoharness::extensions::discover(&cwd, &settings, trusted);
            println!(
                "Extensions: {}",
                if exts.is_empty() {
                    "(none)".to_string()
                } else {
                    exts.iter()
                        .map(|e| e.name.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            );
            let servers = mcp::resolve_servers(&cwd, &settings, trusted);
            println!(
                "MCP:        {}",
                if servers.is_empty() {
                    "(none)".to_string()
                } else {
                    servers
                        .iter()
                        .map(|s| s.name.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            );
            println!("Providers:  {}", reg.provider_ids().join(", "));
            println!(
                "Models:     {}",
                reg.models()
                    .iter()
                    .map(|m| m.key())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!(
                "Commands:   prefix `{}` ({} built-in)",
                settings.prefix(),
                hosoharness::commands::COMMANDS.len()
            );
            println!("Data dir:   {}", paths::home().display());
        }
    }
    // Keep the Item import used in all build profiles.
    let _ = std::mem::size_of::<Item>();
    Ok(())
}

fn set_enabled(name: &str, enabled: bool) -> Result<()> {
    let path = hosoharness::paths::mcp_path();
    let mut file = hosoharness::mcp::McpFile::load(&path).unwrap_or_default();
    match file.servers.get_mut(name) {
        Some(cfg) => {
            cfg.enabled = Some(enabled);
            file.save(&path)?;
            println!(
                "MCP server `{name}` {}.",
                if enabled { "enabled" } else { "disabled" }
            );
        }
        None => {
            eprintln!("no user-level MCP server named `{name}`");
            std::process::exit(1);
        }
    }
    Ok(())
}
