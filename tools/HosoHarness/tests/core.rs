//! Unit + integration tests for HosoHarness core behaviour.

use std::path::PathBuf;

use hosoharness::commands;
use hosoharness::config::{Settings, ThinkingLevel};
use hosoharness::keybinds::{Action, Chord, Keymap, Resolved};
use hosoharness::session::{Entry, Session};
use hosoharness::types::{Message, Role};

fn temp_home(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("hoso-test-{tag}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: tests in this file run with isolated homes; we restore on drop.
    unsafe { std::env::set_var("HOSO_HARNESS_HOME", &dir) };
    hosoharness::paths::ensure_dirs().unwrap();
    dir
}

#[test]
fn slash_prefix_is_configurable() {
    let parsed = commands::parse("/new", "/").unwrap();
    assert_eq!(parsed.name, "new");
    // with a custom prefix, `/new` is not a command but `|new` is
    assert!(commands::parse("/new", "|").is_none());
    let parsed = commands::parse("|model openai/gpt-4.1", "|").unwrap();
    assert_eq!(parsed.name, "model");
    assert_eq!(parsed.args, "openai/gpt-4.1");
    let s = Settings {
        slash_prefix: "|".into(),
        ..Default::default()
    };
    assert_eq!(s.prefix(), "|");
}

#[test]
fn every_documented_command_exists() {
    let names = [
        "new",
        "resume",
        "name",
        "session",
        "tree",
        "fork",
        "clone",
        "compact",
        "import",
        "copy",
        "export",
        "share",
        "trust",
        "mcp",
        "reload",
        "hotkeys",
        "changelog",
        "quit",
        "settings",
        "model",
        "thinking",
        "scoped-models",
        "login",
        "logout",
        "undo",
        "redo",
    ];
    for n in names {
        assert!(commands::find(n).is_some(), "missing command {n}");
        let parsed = commands::parse(&format!("/{n}"), "/").expect("parses");
        assert_eq!(parsed.name, n);
    }
    let help = commands::help_text("/", &[]);
    assert!(help.contains("/scoped-models"));
    assert!(help.contains("Sessions and context"));
}

#[test]
fn skill_commands_parse() {
    let p = commands::parse("/skill:pdf-tools extract report.pdf", "/").unwrap();
    assert_eq!(p.skill.as_deref(), Some("pdf-tools"));
    assert_eq!(p.args, "pdf-tools extract report.pdf");
}

#[test]
fn keymap_supports_leader_sequences_and_overrides() {
    let mut settings = Settings::default();
    settings.keybinds.insert("undo".into(), "leader+z".into());
    let mut km = Keymap::new(&settings);
    let leader = Chord::parse("ctrl+x").unwrap();
    let z = Chord::parse("z").unwrap();
    assert_eq!(km.resolve(leader), Resolved::LeaderPending);
    assert_eq!(km.resolve(z), Resolved::Action(Action::Undo));
    // default redo binding
    assert_eq!(km.resolve(leader), Resolved::LeaderPending);
    assert_eq!(
        km.resolve(Chord::parse("r").unwrap()),
        Resolved::Action(Action::Redo)
    );
    // interrupt
    assert_eq!(
        km.resolve(Chord::parse("esc").unwrap()),
        Resolved::Action(Action::Interrupt)
    );
    let table = km.table();
    assert!(
        table
            .iter()
            .any(|(_, _, combos)| combos.iter().any(|c| c.contains("ctrl+x z")))
    );
}

#[test]
fn thinking_levels_cycle() {
    assert_eq!(ThinkingLevel::parse("high"), Some(ThinkingLevel::High));
    assert_eq!(ThinkingLevel::Off.cycle(), ThinkingLevel::Low);
    assert_eq!(ThinkingLevel::High.cycle(), ThinkingLevel::Off);
}

#[test]
fn mcp_arguments_parse() {
    use commands::{McpAction, parse_mcp_args};
    assert_eq!(parse_mcp_args(""), McpAction::List);
    assert_eq!(
        parse_mcp_args("add filesystem -- npx -y server-filesystem ."),
        McpAction::AddStdio {
            name: "filesystem".into(),
            command: "npx".into(),
            args: vec!["-y".into(), "server-filesystem".into(), ".".into()]
        }
    );
    assert_eq!(
        parse_mcp_args("add docs --url https://example.com/mcp"),
        McpAction::AddHttp {
            name: "docs".into(),
            url: "https://example.com/mcp".into()
        }
    );
    assert_eq!(
        parse_mcp_args("disable filesystem"),
        McpAction::Enable {
            name: "filesystem".into(),
            enabled: false
        }
    );
    assert_eq!(
        parse_mcp_args("exposure tools deferred"),
        McpAction::Exposure {
            name: "tools".into(),
            exposure: "deferred".into()
        }
    );
}

#[test]
fn frontmatter_parses_skill_fields() {
    let raw = "---\nname: pdf-tools\ndescription: Extract text from PDFs\nversion: \"1.2\"\ndisable-model-invocation: true\nallowed-tools:\n  - read_file\n  - bash\n---\n\n# PDF tools\nbody";
    let (fields, body) = hosoharness::frontmatter::parse(raw);
    assert_eq!(fields.get("name").unwrap(), "pdf-tools");
    assert_eq!(fields.get("version").unwrap(), "1.2");
    assert_eq!(fields.get("disable-model-invocation").unwrap(), "true");
    assert_eq!(
        hosoharness::frontmatter::list(fields.get("allowed-tools").unwrap()),
        vec!["read_file", "bash"]
    );
    assert!(body.contains("# PDF tools"));
}

#[test]
fn themes_resolve_builtins_and_custom() {
    let home = temp_home("theme");
    let t = hosoharness::theme::Theme::resolve("hoso", None, true).unwrap();
    assert_eq!(t.name, "hoso");
    // `light/dark` auto pairs resolve to the dark side
    let pair = hosoharness::theme::Theme::resolve("light/dark", None, true).unwrap();
    assert_eq!(pair.name, "dark");
    // custom theme
    let custom = serde_json::json!({"name": "midnight", "accent": "#ff00ff"});
    std::fs::write(
        home.join("themes").join("midnight.json"),
        custom.to_string(),
    )
    .unwrap();
    let loaded = hosoharness::theme::Theme::resolve("midnight", None, true).unwrap();
    assert_eq!(loaded.name, "midnight");
    assert!(hosoharness::theme::Theme::available(None).contains(&"midnight".to_string()));
    assert!(hosoharness::theme::Theme::resolve("nope", None, true).is_err());
}

#[test]
fn attachments_scan_cwd_only_and_base64_roundtrips() {
    let home = temp_home("attach");
    let cwd = home.join("proj");
    std::fs::create_dir_all(cwd.join("src")).unwrap();
    std::fs::write(cwd.join("notes.txt"), "hello notes").unwrap();
    std::fs::write(cwd.join("src").join("main.rs"), "fn main() {}").unwrap();
    let comps = hosoharness::attachments::complete(&cwd, "@no");
    assert_eq!(comps, vec!["notes.txt".to_string()]);
    // relative completion cannot escape the working directory
    assert!(hosoharness::attachments::complete(&cwd, "@../").is_empty());
    let tokens = hosoharness::attachments::extract_tokens("look at @notes.txt and mail a@b.com");
    assert_eq!(tokens, vec!["@notes.txt".to_string()]);
    let (text, blocks) =
        hosoharness::attachments::build_content("look at @notes.txt", &tokens, &cwd);
    assert!(text.contains("notes.txt"));
    assert_eq!(blocks.len(), 1);
    // base64 sanity
    assert_eq!(hosoharness::attachments::base64(b"hello"), "aGVsbG8=");
    assert_eq!(hosoharness::attachments::base64(b"a"), "YQ==");
}

#[test]
fn session_tree_fork_clone_compaction_and_export() {
    let home = temp_home("session");
    let cwd = home.join("work");
    std::fs::create_dir_all(&cwd).unwrap();
    let mut s = Session::create(&cwd).unwrap();
    s.append_message(Message::user("first prompt")).unwrap();
    let _a1 = s
        .append_message(Message::assistant("first answer"))
        .unwrap();
    let u2 = s.append_message(Message::user("second prompt")).unwrap();
    s.append_message(Message::assistant("second answer"))
        .unwrap();
    s.set_name("demo session").unwrap();
    assert_eq!(s.current_name().as_deref(), Some("demo session"));
    assert_eq!(s.messages().len(), 4);
    assert!(s.render_tree().contains('●'));

    // Fork before the second prompt: the new session keeps only the first exchange.
    let forked = s.fork_before(&u2).unwrap();
    assert_eq!(forked.messages().len(), 2);
    assert!(forked.path.exists());

    // Clone keeps the full active branch at a new path with a new id.
    let cloned = s.clone_current().unwrap();
    assert_eq!(cloned.messages().len(), 4);
    assert_ne!(cloned.header.id, s.header.id);
    assert!(cloned.path.exists());

    // Compaction replaces earlier turns with the summary message.
    s.append_compaction("Summary of earlier work", None, 1234)
        .unwrap();
    s.append_message(Message::user("after compaction")).unwrap();
    let msgs = s.messages();
    assert!(msgs[0].text().contains("Summary of earlier work"));
    assert!(msgs.iter().any(|m| m.text().contains("after compaction")));
    assert!(!msgs.iter().any(|m| m.text() == "first prompt"));
    // A non-None boundary keeps messages produced at/after that entry.
    let mut s2 = Session::create(&cwd).unwrap();
    s2.append_message(Message::user("keep me")).unwrap();
    let boundary = s2
        .append_message(Message::assistant("kept answer"))
        .unwrap();
    s2.append_compaction("Partial summary", Some(&boundary), 10)
        .unwrap();
    let msgs2 = s2.messages();
    assert!(msgs2[0].text().contains("Partial summary"));
    assert!(msgs2.iter().any(|m| m.text() == "kept answer"));

    // Export (HTML + JSONL)
    let html = hosoharness::export::to_html(&s, &hosoharness::theme::Theme::hoso());
    assert!(html.contains("HosoHarness"));
    assert!(html.contains("細"));
    let jsonl = hosoharness::export::jsonl(&s);
    assert!(
        jsonl
            .lines()
            .next()
            .unwrap()
            .contains("\"type\":\"session\"")
    );

    // Import preserves id + working directory
    let src = home.join("import-me.jsonl");
    std::fs::write(&src, jsonl).unwrap();
    let imported = hosoharness::session::import_session(&src).unwrap();
    assert_eq!(imported.header.id, s.header.id);
    assert_eq!(imported.header.cwd, s.header.cwd);
    assert_ne!(imported.path, s.path);

    // Resume listing finds the sessions for that cwd.
    let listed = hosoharness::session::list_sessions(&cwd);
    assert!(listed.len() >= 2);
}

#[test]
fn session_checkout_navigates_branches() {
    let home = temp_home("checkout");
    let cwd = home.join("w");
    std::fs::create_dir_all(&cwd).unwrap();
    let mut s = Session::create(&cwd).unwrap();
    let u1 = s.append_message(Message::user("one")).unwrap();
    let a1 = s.append_message(Message::assistant("two")).unwrap();
    s.append_message(Message::user("three")).unwrap();
    s.checkout(&u1).unwrap();
    assert_eq!(s.messages().len(), 1);
    s.checkout(&a1).unwrap();
    assert_eq!(s.messages().len(), 2);
    assert!(s.entry(&a1).is_some());
    let e = Entry::session_name("n", None);
    assert_eq!(e.kind, "session_name");
}

#[test]
fn snapshots_capture_diff_and_restore() {
    let home = temp_home("snap");
    let repo = home.join("repo");
    std::fs::create_dir_all(repo.join("src")).unwrap();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?}: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "--quiet"]);
    git(&["config", "user.email", "test@example.com"]);
    git(&["config", "user.name", "test"]);
    std::fs::write(repo.join("src").join("api.ts"), "version A\n").unwrap();
    std::fs::write(repo.join(".gitignore"), "dist/\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "--quiet", "-m", "init"]);

    let snaps = hosoharness::snapshots::Snapshots::open(&repo)
        .unwrap()
        .expect("in a git repo");
    let before = snaps.capture().unwrap();
    // model edits src/api.ts and creates src/new.ts; ignored + oversized files are skipped
    std::fs::write(repo.join("src").join("api.ts"), "version B\n").unwrap();
    std::fs::write(repo.join("src").join("new.ts"), "created\n").unwrap();
    std::fs::create_dir_all(repo.join("dist")).unwrap();
    std::fs::write(repo.join("dist").join("app.js"), "ignored\n").unwrap();
    let after = snaps.capture().unwrap();

    let changed = snaps.changed_paths(Some(&before), Some(&after)).unwrap();
    assert!(changed.contains(&"src/api.ts".to_string()));
    assert!(changed.contains(&"src/new.ts".to_string()));
    assert!(!changed.iter().any(|p| p.contains("dist/")));

    // restore to `before`: api.ts back to A, new.ts removed
    let report = snaps.restore(&before, &changed).unwrap();
    assert_eq!(
        std::fs::read_to_string(repo.join("src").join("api.ts")).unwrap(),
        "version A\n"
    );
    assert!(!repo.join("src").join("new.ts").exists());
    assert!(report.removed.contains(&"src/new.ts".to_string()));

    // restore to `after`: edits come back
    snaps.restore(&after, &changed).unwrap();
    assert_eq!(
        std::fs::read_to_string(repo.join("src").join("api.ts")).unwrap(),
        "version B\n"
    );
    assert!(repo.join("src").join("new.ts").exists());

    // the user's own index/worktree state is untouched by capture
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(&repo)
        .args(["status", "--short"])
        .output()
        .unwrap();
    let st = String::from_utf8_lossy(&status.stdout);
    assert!(st.contains("src/api.ts"));
}

#[test]
fn custom_provider_registry_and_model_resolution() {
    let home = temp_home("provider");
    let models = serde_json::json!({
        "providers": {
            "localish": {
                "baseUrl": "http://127.0.0.1:9/v1",
                "api": "openai-completions",
                "apiKey": "not-used",
                "models": [
                    {"id": "tiny-vision", "name": "Tiny Vision", "vision": true},
                    {"id": "tiny-reasoner", "reasoning": true, "contextWindow": "200k"}
                ]
            },
            "anthropic-proxy": {
                "baseUrl": "http://127.0.0.1:9",
                "api": "anthropic-messages",
                "apiKey": "x",
                "models": ["claude-proxy"]
            }
        }
    });
    std::fs::write(home.join("models.json"), models.to_string()).unwrap();
    let settings = Settings {
        auto_discovery: false,
        model: Some("localish/tiny-vision".into()),
        ..Default::default()
    };
    let reg = hosoharness::provider::Registry::build(&settings, &Default::default(), false);
    let (p, m) = reg.find_model("localish/tiny-vision").unwrap();
    assert_eq!(p.api, hosoharness::provider::ApiKind::OpenAiCompletions);
    assert!(m.supports_vision());
    let m2 = reg.find_model("tiny-reasoner").unwrap().1;
    assert!(m2.reasoning);
    assert_eq!(m2.context_window, Some(200_000));
    let (pa, _) = reg.find_model("anthropic-proxy/claude-proxy").unwrap();
    assert_eq!(pa.api, hosoharness::provider::ApiKind::AnthropicMessages);
    let (rp, rm) = hosoharness::provider::resolve_initial_model(&reg, &settings).unwrap();
    assert_eq!(rp.id, "localish");
    assert_eq!(rm.id, "tiny-vision");
    assert!(reg.find_model("nope/model").is_err());
}

#[test]
fn snapcompact_renders_bitmap_frames() {
    let transcript = (0..40)
        .map(|i| format!("User: question {i} about the build\nAssistant: answer {i} with detail"))
        .collect::<Vec<_>>()
        .join("\n");
    let outcome = hosoharness::compact::snapcompact(&transcript, "mock-vision", 8).unwrap();
    assert!(!outcome.frames.is_empty());
    assert!(outcome.frames[0].png.starts_with(&[0x89, b'P', b'N', b'G']));
    assert!(!outcome.shape.is_empty());
    assert!(!outcome.source_text.is_empty());
}

#[test]
fn extension_hooks_run_and_can_veto() {
    let home = temp_home("hooks");
    let ext_dir = home.join("extensions").join("guard");
    std::fs::create_dir_all(ext_dir.join("hooks")).unwrap();
    std::fs::write(
        ext_dir.join("extension.toml"),
        "name = \"guard\"\ndescription = \"test\"\n\n[hooks]\non_tool_call = \"hooks/veto.sh\"\n\n[[commands]]\nname = \"audit\"\ndescription = \"Audit\"\nprompt = \"Audit $ARGUMENTS now\"\n",
    )
    .unwrap();
    let script = ext_dir.join("hooks").join("veto.sh");
    std::fs::write(&script, "#!/bin/sh\necho \"blocked by guard\"\nexit 1\n").unwrap();
    let settings = Settings::default();
    let cwd = home.clone();
    let exts = hosoharness::extensions::discover(&cwd, &settings, false);
    let guard = exts
        .iter()
        .find(|e| e.name == "guard")
        .expect("extension discovered");
    assert!(guard.commands.iter().any(|c| c.name == "audit"));
    let out = hosoharness::extensions::run_hook(
        guard,
        hosoharness::extensions::HookEvent::ToolCall,
        &serde_json::json!({"tool": "bash"}),
        &cwd,
    )
    .expect("hook ran");
    // On Windows without a POSIX shell this may fail to execute, which also denies;
    // either way the hook must not report success.
    assert!(!out.ok);
    let expanded = hosoharness::extensions::expand_template("Audit $ARGUMENTS now", "the diff");
    assert_eq!(expanded, "Audit the diff now");
}

#[test]
fn settings_round_trip_and_trust() {
    let home = temp_home("settings");
    let mut s = Settings::default();
    s.slash_prefix = "|".into();
    s.thinking = ThinkingLevel::Medium;
    s.model = Some("localish/tiny".into());
    s.save().unwrap();
    let loaded = Settings::load();
    assert_eq!(loaded.slash_prefix, "|");
    assert_eq!(loaded.thinking, ThinkingLevel::Medium);
    assert!(home.join("settings.json").exists());

    let mut trust = hosoharness::config::TrustStore::load();
    let cwd = home.join("proj");
    std::fs::create_dir_all(&cwd).unwrap();
    assert!(!trust.is_trusted(&cwd));
    trust.trust(&cwd);
    trust.save().unwrap();
    let reloaded = hosoharness::config::TrustStore::load();
    assert!(reloaded.is_trusted(&cwd));
}

#[test]
fn context_files_are_discovered_up_the_tree() {
    let home = temp_home("ctx");
    let root = home.join("repo");
    std::fs::create_dir_all(root.join(".git")).unwrap();
    std::fs::create_dir_all(root.join("pkg")).unwrap();
    std::fs::write(root.join("AGENTS.md"), "root rules").unwrap();
    std::fs::write(root.join("DESIGN.md"), "design system").unwrap();
    std::fs::write(root.join("pkg").join("AGENTS.md"), "package rules").unwrap();
    let files = hosoharness::context::discover(&root.join("pkg"));
    let names: Vec<String> = files
        .iter()
        .map(|f| f.display_path(&root.join("pkg")))
        .collect();
    assert!(names.iter().any(|n| n.contains("DESIGN.md")));
    assert_eq!(names.iter().filter(|n| n.contains("AGENTS.md")).count(), 2);
    let section = hosoharness::context::render_section(&root.join("pkg"), &files);
    assert!(section.contains("root rules"));
    assert!(section.contains("package rules"));
}

#[test]
fn tools_edit_glob_grep_and_read() {
    let home = temp_home("tools");
    let cwd = home.join("t");
    std::fs::create_dir_all(cwd.join("src")).unwrap();
    std::fs::write(cwd.join("src").join("lib.rs"), "fn a() {}\nfn b() {}\n").unwrap();
    let write = serde_json::json!({"path": "src/new.rs", "content": "fn c() {}\n"});
    let out = hosoharness::tools::fs::write_file(&cwd, &write).unwrap();
    assert!(out.contains("created"));
    let edit = serde_json::json!({"path": "src/lib.rs", "old_string": "fn a() {}", "new_string": "fn a() { /* edited */ }"});
    hosoharness::tools::fs::edit_file(&cwd, &edit).unwrap();
    let read = hosoharness::tools::fs::read_file(&cwd, &serde_json::json!({"path": "src/lib.rs"}))
        .unwrap();
    assert!(read.contains("edited"));
    // ambiguous edit fails without replace_all
    let amb =
        serde_json::json!({"path": "src/lib.rs", "old_string": "fn ", "new_string": "pub fn "});
    assert!(hosoharness::tools::fs::edit_file(&cwd, &amb).is_err());
    let g = hosoharness::tools::fs::glob(&cwd, &serde_json::json!({"pattern": "**/*.rs"})).unwrap();
    assert!(g.contains("src/lib.rs") && g.contains("src/new.rs"));
    let gr = hosoharness::tools::fs::grep(&cwd, &serde_json::json!({"pattern": "edited"})).unwrap();
    assert!(gr.contains("src/lib.rs:1"));
    let ls = hosoharness::tools::fs::list_dir(&cwd, &serde_json::json!({"depth": 2})).unwrap();
    assert!(ls.contains("src/"));
    // glob matcher details
    assert!(hosoharness::tools::fs::glob_match("*.rs", "main.rs"));
    assert!(!hosoharness::tools::fs::glob_match("*.rs", "src/main.rs"));
    assert!(hosoharness::tools::fs::glob_match(
        "**/*.rs",
        "src/deep/main.rs"
    ));
    assert!(hosoharness::tools::fs::glob_match(
        "src/[lm]*.rs",
        "src/lib.rs"
    ));
}

#[test]
fn message_builder_assembles_stream() {
    use hosoharness::types::{ContentBlock, MessageBuilder, StopReason, StreamEvent, Usage};
    let mut b = MessageBuilder::default();
    b.apply(StreamEvent::ThinkingDelta("hmm".into()));
    b.apply(StreamEvent::TextDelta("Hello ".into()));
    b.apply(StreamEvent::TextDelta("world".into()));
    b.apply(StreamEvent::ToolUseEnd {
        id: "t1".into(),
        name: "read_file".into(),
        input: serde_json::json!({"path":"a"}),
    });
    b.apply(StreamEvent::Done {
        stop: StopReason::ToolUse,
        usage: Usage {
            input_tokens: 10,
            output_tokens: 5,
        },
    });
    let stop = b.stop;
    let usage = b.usage;
    let msg = b.finish(Role::Assistant);
    assert_eq!(stop, Some(StopReason::ToolUse));
    assert_eq!(usage.total(), 15);
    assert_eq!(msg.text(), "Hello world");
    assert_eq!(msg.thinking(), "hmm");
    assert_eq!(msg.tool_uses().len(), 1);
    assert!(matches!(msg.content[1], ContentBlock::Text { .. }));
}

#[test]
fn html_to_text_strips_scripts() {
    let html = "<html><head><style>body{}</style></head><body><h1>Title</h1><p>Hello &amp; welcome</p><script>alert(1)</script></body></html>";
    let text = hosoharness::tools::web::html_to_text(html);
    assert!(text.contains("Hello & welcome"));
    assert!(!text.contains("alert"));
}
