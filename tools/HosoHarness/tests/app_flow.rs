//! Application-level flow tests: slash commands, undo/redo staging, prefix changes.

use std::path::PathBuf;

use hosoharness::app::App;
use hosoharness::commands;
use hosoharness::config::Settings;
use hosoharness::session::{Entry, Session};
use hosoharness::types::Message;

fn temp_home(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("hoso-flow-{tag}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    unsafe {
        std::env::set_var("HOSO_HARNESS_HOME", &dir);
        std::env::set_var("HOSO_NO_PROBE", "1");
    }
    hosoharness::paths::ensure_dirs().unwrap();
    dir
}

fn new_app(tag: &str) -> (App, PathBuf) {
    let home = temp_home(tag);
    let repo = home.join("repo");
    std::fs::create_dir_all(&repo).unwrap();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {:?} failed", args);
    };
    git(&["init", "--quiet"]);
    git(&["config", "user.email", "t@e.com"]);
    git(&["config", "user.name", "t"]);
    std::fs::write(repo.join("README.md"), "base\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "--quiet", "-m", "init"]);
    // Avoid touching the network: no provider keys in this registry.
    let settings = Settings {
        auto_discovery: false,
        model: Some("none/none".into()),
        ..Default::default()
    };
    let app = App::new(repo.clone(), settings).expect("app");
    (app, repo)
}

fn run_cmd(app: &mut App, line: &str) {
    let prefix = app.settings.prefix();
    let parsed = commands::parse(line, &prefix).expect("valid command");
    app.execute_command(parsed);
}

#[test]
fn undo_and_redo_stage_rollback_and_restore_files() {
    let (mut app, repo) = new_app("undo");
    // Simulate one assistant step that created a file, with real snapshots.
    let snaps = hosoharness::snapshots::Snapshots::open(&repo)
        .unwrap()
        .unwrap();
    let before = snaps.capture().unwrap();
    std::fs::write(repo.join("a.txt"), "v1\n").unwrap();
    let after = snaps.capture().unwrap();
    let changed = snaps.changed_paths(Some(&before), Some(&after)).unwrap();
    assert_eq!(changed, vec!["a.txt".to_string()]);

    app.session = Session::new(&repo);
    app.session
        .append_message(Message::user("make a.txt"))
        .unwrap();
    let aid = app
        .session
        .append_message(Message::assistant("done"))
        .unwrap();
    app.session
        .append(Entry::custom(
            "snapshot",
            serde_json::json!({
                "step_entry_id": aid,
                "before": before,
                "after": after,
                "changed": changed,
            }),
            Some(&aid),
        ))
        .unwrap();
    app.rebuild_transcript();

    run_cmd(&mut app, "/undo");
    // The created file is removed, the prompt is back in the composer, and the
    // conversation view is rolled back to before the prompt.
    assert!(!repo.join("a.txt").exists());
    assert_eq!(app.composer, "make a.txt");
    assert!(app.pending_rollback.is_some());
    assert!(app.session.messages().is_empty());
    assert!(app.items.iter().any(|i| matches!(i, hosoharness::app::Item::Notice { text, .. } if text.contains("Rollback staged"))));

    // /redo cancels the staged rollback and restores files + conversation.
    run_cmd(&mut app, "/redo");
    assert!(app.pending_rollback.is_none());
    assert_eq!(std::fs::read_to_string(repo.join("a.txt")).unwrap(), "v1\n");
    assert_eq!(app.session.messages().len(), 2);
    assert!(app.composer.is_empty());

    // /redo with nothing staged is a no-op with a notice.
    run_cmd(&mut app, "/redo");
    assert!(app.items.iter().any(|i| matches!(i, hosoharness::app::Item::Notice { text, .. } if text.contains("No staged rollback"))));
}

#[test]
fn submitting_commits_a_staged_rollback() {
    let (mut app, repo) = new_app("commit");
    let snaps = hosoharness::snapshots::Snapshots::open(&repo)
        .unwrap()
        .unwrap();
    let before = snaps.capture().unwrap();
    std::fs::write(repo.join("b.txt"), "x\n").unwrap();
    let after = snaps.capture().unwrap();
    let changed = snaps.changed_paths(Some(&before), Some(&after)).unwrap();
    app.session = Session::new(&repo);
    app.session
        .append_message(Message::user("create b"))
        .unwrap();
    let aid = app
        .session
        .append_message(Message::assistant("ok"))
        .unwrap();
    app.session
        .append(Entry::custom(
            "snapshot",
            serde_json::json!({"step_entry_id": aid, "before": before, "after": after, "changed": changed}),
            Some(&aid),
        ))
        .unwrap();
    run_cmd(&mut app, "/undo");
    assert!(app.pending_rollback.is_some());
    // Submitting an edited prompt clears the pending rollback. No model is
    // configured here, so submit() reports an error and restores the composer,
    // but the rollback is committed first.
    app.composer = "make b again".into();
    app.cursor = app.composer.chars().count();
    app.submit();
    assert!(app.pending_rollback.is_none());
    assert!(!repo.join("b.txt").exists());
}

#[test]
fn slash_prefix_change_reroutes_commands() {
    let (mut app, _repo) = new_app("prefix");
    assert!(app.execute_line("/session"));
    assert!(matches!(
        app.overlay,
        Some(hosoharness::app::Overlay::Text { .. })
    ));
    app.close_overlay();

    app.settings.slash_prefix = "|".into();
    assert!(!app.execute_line("/session"));
    assert!(app.overlay.is_none());
    assert!(app.execute_line("|session"));
    assert!(matches!(
        app.overlay,
        Some(hosoharness::app::Overlay::Text { .. })
    ));
    app.close_overlay();

    run_cmd(&mut app, "|name demo");
    assert_eq!(app.session.current_name().as_deref(), Some("demo"));
    // `/name` alone reports the current name.
    run_cmd(&mut app, "|name");
    assert!(app.items.iter().any(
        |i| matches!(i, hosoharness::app::Item::Notice { text, .. } if text.contains("demo"))
    ));
}

#[test]
fn session_commands_work_through_the_app() {
    let (mut app, repo) = new_app("sessioncmds");
    // /new swaps in a fresh session with a new id
    let old_id = app.session.header.id.clone();
    run_cmd(&mut app, "/new");
    assert_ne!(app.session.header.id, old_id);

    // /name, /clone, /tree checkout
    run_cmd(&mut app, "/name first");
    app.session.append_message(Message::user("one")).unwrap();
    app.session
        .append_message(Message::assistant("two"))
        .unwrap();
    let before_clone = app.session.header.id.clone();
    run_cmd(&mut app, "/clone");
    assert_ne!(app.session.header.id, before_clone);
    assert_eq!(app.session.current_name().as_deref(), Some("first"));
    assert_eq!(app.session.messages().len(), 2);

    // /export writes HTML and JSONL
    run_cmd(&mut app, "/export out.html");
    assert!(repo.join("out.html").is_file());
    run_cmd(&mut app, "/export out.jsonl");
    let jsonl = std::fs::read_to_string(repo.join("out.jsonl")).unwrap();
    assert!(
        jsonl
            .lines()
            .next()
            .unwrap()
            .contains("\"type\":\"session\"")
    );

    // /import preserves the session id
    run_cmd(&mut app, "/import out.jsonl");
    let lines = std::fs::read_to_string(repo.join("out.jsonl")).unwrap();
    let header: serde_json::Value = serde_json::from_str(lines.lines().next().unwrap()).unwrap();
    assert_eq!(app.session.header.id, header["id"].as_str().unwrap());

    // /hotkeys and /changelog open text overlays
    run_cmd(&mut app, "/hotkeys");
    match &app.overlay {
        Some(hosoharness::app::Overlay::Text { body, .. }) => {
            assert!(body.contains("ctrl+x"));
            assert!(body.contains("Stage the previous message rollback"));
        }
        other => panic!("unexpected overlay {other:?}"),
    }
    app.close_overlay();
    run_cmd(&mut app, "/changelog");
    match &app.overlay {
        Some(hosoharness::app::Overlay::Text { body, .. }) => {
            assert!(body.contains("HosoHarness changelog"))
        }
        other => panic!("unexpected overlay {other:?}"),
    }
    app.close_overlay();

    // /quit sets the quit flag
    run_cmd(&mut app, "/quit");
    assert!(app.quit);
}

#[test]
fn trust_and_settings_commands() {
    let (mut app, repo) = new_app("trust");
    assert!(!app.project_trusted);
    run_cmd(&mut app, "/trust");
    assert!(app.project_trusted);
    assert!(hosoharness::config::TrustStore::load().is_trusted(&repo));
    run_cmd(&mut app, "/trust");
    assert!(!app.project_trusted);

    // /thinking cycles and persists
    let before = app.settings.thinking;
    run_cmd(&mut app, "/thinking");
    assert_ne!(app.settings.thinking, before);
    run_cmd(&mut app, "/thinking high");
    assert_eq!(app.settings.thinking.as_str(), "high");
    run_cmd(&mut app, "/thinking nonsense");
    assert_eq!(app.settings.thinking.as_str(), "high");

    // /settings overlay cycles values
    run_cmd(&mut app, "/settings");
    assert!(matches!(
        app.overlay,
        Some(hosoharness::app::Overlay::Settings { index: 0 })
    ));
    let theme_before = app.settings.theme.clone();
    app.cycle_setting(0);
    assert_ne!(app.settings.theme, theme_before);
    let prefix_before = app.settings.slash_prefix.clone();
    app.cycle_setting(4);
    assert_ne!(app.settings.slash_prefix, prefix_before);
    app.overlay_key(crossterm::event::KeyCode::Esc);
    assert!(app.overlay.is_none());
}

#[test]
fn settings_write_a_readable_file() {
    let (mut app, _repo) = new_app("settingsfile");
    app.cycle_setting(2); // snapcompact toggle
    let raw = std::fs::read_to_string(hosoharness::paths::settings_path()).unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["snapcompact"].as_bool(), Some(false));
    assert_eq!(v["slash_prefix"].as_str(), Some("/"));
}

#[test]
fn inline_completion_covers_commands_and_attachments() {
    let (mut app, repo) = new_app("complete");
    std::fs::write(repo.join("notes.md"), "x").unwrap();
    app.composer = "/se".into();
    app.cursor = 3;
    let comps = app.inline_completions();
    assert!(comps.iter().any(|(ins, _)| ins.starts_with("/session")));
    app.apply_completion("/session ");
    assert_eq!(app.composer, "/session ");

    app.composer = "look at @no".into();
    app.cursor = app.composer.chars().count();
    let comps = app.inline_completions();
    assert_eq!(comps[0].0, "@notes.md");
    app.apply_completion("@notes.md");
    assert_eq!(app.composer, "look at @notes.md");
}
