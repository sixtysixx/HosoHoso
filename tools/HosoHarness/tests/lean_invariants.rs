//! Lean 4 invariant suites: every check branch is exercised by a passing and
//! a failing input. Requires `lean` on PATH (the suite is skipped otherwise).

use std::path::PathBuf;
use std::process::Command;

use serde_json::{Value, json};

fn lean_available() -> bool {
    Command::new("lean").arg("--version").output().is_ok()
}

fn session_lean() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("lean")
        .join("SessionInvariants.lean")
}

fn settings_lean() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("lean")
        .join("SettingsInvariants.lean")
}

fn temp_file(tag: &str, content: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("hoso-lean-{tag}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("input");
    std::fs::write(&path, content).unwrap();
    path
}

fn run_lean(lean_file: &PathBuf, input: Option<&PathBuf>) -> (bool, String) {
    let mut cmd = Command::new("lean");
    cmd.arg("--run").arg(lean_file);
    if let Some(p) = input {
        cmd.arg(p);
    }
    let out = cmd.output().expect("run lean");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

fn assert_session_ok(lines: &[Value], tag: &str) {
    let text = lines
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let path = temp_file(tag, &text);
    let (ok, out) = run_lean(&session_lean(), Some(&path));
    assert!(ok, "{tag}: expected pass, got: {out}");
    assert!(out.contains("LEAN_SESSION_OK"), "{tag}: {out}");
}

fn assert_session_fail(lines: &[Value], tag: &str) {
    let text = lines
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let path = temp_file(tag, &text);
    let (ok, out) = run_lean(&session_lean(), Some(&path));
    assert!(!ok, "{tag}: expected fail, got: {out}");
    assert!(out.contains("LEAN_FAIL"), "{tag}: {out}");
}

fn session_lines() -> Vec<Value> {
    vec![
        json!({"type":"session","id":"s1","version":3,"cwd":"C:\\work","timestamp":"2026-01-01T00:00:00Z","name":"demo","model":"hosohoso/qwen","thinking":"low","parent_session":"p0"}),
        json!({"type":"message","id":"a1","timestamp":"t1","message":{"role":"user","content":[
            {"type":"text","text":"hi"},
            {"type":"thinking","thinking":"hmm"},
            {"type":"image","media_type":"image/png","data":"abc"},
            {"type":"tool_use","id":"c1","name":"read_file","input":{}},
            {"type":"tool_result","tool_use_id":"c1","content":"ok"}
        ]}}),
        json!({"type":"message","id":"a2","parentId":"a1","timestamp":"t2","message":{"role":"assistant","content":[{"type":"text","text":"hello"}]}}),
        json!({"type":"model_change","id":"a3","parentId":"a2","timestamp":"t3","model":"hosohoso/qwen"}),
        json!({"type":"thinking_change","id":"a4","parentId":"a3","timestamp":"t4","thinking":"high"}),
        json!({"type":"session_name","id":"a5","parentId":"a4","timestamp":"t5","name":"renamed"}),
        json!({"type":"compaction","id":"a6","parentId":"a5","timestamp":"t6","summary":"sum","tokens_before":12,"first_kept_entry_id":"a2"}),
        json!({"type":"branch_summary","id":"a7","parentId":"a6","timestamp":"t7","summary":"branch"}),
        json!({"type":"custom","id":"a8","parentId":"a7","timestamp":"t8","custom_type":"snapshot","data":{}}),
        json!({"type":"label","id":"a9","parentId":"a8","timestamp":"t9","target_id":"a1","label":"important"}),
    ]
}

#[test]
fn lean_session_invariants_cover_all_branches() {
    if !lean_available() {
        eprintln!("skipping: lean not on PATH");
        return;
    }
    // Usage error (no path argument).
    let (ok, out) = run_lean(&session_lean(), None);
    assert!(!ok, "missing path must fail: {out}");
    assert!(out.contains("LEAN_FAIL"), "{out}");

    let valid = session_lines();
    assert_session_ok(&valid, "valid");
    // A null optional header field is accepted as absent.
    let mut null_optional = valid.clone();
    null_optional[0]["parent_session"] = Value::Null;
    assert_session_ok(&null_optional, "null optional");

    // Header and line parsing.
    let empty: Vec<Value> = Vec::new();
    assert_session_fail(&empty, "empty file");
    let path = temp_file("bad-header", "not json\n");
    let (ok, out) = run_lean(&session_lean(), Some(&path));
    assert!(!ok);
    assert!(out.contains("invalid JSON in header"), "{out}");
    let path = temp_file("bad-entry-json", &format!("{}\nnot json\n", valid[0]));
    let (ok, out) = run_lean(&session_lean(), Some(&path));
    assert!(!ok);
    assert!(out.contains("invalid JSON entry"), "{out}");

    let mut cases: Vec<(&str, Box<dyn Fn(&mut Vec<Value>)>)> = Vec::new();
    cases.push(("header type", Box::new(|v| v[0]["type"] = json!("other"))));
    cases.push((
        "version wrong type",
        Box::new(|v| v[0]["version"] = json!("three")),
    ));
    cases.push(("version old", Box::new(|v| v[0]["version"] = json!(2))));
    cases.push((
        "header id missing",
        Box::new(|v| {
            v[0].as_object_mut().unwrap().remove("id");
        }),
    ));
    cases.push(("header id empty", Box::new(|v| v[0]["id"] = json!(""))));
    cases.push(("header cwd empty", Box::new(|v| v[0]["cwd"] = json!(""))));
    cases.push((
        "header timestamp wrong type",
        Box::new(|v| v[0]["timestamp"] = json!(5)),
    ));
    cases.push((
        "header name wrong type",
        Box::new(|v| v[0]["name"] = json!(1)),
    ));
    cases.push(("header name empty", Box::new(|v| v[0]["name"] = json!(""))));
    cases.push((
        "header parent_session wrong type",
        Box::new(|v| v[0]["parent_session"] = json!(1)),
    ));
    cases.push((
        "entry type wrong type",
        Box::new(|v| v[1]["type"] = json!(1)),
    ));
    cases.push((
        "entry type unknown",
        Box::new(|v| v[1]["type"] = json!("bogus")),
    ));
    cases.push((
        "entry id missing",
        Box::new(|v| {
            v[1].as_object_mut().unwrap().remove("id");
        }),
    ));
    cases.push(("entry id empty", Box::new(|v| v[1]["id"] = json!(""))));
    cases.push((
        "entry timestamp wrong type",
        Box::new(|v| v[1]["timestamp"] = json!(1)),
    ));
    cases.push((
        "entry parent wrong type",
        Box::new(|v| v[1]["parentId"] = json!(1)),
    ));
    cases.push((
        "entry parent empty",
        Box::new(|v| v[1]["parentId"] = json!("")),
    ));
    cases.push((
        "message missing",
        Box::new(|v| {
            v[1].as_object_mut().unwrap().remove("message");
        }),
    ));
    cases.push((
        "message role invalid",
        Box::new(|v| v[1]["message"]["role"] = json!("robot")),
    ));
    cases.push((
        "message role empty",
        Box::new(|v| v[1]["message"]["role"] = json!("")),
    ));
    cases.push((
        "message content not array",
        Box::new(|v| v[1]["message"]["content"] = json!({})),
    ));
    cases.push((
        "content block type unknown",
        Box::new(|v| v[1]["message"]["content"][0]["type"] = json!("audio")),
    ));
    cases.push((
        "content text wrong type",
        Box::new(|v| v[1]["message"]["content"][0]["text"] = json!(1)),
    ));
    cases.push((
        "content thinking wrong type",
        Box::new(|v| v[1]["message"]["content"][1]["thinking"] = json!(1)),
    ));
    cases.push((
        "image media_type empty",
        Box::new(|v| v[1]["message"]["content"][2]["media_type"] = json!("")),
    ));
    cases.push((
        "image data wrong type",
        Box::new(|v| v[1]["message"]["content"][2]["data"] = json!(1)),
    ));
    cases.push((
        "tool_use id empty",
        Box::new(|v| v[1]["message"]["content"][3]["id"] = json!("")),
    ));
    cases.push((
        "tool_use input missing",
        Box::new(|v| {
            v[1]["message"]["content"][3]
                .as_object_mut()
                .unwrap()
                .remove("input");
        }),
    ));
    cases.push((
        "tool_result content wrong type",
        Box::new(|v| v[1]["message"]["content"][4]["content"] = json!(1)),
    ));
    cases.push((
        "model_change model empty",
        Box::new(|v| v[3]["model"] = json!("")),
    ));
    cases.push((
        "model_change model missing",
        Box::new(|v| {
            v[3].as_object_mut().unwrap().remove("model");
        }),
    ));
    cases.push((
        "thinking_change thinking empty",
        Box::new(|v| v[4]["thinking"] = json!("")),
    ));
    cases.push((
        "session_name name missing",
        Box::new(|v| {
            v[5].as_object_mut().unwrap().remove("name");
        }),
    ));
    cases.push((
        "compaction summary wrong type",
        Box::new(|v| v[6]["summary"] = json!(1)),
    ));
    cases.push((
        "compaction tokens wrong type",
        Box::new(|v| v[6]["tokens_before"] = json!("12")),
    ));
    cases.push((
        "compaction first_kept wrong type",
        Box::new(|v| v[6]["first_kept_entry_id"] = json!(1)),
    ));
    cases.push((
        "branch_summary missing",
        Box::new(|v| {
            v[7].as_object_mut().unwrap().remove("summary");
        }),
    ));
    cases.push((
        "custom_type empty",
        Box::new(|v| v[8]["custom_type"] = json!("")),
    ));
    cases.push((
        "label target missing",
        Box::new(|v| {
            v[9].as_object_mut().unwrap().remove("target_id");
        }),
    ));
    cases.push(("label empty", Box::new(|v| v[9]["label"] = json!(""))));
    cases.push(("duplicate id", Box::new(|v| v[2]["id"] = json!("a1"))));
    cases.push((
        "missing parent",
        Box::new(|v| v[2]["parentId"] = json!("missing")),
    ));
    cases.push((
        "self parent cycle",
        Box::new(|v| v[2]["parentId"] = json!("a2")),
    ));
    cases.push((
        "two-node cycle",
        Box::new(|v| {
            v[1]["parentId"] = json!("a2");
            v[2]["parentId"] = json!("a1");
        }),
    ));

    // Mutate in this thread, then run the independent Lean checks in parallel.
    let jobs: Vec<(&str, String)> = cases
        .into_iter()
        .map(|(label, mutate)| {
            let mut lines = valid.clone();
            mutate(&mut lines);
            let text = lines
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join("\n")
                + "\n";
            (label, text)
        })
        .collect();
    let results: Vec<(&str, bool, String)> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|(label, text)| {
                scope.spawn(move || {
                    let path = temp_file(label, &text);
                    let (ok, out) = run_lean(&session_lean(), Some(&path));
                    (label, ok, out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (label, ok, out) in results {
        assert!(!ok, "{label}: expected fail, got: {out}");
        assert!(out.contains("LEAN_FAIL"), "{label}: {out}");
    }
}

fn settings_value() -> Value {
    json!({
        "model": null,
        "thinking": "off",
        "theme": "hoso",
        "slash_prefix": "/",
        "leader_key": "ctrl+x",
        "snapshots": true,
        "snapcompact": true,
        "auto_discovery": true,
        "scoped_models": [],
        "trusted_projects": [],
        "web_search": {
            "providers": ["tinyfish", "parallel"],
            "tinyfish_key_env": "TINYFISH_API_KEY",
            "parallel_key_env": "PARALLEL_API_KEY",
            "max_results": 6
        },
        "compact_threshold_percent": 80,
        "max_steps": 24,
        "keybinds": {},
        "extensions_enabled": {},
        "mcp_enabled": {},
        "share_url": null,
        "show_banner": true
    })
}

fn assert_settings_ok(value: &Value, tag: &str) {
    let path = temp_file(tag, &value.to_string());
    let (ok, out) = run_lean(&settings_lean(), Some(&path));
    assert!(ok, "{tag}: expected pass, got: {out}");
    assert!(out.contains("LEAN_SETTINGS_OK"), "{tag}: {out}");
}

#[test]
fn lean_settings_invariants_cover_all_branches() {
    if !lean_available() {
        eprintln!("skipping: lean not on PATH");
        return;
    }
    let (ok, out) = run_lean(&settings_lean(), None);
    assert!(!ok, "missing path must fail: {out}");
    assert!(out.contains("LEAN_FAIL"), "{out}");

    let valid = settings_value();
    assert_settings_ok(&valid, "valid");
    // Minimal file: every optional field is absent.
    assert_settings_ok(&json!({}), "minimal");
    assert_settings_ok(
        &json!({"model":"openai/gpt-4.1","share_url":"https://example.test"}),
        "optionals",
    );

    let path = temp_file("bad-settings-json", "not json");
    let (ok, out) = run_lean(&settings_lean(), Some(&path));
    assert!(!ok);
    assert!(out.contains("invalid JSON"), "{out}");

    let mut cases: Vec<(&str, Box<dyn Fn(&mut Value)>)> = Vec::new();
    cases.push(("root not object", Box::new(|v| *v = json!([]))));
    cases.push((
        "thinking wrong type",
        Box::new(|v| v["thinking"] = json!(1)),
    ));
    cases.push((
        "thinking invalid",
        Box::new(|v| v["thinking"] = json!("extreme")),
    ));
    cases.push(("theme empty", Box::new(|v| v["theme"] = json!(""))));
    cases.push((
        "slash_prefix wrong type",
        Box::new(|v| v["slash_prefix"] = json!(1)),
    ));
    cases.push((
        "slash_prefix empty",
        Box::new(|v| v["slash_prefix"] = json!("")),
    ));
    cases.push((
        "leader_key empty",
        Box::new(|v| v["leader_key"] = json!("")),
    ));
    cases.push((
        "snapshots wrong type",
        Box::new(|v| v["snapshots"] = json!("yes")),
    ));
    cases.push((
        "snapcompact wrong type",
        Box::new(|v| v["snapcompact"] = json!(1)),
    ));
    cases.push((
        "auto_discovery wrong type",
        Box::new(|v| v["auto_discovery"] = json!(1)),
    ));
    cases.push((
        "show_banner wrong type",
        Box::new(|v| v["show_banner"] = json!(1)),
    ));
    cases.push((
        "threshold wrong type",
        Box::new(|v| v["compact_threshold_percent"] = json!("80")),
    ));
    cases.push((
        "threshold zero",
        Box::new(|v| v["compact_threshold_percent"] = json!(0)),
    ));
    cases.push((
        "threshold high",
        Box::new(|v| v["compact_threshold_percent"] = json!(101)),
    ));
    cases.push((
        "max_steps wrong type",
        Box::new(|v| v["max_steps"] = json!("24")),
    ));
    cases.push(("max_steps zero", Box::new(|v| v["max_steps"] = json!(0))));
    cases.push(("max_steps high", Box::new(|v| v["max_steps"] = json!(1001))));
    cases.push((
        "scoped_models wrong type",
        Box::new(|v| v["scoped_models"] = json!("x")),
    ));
    cases.push((
        "scoped_models entry wrong type",
        Box::new(|v| v["scoped_models"] = json!([1])),
    ));
    cases.push((
        "scoped_models entry empty",
        Box::new(|v| v["scoped_models"] = json!([""])),
    ));
    cases.push((
        "trusted_projects wrong type",
        Box::new(|v| v["trusted_projects"] = json!({})),
    ));
    cases.push((
        "keybinds wrong type",
        Box::new(|v| v["keybinds"] = json!([])),
    ));
    cases.push((
        "keybinds value wrong type",
        Box::new(|v| v["keybinds"] = json!({"quit": 1})),
    ));
    cases.push((
        "keybinds value empty",
        Box::new(|v| v["keybinds"] = json!({"quit": ""})),
    ));
    cases.push((
        "extensions_enabled wrong type",
        Box::new(|v| v["extensions_enabled"] = json!(1)),
    ));
    cases.push((
        "extensions_enabled value wrong type",
        Box::new(|v| v["extensions_enabled"] = json!({"x": 1})),
    ));
    cases.push((
        "mcp_enabled wrong type",
        Box::new(|v| v["mcp_enabled"] = json!(1)),
    ));
    cases.push((
        "mcp_enabled value wrong type",
        Box::new(|v| v["mcp_enabled"] = json!({"x": "yes"})),
    ));
    cases.push((
        "web_search wrong type",
        Box::new(|v| v["web_search"] = json!(1)),
    ));
    cases.push((
        "web_search providers missing",
        Box::new(|v| {
            v["web_search"].as_object_mut().unwrap().remove("providers");
        }),
    ));
    cases.push((
        "web_search providers wrong type",
        Box::new(|v| v["web_search"]["providers"] = json!("x")),
    ));
    cases.push((
        "web_search providers empty",
        Box::new(|v| v["web_search"]["providers"] = json!([])),
    ));
    cases.push((
        "web_search provider wrong type",
        Box::new(|v| v["web_search"]["providers"] = json!([1])),
    ));
    cases.push((
        "web_search provider empty",
        Box::new(|v| v["web_search"]["providers"] = json!([""])),
    ));
    cases.push((
        "tinyfish env missing",
        Box::new(|v| {
            v["web_search"]
                .as_object_mut()
                .unwrap()
                .remove("tinyfish_key_env");
        }),
    ));
    cases.push((
        "tinyfish env empty",
        Box::new(|v| v["web_search"]["tinyfish_key_env"] = json!("")),
    ));
    cases.push((
        "parallel env empty",
        Box::new(|v| v["web_search"]["parallel_key_env"] = json!("")),
    ));
    cases.push((
        "max_results wrong type",
        Box::new(|v| v["web_search"]["max_results"] = json!("6")),
    ));
    cases.push((
        "max_results missing",
        Box::new(|v| {
            v["web_search"]
                .as_object_mut()
                .unwrap()
                .remove("max_results");
        }),
    ));
    cases.push((
        "max_results zero",
        Box::new(|v| v["web_search"]["max_results"] = json!(0)),
    ));
    cases.push(("model wrong type", Box::new(|v| v["model"] = json!(1))));
    cases.push(("model empty", Box::new(|v| v["model"] = json!(""))));
    cases.push((
        "share_url wrong type",
        Box::new(|v| v["share_url"] = json!(1)),
    ));
    cases.push(("share_url empty", Box::new(|v| v["share_url"] = json!(""))));

    let jobs: Vec<(&str, String)> = cases
        .into_iter()
        .map(|(label, mutate)| {
            let mut value = valid.clone();
            mutate(&mut value);
            (label, value.to_string())
        })
        .collect();
    let results: Vec<(&str, bool, String)> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .into_iter()
            .map(|(label, text)| {
                scope.spawn(move || {
                    let path = temp_file(label, &text);
                    let (ok, out) = run_lean(&settings_lean(), Some(&path));
                    (label, ok, out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (label, ok, out) in results {
        assert!(!ok, "{label}: expected fail, got: {out}");
        assert!(out.contains("LEAN_FAIL"), "{label}: {out}");
    }
}
