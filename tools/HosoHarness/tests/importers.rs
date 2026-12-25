//! Tests for Claude Code and Codex session importers.

use std::fs;
use std::path::{Path, PathBuf};

use hosoharness::claude_import::import_claude_dir_with;
use hosoharness::codex_import::import_codex_dir_with;
use hosoharness::omp_import::ImportOptions;
use hosoharness::paths;
use hosoharness::session::{Session, import_session};
use hosoharness::types::{ContentBlock, Role};
use serde_json::{Value, json};

fn temp_home(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("hoso-test-{tag}-{}", uuid::Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();
    // SAFETY: tests run serially with isolated homes.
    unsafe { std::env::set_var("HOSO_HARNESS_HOME", &dir) };
    paths::ensure_dirs().unwrap();
    dir
}

fn write_jsonl(path: &Path, lines: &[Value]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let body: String = lines
        .iter()
        .map(|v| serde_json::to_string(v).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(path, body).unwrap();
}

#[test]
fn imports_claude_code_session_and_skills() {
    let _home = temp_home("claude");
    let project = std::env::temp_dir().join("hoso-claude-proj");
    let src =
        std::env::temp_dir().join(format!("hoso-claude-src-{}", uuid::Uuid::new_v4().simple()));
    let skill = src.join("skills/demo");
    fs::create_dir_all(&skill).unwrap();
    fs::write(
        skill.join("SKILL.md"),
        "---\nname: demo\ndescription: demo skill\n---\nbody\n",
    )
    .unwrap();

    let file = src.join("projects/project/abc.jsonl");
    write_jsonl(
        &file,
        &[
            json!({"type":"summary","summary":"Claude demo"}),
            json!({"type":"user","uuid":"u1","parentUuid":null,"sessionId":"claude-1","cwd":project.to_string_lossy(),
            "timestamp":"2026-10-01T10:00:00Z","message":{"role":"user","content":"hello"}}),
            json!({"type":"assistant","uuid":"a1","parentUuid":"u1","sessionId":"claude-1",
            "timestamp":"2026-10-01T10:00:01Z","message":{"role":"assistant","model":"claude-sonnet-4-5","content":[
                {"type":"thinking","thinking":"hmm"},
                {"type":"text","text":"hi"},
                {"type":"tool_use","id":"call_1","name":"read_file","input":{"path":"a.txt"}}
            ]}}),
            json!({"type":"user","uuid":"u2","parentUuid":"a1","sessionId":"claude-1",
            "timestamp":"2026-10-01T10:00:02Z","message":{"role":"user","content":[
                {"type":"tool_result","tool_use_id":"call_1","content":"data","is_error":false}
            ]}}),
        ],
    );

    assert!(hosoharness::claude_import::looks_like_claude_session(&file));
    let report = import_claude_dir_with(&src, ImportOptions::default()).unwrap();
    assert_eq!(report.sessions, 1, "errors: {:?}", report.errors);
    assert_eq!(report.skills, 1);

    let dir = paths::session_dir_for(&project);
    let stored = fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .next()
        .unwrap();
    let session = Session::load(&stored).unwrap();
    assert_eq!(session.header.id, "claude-1");
    assert_eq!(session.header.name.as_deref(), Some("Claude demo"));
    assert_eq!(session.header.model.as_deref(), Some("claude-sonnet-4-5"));
    let msgs: Vec<_> = session
        .entries
        .iter()
        .filter_map(|e| e.message.clone())
        .collect();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].role, Role::User);
    assert!(
        msgs[1]
            .content
            .iter()
            .any(|b| matches!(b, ContentBlock::Thinking { thinking } if thinking == "hmm"))
    );
    assert!(msgs[1].content.iter().any(|b| matches!(b, ContentBlock::ToolUse { id, name, .. } if id == "call_1" && name == "read_file")));
    assert_eq!(msgs[2].role, Role::Tool);
    assert!(msgs[2].content.iter().any(|b| matches!(b, ContentBlock::ToolResult { tool_use_id, content, .. } if tool_use_id == "call_1" && content == "data")));
}

#[test]
fn imports_codex_rollout_session() {
    let _home = temp_home("codex");
    let project = std::env::temp_dir().join("hoso-codex-proj");
    let src =
        std::env::temp_dir().join(format!("hoso-codex-src-{}", uuid::Uuid::new_v4().simple()));
    let file = src.join("sessions/2026/10/01/rollout-1.jsonl");
    write_jsonl(
        &file,
        &[
            json!({"timestamp":"2026-10-01T10:00:00Z","type":"session_meta","payload":{"id":"codex-1","cwd":project.to_string_lossy(),"timestamp":"2026-10-01T10:00:00Z","model":"gpt-5-codex"}}),
            json!({"timestamp":"2026-10-01T10:00:01Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"fix it"}]}}),
            json!({"timestamp":"2026-10-01T10:00:02Z","type":"response_item","payload":{"type":"reasoning","summary":[{"type":"summary_text","text":"thinking"}]}}),
            json!({"timestamp":"2026-10-01T10:00:03Z","type":"response_item","payload":{"type":"function_call","name":"shell","arguments":"{\"cmd\":\"ls\"}","call_id":"c1"}}),
            json!({"timestamp":"2026-10-01T10:00:04Z","type":"response_item","payload":{"type":"function_call_output","call_id":"c1","output":"ok"}}),
            json!({"timestamp":"2026-10-01T10:00:05Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}}),
        ],
    );

    assert!(hosoharness::codex_import::looks_like_codex_session(&file));
    let report = import_codex_dir_with(&src, ImportOptions::default()).unwrap();
    assert_eq!(report.sessions, 1, "errors: {:?}", report.errors);

    let session = import_session(&file).unwrap();
    assert_eq!(session.header.id, "codex-1");
    assert_eq!(session.header.model.as_deref(), Some("gpt-5-codex"));
    let msgs: Vec<_> = session
        .entries
        .iter()
        .filter_map(|e| e.message.clone())
        .collect();
    assert_eq!(msgs.len(), 5);
    assert_eq!(msgs[0].role, Role::User);
    assert!(msgs[2].content.iter().any(|b| matches!(b, ContentBlock::ToolUse { id, name, input } if id == "c1" && name == "shell" && input["cmd"] == "ls")));
    assert!(msgs[3].content.iter().any(|b| matches!(b, ContentBlock::ToolResult { tool_use_id, content, .. } if tool_use_id == "c1" && content == "ok")));
    assert_eq!(msgs[4].role, Role::Assistant);
    assert_eq!(msgs[4].text(), "done");
}
