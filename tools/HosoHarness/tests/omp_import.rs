//! Tests for importing an oh-my-pi (`.omp/agent`) workspace.

use std::fs;
use std::path::{Path, PathBuf};

use hosoharness::config::{Settings, ThinkingLevel};
use hosoharness::omp_import::{ImportOptions, import_agent_dir_with};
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
    fs::write(path, body + "\n").unwrap();
}

fn sample_omp_fixture(home: &Path) -> (PathBuf, PathBuf) {
    let src = home.join("omp-agent");
    let project = home.join("project");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(&project).unwrap();

    // Providers: custom-providers.json + auth file + models.yaml.
    fs::write(
        src.join("custom-providers.json"),
        serde_json::to_string_pretty(&json!({
            "providers": {
                "custom.test": {
                    "baseUrl": "https://api.test.example/v1",
                    "api": "openai-completions",
                    "models": [
                        { "id": "model-a", "contextWindow": 200000, "maxTokens": 8192, "reasoning": true },
                        { "id": "model-vision", "input": ["text", "image"] }
                    ]
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        src.join("custom-providers-auth.json"),
        serde_json::to_string_pretty(&json!({
            "custom.test": { "type": "api_key", "key": "test-secret-key" }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        src.join("models.yaml"),
        "providers:\n  yamltest:\n    baseUrl: https://yaml.example/v1\n    api: openai-completions\n    apiKey: yaml-key\n  localtest:\n    baseUrl: http://127.0.0.1:9999/v1\n    api: openai-completions\n    auth: none\n",
    )
    .unwrap();

    // MCP.
    fs::write(
        src.join("mcp.json"),
        serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "demo": { "command": "python", "args": ["server.py"], "enabled": true, "exposure": "deferred" }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Skill + rule.
    let skill_dir = src.join("managed-skills").join("demo-skill");
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: demo-skill\ndescription: Demo skill\n---\n\nDo the demo thing.\n",
    )
    .unwrap();
    fs::create_dir_all(src.join("rules")).unwrap();
    fs::write(
        src.join("rules").join("rule.md"),
        "---\nname: rule\n---\nUse bun.\n",
    )
    .unwrap();

    // config.yml.
    fs::write(
        src.join("config.yml"),
        "modelRoles:\n  default: custom.test/model-a\ncompaction:\n  thresholdPercent: 55\n  enabled: true\ndefaultThinkingLevel: high\n",
    )
    .unwrap();

    // Blob referenced by an image block.
    fs::create_dir_all(src.join("blobs")).unwrap();
    let hash = "a".repeat(64);
    fs::write(src.join("blobs").join(&hash), b"PNGDATA").unwrap();

    // omp session: title prelude, session header, model/thinking changes,
    // messages with thinking + toolCall + toolResult + image, title_change,
    // an unrelated custom entry, compaction and a final user message.
    let sid = "01a0bcc8-1d53-748f-919e-d31aed1e1063";
    let session_path = src
        .join("sessions")
        .join("--project--")
        .join(format!("2026-09-20T03-07-06-451Z_{sid}.jsonl"));
    let cwd = project.to_string_lossy().to_string();
    let lines = vec![
        json!({"type": "title", "v": 1, "title": "", "updatedAt": "2026-09-20T03:07:06.451Z"}),
        json!({"type": "session", "version": 3, "id": sid, "timestamp": "2026-09-20T03:07:06.451Z", "cwd": cwd}),
        json!({"type": "model_change", "id": "m1", "parentId": null, "timestamp": "2026-09-20T03:07:06.500Z", "model": "custom.test/model-a"}),
        json!({"type": "thinking_level_change", "id": "th1", "parentId": "m1", "timestamp": "2026-09-20T03:07:06.600Z", "thinkingLevel": "high", "configured": "auto"}),
        json!({"type": "message", "id": "u1", "parentId": "th1", "timestamp": "2026-09-20T03:07:10.000Z", "message": {
            "role": "user",
            "content": [
                {"type": "text", "text": "look at this"},
                {"type": "image", "data": format!("blob:sha256:{hash}"), "mimeType": "image/png"}
            ]
        }}),
        json!({"type": "message", "id": "a1", "parentId": "u1", "timestamp": "2026-09-20T03:07:11.000Z", "message": {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "thinking hard"},
                {"type": "toolCall", "id": "call_1", "name": "read_file", "arguments": {"path": "a.txt"}}
            ]
        }}),
        json!({"type": "custom", "id": "c1", "parentId": "a1", "timestamp": "2026-09-20T03:07:12.000Z", "customType": "tool_execution_start", "data": {"tool": "read_file"}}),
        json!({"type": "message", "id": "t1", "parentId": "c1", "timestamp": "2026-09-20T03:07:13.000Z", "message": {
            "role": "toolResult", "toolCallId": "call_1", "toolName": "read_file",
            "content": [{"type": "text", "text": "hello"}], "isError": false
        }}),
        json!({"type": "title_change", "id": "tc1", "parentId": "t1", "timestamp": "2026-09-20T03:07:14.000Z", "title": "Renamed omp session", "source": "auto"}),
        json!({"type": "model_usage", "id": "mu1", "parentId": "tc1", "timestamp": "2026-09-20T03:07:14.500Z", "model": "custom.test/model-a"}),
        json!({"type": "compaction", "id": "cp1", "parentId": "mu1", "timestamp": "2026-09-20T03:07:15.000Z", "summary": "Earlier work summary", "tokensBefore": 1234}),
        json!({"type": "message", "id": "u2", "parentId": "cp1", "timestamp": "2026-09-20T03:07:16.000Z", "message": {
            "role": "user", "content": [{"type": "text", "text": "next"}]
        }}),
    ];
    write_jsonl(&session_path, &lines);
    (src, project)
}

#[test]
fn imports_omp_workspace_resources_and_sessions() {
    let home = temp_home("omp-import");
    let (src, project) = sample_omp_fixture(&home);
    let report = import_agent_dir_with(&src, ImportOptions::default()).unwrap();
    assert_eq!(report.providers, 3, "custom + 2 yaml providers");
    assert_eq!(report.auth_keys, 2);
    assert_eq!(report.mcp_servers, 1);
    assert_eq!(report.skills, 1);
    assert_eq!(report.rules_skipped, 1);
    assert_eq!(report.sessions, 1);
    assert_eq!(report.sessions_skipped, 0);
    assert!(
        report.session_errors.is_empty(),
        "{:?}",
        report.session_errors
    );

    // Providers + auth.
    let models: Value =
        serde_json::from_str(&fs::read_to_string(paths::models_path()).unwrap()).unwrap();
    let provs = models["providers"].as_object().unwrap();
    assert_eq!(
        provs["custom.test"]["baseUrl"],
        "https://api.test.example/v1"
    );
    assert_eq!(provs["custom.test"]["models"][0]["id"], "model-a");
    assert_eq!(provs["custom.test"]["models"][0]["contextWindow"], 200000);
    assert_eq!(provs["custom.test"]["models"][1]["vision"], true);
    assert_eq!(provs["yamltest"]["baseUrl"], "https://yaml.example/v1");
    assert_eq!(provs["localtest"]["local"], true);
    let auth = hosoharness::config::AuthStore::load();
    assert_eq!(
        auth.get("custom.test").map(String::as_str),
        Some("test-secret-key")
    );
    assert_eq!(auth.get("yamltest").map(String::as_str), Some("yaml-key"));

    // MCP.
    let mcp = hosoharness::mcp::McpFile::load(&paths::mcp_path()).unwrap();
    assert_eq!(mcp.servers["demo"].exposure.as_deref(), Some("deferred"));
    assert_eq!(mcp.servers["demo"].command.as_deref(), Some("python"));

    // Skill.
    let skills = hosoharness::skills::discover(&project, false);
    assert!(
        skills.iter().any(|s| s.name == "demo-skill"),
        "skills: {skills:?}"
    );

    // Settings.
    let settings = Settings::load();
    assert_eq!(settings.model.as_deref(), Some("custom.test/model-a"));
    assert_eq!(settings.thinking, ThinkingLevel::High);
    assert_eq!(settings.compact_threshold_percent, 55);

    // Session conversion.
    let dir = paths::session_dir_for(&project);
    let files: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
        .collect();
    assert_eq!(files.len(), 1);
    let session = Session::load(&files[0]).unwrap();
    assert_eq!(session.header.id, "01a0bcc8-1d53-748f-919e-d31aed1e1063");
    assert_eq!(session.header.name.as_deref(), Some("Renamed omp session"));
    assert_eq!(
        session.current_model().as_deref(),
        Some("custom.test/model-a")
    );
    assert_eq!(session.current_thinking().as_deref(), Some("high"));
    assert!(session.entries.iter().any(|e| e.kind == "compaction" && e.summary.as_deref() == Some("Earlier work summary")));
    assert!(
        session
            .entries
            .iter()
            .all(|e| e.id != "mu1" && e.id != "c1"),
        "unmodelled entries are skipped"
    );

    // Active branch replays compaction: summary + final user message.
    let msgs = session.messages_for(false);
    assert_eq!(msgs.len(), 2, "msgs: {msgs:?}");
    assert_eq!(msgs[0].role, Role::System);
    assert!(msgs[0].text().contains("Earlier work summary"));
    assert_eq!(msgs[1].role, Role::User);
    assert_eq!(msgs[1].text(), "next");

    // Full message content converted correctly before compaction.
    let entries: Vec<_> = session
        .entries
        .iter()
        .filter_map(|e| e.message.clone())
        .collect();
    let user = entries
        .iter()
        .find(|m| m.role == Role::User && m.text() == "look at this")
        .unwrap();
    let image = user
        .content
        .iter()
        .find_map(|b| match b {
            ContentBlock::Image { media_type, data } => Some((media_type.clone(), data.clone())),
            _ => None,
        })
        .expect("image block");
    assert_eq!(image.0, "image/png");
    assert_eq!(image.1, hosoharness::attachments::base64(b"PNGDATA"));

    let assistant = entries.iter().find(|m| m.role == Role::Assistant).unwrap();
    assert!(
        assistant.content.iter().any(
            |b| matches!(b, ContentBlock::Thinking { thinking } if thinking == "thinking hard")
        )
    );
    assert!(assistant.content.iter().any(|b| matches!(
        b,
        ContentBlock::ToolUse { id, name, input } if id == "call_1" && name == "read_file" && input["path"] == "a.txt"
    )));

    let tool = entries.iter().find(|m| m.role == Role::Tool).unwrap();
    assert!(tool.content.iter().any(|b| matches!(
        b,
        ContentBlock::ToolResult { tool_use_id, content, is_error: false } if tool_use_id == "call_1" && content == "hello"
    )));
}

#[test]
fn import_session_auto_detects_omp_jsonl() {
    let home = temp_home("omp-single");
    let (src, project) = sample_omp_fixture(&home);
    let omp_file = src
        .join("sessions")
        .join("--project--")
        .join("2026-09-20T03-07-06-451Z_01a0bcc8-1d53-748f-919e-d31aed1e1063.jsonl");
    assert!(hosoharness::omp_import::looks_like_omp_session(&omp_file));
    let session = import_session(&omp_file).unwrap();
    assert_eq!(session.header.id, "01a0bcc8-1d53-748f-919e-d31aed1e1063");
    assert_eq!(
        session.current_model().as_deref(),
        Some("custom.test/model-a")
    );
    let dest_dir = paths::session_dir_for(&project);
    assert!(
        fs::read_dir(dest_dir).unwrap().flatten().any(|e| e
            .path()
            .extension()
            .and_then(|s| s.to_str())
            == Some("jsonl"))
    );
}
