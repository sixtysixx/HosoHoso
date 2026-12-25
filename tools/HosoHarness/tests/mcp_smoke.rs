//! MCP client smoke test against a tiny Python stdio server.
//!
//! Skips silently when python is not available on PATH.

use std::path::PathBuf;

use hosoharness::config::Settings;
use hosoharness::mcp::{McpClient, McpRegistry, McpServerConfig, parse_tool_name};

fn python() -> Option<&'static str> {
    for candidate in ["python", "python3"] {
        if std::process::Command::new(candidate)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(candidate);
        }
    }
    None
}

fn script_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mock_mcp_server.py")
}

#[test]
fn stdio_mcp_server_lists_and_calls_tools() {
    let Some(py) = python() else {
        eprintln!("skipping MCP smoke test: python not found");
        return;
    };
    let cfg = McpServerConfig {
        command: Some(py.to_string()),
        args: vec![script_path().to_string_lossy().to_string()],
        enabled: Some(true),
        exposure: Some("direct".into()),
        ..Default::default()
    };
    let mut client = McpClient::connect("mock", &cfg).expect("connect");
    assert!(client.connected);
    assert_eq!(client.protocol_version, "2025-06-18");
    assert!(client.server_info.contains("mock-mcp"));
    let names: Vec<&str> = client.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, vec!["echo", "add"]);

    let echoed = client
        .call_tool("echo", &serde_json::json!({"text": "hello mcp"}))
        .unwrap();
    assert_eq!(echoed, "hello mcp");
    let sum = client
        .call_tool("add", &serde_json::json!({"a": 2, "b": 3}))
        .unwrap();
    assert_eq!(sum, "5");
    // unknown tool surfaces an error
    assert!(client.call_tool("nope", &serde_json::json!({})).is_err());
    client.close();
}

#[test]
fn registry_exposes_mcp_tools_and_dispatches() {
    let Some(py) = python() else {
        eprintln!("skipping MCP registry test: python not found");
        return;
    };
    let home = std::env::temp_dir().join(format!("hoso-mcp-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&home).unwrap();
    unsafe {
        std::env::set_var("HOSO_HARNESS_HOME", &home);
    }
    let mcp_file = serde_json::json!({
        "mcpServers": {
            "mock": {
                "command": py,
                "args": [script_path().to_string_lossy()],
                "enabled": true,
                "exposure": "direct"
            },
            "deferred": {
                "command": py,
                "args": [script_path().to_string_lossy()],
                "enabled": true,
                "exposure": "deferred"
            }
        }
    });
    std::fs::write(home.join("mcp.json"), mcp_file.to_string()).unwrap();

    let settings = Settings::default();
    let mut reg = McpRegistry::new();
    reg.connect_all(&home, &settings, false);
    assert!(reg.errors.is_empty(), "errors: {:?}", reg.errors);
    assert_eq!(reg.clients.len(), 2);

    let specs = reg.tool_specs();
    let names: Vec<String> = specs.iter().map(|s| s.name.clone()).collect();
    assert!(names.contains(&"mcp__mock__echo".to_string()));
    assert!(names.contains(&"mcp__mock__add".to_string()));
    // deferred server exposes a single invoke tool
    assert!(names.contains(&"mcp__deferred__invoke".to_string()));
    assert!(!names.contains(&"mcp__deferred__echo".to_string()));

    let (server, tool) = parse_tool_name("mcp__mock__echo").unwrap();
    assert_eq!(server, "mock");
    assert_eq!(tool, "echo");
    let out = reg
        .call("mock", "echo", &serde_json::json!({"text": "via registry"}))
        .unwrap();
    assert_eq!(out, "via registry");
    let out = reg
        .call(
            "deferred",
            "invoke",
            &serde_json::json!({"tool": "add", "arguments": {"a": 4, "b": 6}}),
        )
        .unwrap();
    assert_eq!(out, "10");

    // disabling drops the connection
    let mut settings2 = settings.clone();
    reg.set_enabled("mock", &mut settings2, false);
    assert!(!reg.clients.contains_key("mock"));
    assert!(
        reg.tool_specs()
            .iter()
            .all(|s| !s.name.starts_with("mcp__mock__"))
    );
}
