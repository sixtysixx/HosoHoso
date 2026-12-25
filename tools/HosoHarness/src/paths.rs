//! Filesystem layout for HosoHarness user data and project-local resources.

use std::fs;
use std::path::{Path, PathBuf};

/// Override with `HOSO_HARNESS_HOME` for tests or portable installs.
pub fn home() -> PathBuf {
    if let Ok(v) = std::env::var("HOSO_HARNESS_HOME") {
        if !v.trim().is_empty() {
            return PathBuf::from(v);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".hosoharness")
}

pub fn ensure_dirs() -> std::io::Result<()> {
    for p in [
        home(),
        sessions_root(),
        themes_dir(),
        skills_dir(),
        extensions_dir(),
        cache_dir(),
        plugins_dir(),
    ] {
        fs::create_dir_all(p)?;
    }
    Ok(())
}

pub fn project_dir(cwd: &Path) -> PathBuf {
    cwd.join(".hoso")
}

pub fn project_sessions_dir() -> PathBuf {
    home().join("sessions")
}

/// Sessions are grouped per working directory, mirroring Pi's layout.
pub fn session_dir_for(cwd: &Path) -> PathBuf {
    sessions_root().join(slug_for_cwd(cwd))
}

pub fn sessions_root() -> PathBuf {
    home().join("sessions")
}

pub fn slug_for_cwd(cwd: &Path) -> String {
    let s = cwd.to_string_lossy().to_string();
    let s = s.trim_start_matches(['/', '\\']);
    let mut out = String::from("--");
    for ch in s.chars() {
        // Keep the slug filesystem-safe on every platform (Windows forbids
        // `?`, `:`, `*` etc., which verbatim paths would otherwise leak in).
        match ch {
            '/' | '\\' | ':' => out.push('-'),
            c if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' => out.push(c),
            _ => out.push('-'),
        }
    }
    out.push_str("--");
    out
}

/// Strip the `\\?\` verbatim prefix that `std::fs::canonicalize` adds on Windows.
pub fn strip_verbatim(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix("\\\\?\\") {
        PathBuf::from(rest)
    } else {
        p
    }
}

/// Canonicalize a directory, removing platform verbatim prefixes.
pub fn canonicalize_dir(p: &Path) -> PathBuf {
    strip_verbatim(std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
}

pub fn themes_dir() -> PathBuf {
    home().join("themes")
}

pub fn skills_dir() -> PathBuf {
    home().join("skills")
}

pub fn extensions_dir() -> PathBuf {
    home().join("extensions")
}

pub fn plugins_dir() -> PathBuf {
    home().join("plugins")
}

pub fn cache_dir() -> PathBuf {
    home().join("cache")
}

pub fn snapshots_git_dir() -> PathBuf {
    home().join("snapshots.git")
}

pub fn settings_path() -> PathBuf {
    home().join("settings.json")
}

pub fn models_path() -> PathBuf {
    home().join("models.json")
}

pub fn mcp_path() -> PathBuf {
    home().join("mcp.json")
}

pub fn keybinds_path() -> PathBuf {
    home().join("keybinds.json")
}

pub fn trust_path() -> PathBuf {
    home().join("trust.json")
}

pub fn auth_path() -> PathBuf {
    home().join("auth.json")
}

pub fn changelog_path() -> PathBuf {
    home().join("CHANGELOG.md")
}

/// Project-local resource roots (only honoured when the project is trusted).
pub fn project_paths(cwd: &Path) -> ProjectPaths {
    let base = project_dir(cwd);
    ProjectPaths {
        base: base.clone(),
        mcp: base.join("mcp.json"),
        skills: base.join("skills"),
        themes: base.join("themes"),
        extensions: base.join("extensions"),
        settings: base.join("settings.json"),
    }
}

#[derive(Debug, Clone)]
pub struct ProjectPaths {
    pub base: PathBuf,
    pub mcp: PathBuf,
    pub skills: PathBuf,
    pub themes: PathBuf,
    pub extensions: PathBuf,
    pub settings: PathBuf,
}

/// Context markdown files discovered in the working directory and its ancestors.
pub const CONTEXT_FILES: &[&str] = &[
    "AGENTS.md",
    "CLAUDE.md",
    "DESIGN.md",
    "design.md",
    "ARCHITECTURE.md",
    "CONTRIBUTING.md",
    "STYLE.md",
    "conventions.md",
    "HOSO.md",
    "agents.md",
];
