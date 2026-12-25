//! Context markdown files: `AGENTS.md`, `DESIGN.md`, `CLAUDE.md` and friends.
//!
//! Files are discovered in the working directory and its ancestors (stopping
//! at the repository root) so nested instructions stay in scope. Each file is
//! included in the system prompt with a visible path header.

use std::path::{Path, PathBuf};

use crate::paths;

#[derive(Debug, Clone)]
pub struct ContextFile {
    pub path: PathBuf,
    pub content: String,
}

impl ContextFile {
    pub fn display_path(&self, cwd: &Path) -> String {
        self.path
            .strip_prefix(cwd)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| self.path.to_string_lossy().replace('\\', "/"))
    }
    pub fn tokens(&self) -> u64 {
        crate::types::estimate_tokens(&self.content)
    }
}

/// Find context markdown files from `cwd` up to the repo root (or home).
pub fn discover(cwd: &Path) -> Vec<ContextFile> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut cur = Some(cwd.to_path_buf());
    let home = dirs::home_dir();
    while let Some(d) = cur {
        dirs.push(d.clone());
        if d.join(".git").exists() {
            break;
        }
        if Some(&d) == home.as_ref() {
            break;
        }
        cur = d.parent().map(|p| p.to_path_buf());
    }
    dirs.reverse(); // top-most first so closest instructions come last

    let mut out = Vec::new();
    let mut seen: Vec<PathBuf> = Vec::new();
    for d in dirs {
        for name in paths::CONTEXT_FILES {
            let candidate = d.join(name);
            if !candidate.is_file() {
                continue;
            }
            let canon = std::fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone());
            if seen.contains(&canon) {
                continue;
            }
            if let Ok(content) = std::fs::read_to_string(&candidate) {
                seen.push(canon);
                out.push(ContextFile {
                    path: candidate,
                    content,
                });
            }
        }
    }
    // de-duplicate by canonical path while preserving order, and merge
    out
}

/// Render the context section of the system prompt.
pub fn render_section(cwd: &Path, files: &[ContextFile]) -> String {
    if files.is_empty() {
        return String::new();
    }
    let mut s = String::from("\n# Project context files\n\n");
    s.push_str(
        "The following files live in the working tree. Follow the instructions they contain; \
         nearer files override more distant ones.\n",
    );
    for f in files {
        s.push_str(&format!(
            "\n<context-file path=\"{}\">\n{}\n</context-file>\n",
            f.display_path(cwd),
            f.content.trim_end()
        ));
    }
    s
}
