//! Filesystem and shell tools available to the model.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Result, anyhow, bail};

use crate::paths;

const MAX_OUTPUT_CHARS: usize = 40_000;
const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".next",
    ".hoso",
    "vendor",
    ".idea",
    ".vscode",
    "out",
    ".research",
];

pub fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}\n…[truncated {} chars]", s.chars().count() - max)
}

/// Resolve a user-supplied path against the working directory.
/// Absolute paths are honoured (explicit scope); relative paths stay inside cwd.
pub fn resolve(cwd: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(raw)
    }
}

pub fn read_file(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let path = arg_str(args, "path")?;
    let p = resolve(cwd, &path);
    let content =
        std::fs::read_to_string(&p).map_err(|e| anyhow!("cannot read {}: {e}", p.display()))?;
    let offset = args
        .get("offset")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as usize;
    let limit = args
        .get("limit")
        .and_then(|v| v.as_u64())
        .unwrap_or(400)
        .max(1) as usize;
    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let start = (offset - 1).min(total);
    let end = (start + limit).min(total);
    let mut out = String::new();
    for (i, line) in lines[start..end].iter().enumerate() {
        out.push_str(&format!("{:>5}  {}\n", start + i + 1, line));
    }
    if out.is_empty() {
        out.push_str("<empty file>\n");
    }
    if end < total {
        out.push_str(&format!("… {} more lines (total {total})\n", total - end));
    }
    Ok(truncate(&out, MAX_OUTPUT_CHARS))
}

pub fn write_file(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let path = arg_str(args, "path")?;
    let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
    let p = resolve(cwd, &path);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let existed = p.exists();
    std::fs::write(&p, content)?;
    Ok(format!(
        "{} {} ({} bytes, {} lines)",
        if existed { "updated" } else { "created" },
        p.display(),
        content.len(),
        content.lines().count()
    ))
}

pub fn edit_file(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let path = arg_str(args, "path")?;
    let old = arg_str(args, "old_string")?;
    let new = args
        .get("new_string")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let replace_all = args
        .get("replace_all")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let p = resolve(cwd, &path);
    let content =
        std::fs::read_to_string(&p).map_err(|e| anyhow!("cannot read {}: {e}", p.display()))?;
    if old.is_empty() {
        bail!("old_string must not be empty");
    }
    let count = content.matches(&old).count();
    if count == 0 {
        bail!("old_string not found in {}", p.display());
    }
    if count > 1 && !replace_all {
        bail!(
            "old_string occurs {count} times in {}; provide more context or set replace_all",
            p.display()
        );
    }
    let updated = if replace_all {
        content.replace(&old, new)
    } else {
        content.replacen(&old, new, 1)
    };
    std::fs::write(&p, &updated)?;
    Ok(format!(
        "edited {} ({} replacement(s))",
        p.display(),
        if replace_all { count } else { 1 }
    ))
}

pub fn list_dir(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let raw = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let depth = args
        .get("depth")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .clamp(1, 4) as usize;
    let root = resolve(cwd, raw);
    let mut out = String::new();
    walk_list(&root, &root, depth, 0, &mut out)?;
    Ok(truncate(&out, MAX_OUTPUT_CHARS))
}

fn walk_list(
    root: &Path,
    dir: &Path,
    max_depth: usize,
    depth: usize,
    out: &mut String,
) -> Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| anyhow!("cannot list {}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for e in entries {
        let name = e
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if e.is_dir() && SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        let rel = e
            .strip_prefix(root)
            .unwrap_or(&e)
            .to_string_lossy()
            .replace('\\', "/");
        if e.is_dir() {
            out.push_str(&format!("{rel}/\n"));
            if depth < max_depth {
                walk_list(root, &e, max_depth, depth + 1, out)?;
            }
        } else {
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            out.push_str(&format!("{rel}  ({size} B)\n"));
        }
    }
    Ok(())
}

pub fn glob(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let pattern = arg_str(args, "pattern")?;
    let base = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let root = resolve(cwd, base);
    let mut files = Vec::new();
    collect_files(&root, &mut files, 0);
    let mut matches: Vec<String> = Vec::new();
    for f in files {
        let rel = f
            .strip_prefix(&root)
            .unwrap_or(&f)
            .to_string_lossy()
            .replace('\\', "/");
        if glob_match(&pattern, &rel) {
            matches.push(rel);
        }
        if matches.len() >= 500 {
            break;
        }
    }
    if matches.is_empty() {
        return Ok(format!(
            "no files match `{pattern}` under {}",
            root.display()
        ));
    }
    matches.sort();
    Ok(matches.join("\n"))
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 12 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if p.is_dir() {
            if SKIP_DIRS.contains(&name.as_str()) || name.starts_with('.') && name != ".github" {
                continue;
            }
            collect_files(&p, out, depth + 1);
        } else {
            out.push(p);
        }
        if out.len() > 20_000 {
            return;
        }
    }
}

/// Glob matcher supporting `**`, `*`, `?` and character classes.
pub fn glob_match(pattern: &str, path: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = path.chars().collect();
    match_seg(&pat, &txt)
}

fn match_seg(pat: &[char], txt: &[char]) -> bool {
    if pat.is_empty() {
        return txt.is_empty();
    }
    match pat[0] {
        '*' => {
            let is_globstar = pat.len() > 1 && pat[1] == '*';
            if is_globstar {
                let mut rest = &pat[2..];
                if !rest.is_empty() && rest[0] == '/' {
                    rest = &rest[1..];
                    if match_seg(rest, txt) {
                        return true;
                    }
                }
                for i in 0..=txt.len() {
                    if match_seg(rest, &txt[i..]) {
                        return true;
                    }
                }
                false
            } else {
                // single star: does not cross '/'
                for i in 0..=txt.len() {
                    if match_seg(&pat[1..], &txt[i..]) {
                        return true;
                    }
                    if i < txt.len() && txt[i] == '/' {
                        break;
                    }
                }
                false
            }
        }
        '?' => !txt.is_empty() && txt[0] != '/' && match_seg(&pat[1..], &txt[1..]),
        '[' => {
            if txt.is_empty() {
                return false;
            }
            let end = match pat.iter().position(|c| *c == ']') {
                Some(e) => e,
                None => return pat[0] == txt[0] && match_seg(&pat[1..], &txt[1..]),
            };
            let set: String = pat[1..end].iter().collect();
            let negate = set.starts_with('!') || set.starts_with('^');
            let set = if negate { &set[1..] } else { &set[..] };
            let mut hit = false;
            let chars: Vec<char> = set.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                if i + 2 < chars.len() && chars[i + 1] == '-' {
                    if txt[0] >= chars[i] && txt[0] <= chars[i + 2] {
                        hit = true;
                    }
                    i += 3;
                } else {
                    if chars[i] == txt[0] {
                        hit = true;
                    }
                    i += 1;
                }
            }
            if hit == negate {
                return false;
            }
            match_seg(&pat[end + 1..], &txt[1..])
        }
        c => !txt.is_empty() && txt[0] == c && match_seg(&pat[1..], &txt[1..]),
    }
}

pub fn grep(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let pattern = arg_str(args, "pattern")?;
    let base = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
    let file_glob = args
        .get("glob")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let ignore_case = args
        .get("ignore_case")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let root = resolve(cwd, base);
    let mut files = Vec::new();
    if root.is_file() {
        files.push(root.clone());
    } else {
        collect_files(&root, &mut files, 0);
    }
    let needle = if ignore_case {
        pattern.to_lowercase()
    } else {
        pattern.clone()
    };
    let mut out = String::new();
    let mut count = 0usize;
    for f in files {
        let rel = f
            .strip_prefix(&root)
            .unwrap_or(&f)
            .to_string_lossy()
            .replace('\\', "/");
        if let Some(g) = &file_glob {
            if !glob_match(g, &rel)
                && !glob_match(g, f.file_name().and_then(|s| s.to_str()).unwrap_or(""))
            {
                continue;
            }
        }
        let Ok(content) = std::fs::read_to_string(&f) else {
            continue;
        };
        if content.len() > 4_000_000 {
            continue;
        }
        for (i, line) in content.lines().enumerate() {
            let hay = if ignore_case {
                line.to_lowercase()
            } else {
                line.to_string()
            };
            if hay.contains(&needle) {
                out.push_str(&format!("{}:{}: {}\n", rel, i + 1, line.trim_end()));
                count += 1;
                if count >= 200 {
                    out.push_str("…[grep limit reached]\n");
                    return Ok(out);
                }
            }
        }
    }
    if count == 0 {
        return Ok(format!(
            "no matches for `{pattern}` under {}",
            root.display()
        ));
    }
    Ok(truncate(&out, MAX_OUTPUT_CHARS))
}

pub fn bash(cwd: &Path, args: &serde_json::Value) -> Result<String> {
    let command = arg_str(args, "command")?;
    let mut cmd = if cfg!(windows) {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".into());
        let mut c = Command::new(comspec);
        c.arg("/C").arg(&command);
        c
    } else {
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(&command);
        c
    };
    cmd.current_dir(cwd);
    let output = cmd
        .output()
        .map_err(|e| anyhow!("failed to run command: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = output.status.code().unwrap_or(-1);
    let mut out = String::new();
    if !stdout.trim().is_empty() {
        out.push_str(stdout.trim_end());
        out.push('\n');
    }
    if !stderr.trim().is_empty() {
        out.push_str("[stderr]\n");
        out.push_str(stderr.trim_end());
        out.push('\n');
    }
    out.push_str(&format!("[exit code: {code}]"));
    Ok(truncate(&out, MAX_OUTPUT_CHARS))
}

pub fn arg_str(args: &serde_json::Value, key: &str) -> Result<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("missing required string argument `{key}`"))
}

/// Files changed by a snapshot pair are computed elsewhere; this helper lists
/// the repo root for snapshot scoping.
pub fn git_worktree_root(cwd: &Path) -> Option<PathBuf> {
    let out = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["rev-parse", "--show-toplevel"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

pub fn context_files_hint() -> String {
    paths::CONTEXT_FILES.join(", ")
}
