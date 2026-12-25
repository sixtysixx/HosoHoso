//! `@` attachments.
//!
//! Typing `@path` in the composer attaches a file. Completion scans the
//! current working directory only — scope outside it by typing a full path
//! (absolute, `~/...`, or a drive-qualified path) explicitly.

use std::path::{Path, PathBuf};

use crate::types::ContentBlock;

const MAX_TEXT_BYTES: u64 = 512 * 1024;

#[derive(Debug, Clone)]
pub struct Attachment {
    pub token: String,
    pub path: PathBuf,
    pub display: String,
    pub is_image: bool,
    pub media_type: Option<String>,
    pub size: u64,
}

/// List completion candidates for the current `@` fragment.
/// Only the working directory itself is scanned (non-recursive); sub-paths
/// like `@src/ma` stay inside the working directory.
pub fn complete(cwd: &Path, fragment: &str) -> Vec<String> {
    let fragment = fragment.trim_start_matches('@');
    // Absolute / home paths are allowed but not completed.
    if fragment.starts_with('/') || fragment.starts_with('~') || fragment.contains(':') {
        return Vec::new();
    }
    let (dir_part, file_prefix) = match fragment.rsplit_once('/') {
        Some((d, f)) => (d, f),
        None => ("", fragment),
    };
    let scan_dir = if dir_part.is_empty() {
        cwd.to_path_buf()
    } else {
        cwd.join(dir_part)
    };
    // Never escape the working directory for relative completion.
    if !is_within(cwd, &scan_dir) {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&scan_dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') && !file_prefix.starts_with('.') {
                continue;
            }
            if !name.to_lowercase().starts_with(&file_prefix.to_lowercase()) {
                continue;
            }
            let is_dir = e.path().is_dir();
            let suffix = if is_dir { "/" } else { "" };
            let candidate = if dir_part.is_empty() {
                format!("{name}{suffix}")
            } else {
                format!("{dir_part}/{name}{suffix}")
            };
            out.push(candidate);
        }
    }
    out.sort();
    out.truncate(50);
    out
}

fn is_within(root: &Path, candidate: &Path) -> bool {
    let r = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let c = std::fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
    c.starts_with(&r)
}

/// Resolve a single `@token` to a file path, honouring explicit absolute/home paths.
pub fn resolve_token(cwd: &Path, token: &str) -> Option<PathBuf> {
    let raw = token.trim_start_matches('@');
    if raw.is_empty() {
        return None;
    }
    let p = if raw.starts_with('~') {
        dirs::home_dir()?.join(raw.trim_start_matches("~/").trim_start_matches('~'))
    } else if Path::new(raw).is_absolute() || raw.contains(':') {
        PathBuf::from(raw) // explicit full path: user-scoped outside cwd
    } else {
        cwd.join(raw)
    };
    if p.is_file() { Some(p) } else { None }
}

/// Extract `@path` tokens from the composer text.
/// Tokens are whitespace-delimited; emails (preceded by a word char) are ignored.
pub fn extract_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '@' {
            let preceded_by_word = i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
            if !preceded_by_word {
                let mut j = i + 1;
                while j < chars.len() && !chars[j].is_whitespace() {
                    j += 1;
                }
                let token: String = chars[i..j].iter().collect();
                if token.len() > 1 {
                    out.push(token);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

pub fn stat(cwd: &Path, token: &str) -> Option<Attachment> {
    let path = resolve_token(cwd, token)?;
    let meta = std::fs::metadata(&path).ok()?;
    let media_type = image_type(&path);
    Some(Attachment {
        token: token.to_string(),
        display: path
            .strip_prefix(cwd)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| path.to_string_lossy().replace('\\', "/")),
        is_image: media_type.is_some(),
        media_type,
        size: meta.len(),
        path,
    })
}

fn image_type(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(
        match ext.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "gif" => "image/gif",
            "webp" => "image/webp",
            "bmp" => "image/bmp",
            _ => return None,
        }
        .to_string(),
    )
}

/// Turn the composer text plus resolved attachments into content blocks.
/// Text files are inlined as fenced code; images become image blocks.
pub fn build_content(text: &str, tokens: &[String], cwd: &Path) -> (String, Vec<ContentBlock>) {
    let mut blocks: Vec<ContentBlock> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut remaining = text.to_string();
    for token in tokens {
        let Some(att) = stat(cwd, token) else {
            notes.push(format!("{} (not found — skipped)", token));
            continue;
        };
        remaining = remaining.replace(token.as_str(), &att.display);
        let Ok(data) = std::fs::read(&att.path) else {
            notes.push(format!("{} (unreadable — skipped)", att.display));
            continue;
        };
        if att.is_image {
            let media = att.media_type.clone().unwrap_or_else(|| "image/png".into());
            blocks.push(ContentBlock::Image {
                media_type: media,
                data: base64(&data),
            });
            continue;
        }
        if data.len() as u64 > MAX_TEXT_BYTES {
            notes.push(format!(
                "{} ({} bytes — too large to inline, use read_file)",
                att.display, att.size
            ));
            continue;
        }
        let body = String::from_utf8_lossy(&data);
        let lang = att
            .path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_string();
        blocks.push(ContentBlock::Text {
            text: format!(
                "\n<attached-file path=\"{}\">\n```{lang}\n{}\n```\n</attached-file>\n",
                att.display, body
            ),
        });
    }
    let mut preamble = String::new();
    if !notes.is_empty() {
        preamble.push_str(&format!("[attachments] {}\n", notes.join("; ")));
    }
    preamble.push_str(remaining.trim());
    (preamble, blocks)
}

pub fn base64(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}
