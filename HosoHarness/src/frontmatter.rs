//! Minimal YAML-ish frontmatter parser used by skills, templates and extensions.

use std::collections::BTreeMap;

/// Split `---` delimited frontmatter from the markdown body.
/// Returns (fields, body). Supports `key: value`, quoted values and simple lists.
pub fn parse(raw: &str) -> (BTreeMap<String, String>, String) {
    let mut fields = BTreeMap::new();
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut lines = text.lines().peekable();
    if !matches!(lines.peek().map(|l| l.trim()), Some("---")) {
        return (fields, text.to_string());
    }
    lines.next();
    let mut in_list_key: Option<String> = None;
    let mut body_start = None;
    for (idx, line) in lines.enumerate() {
        if line.trim() == "---" {
            body_start = Some(idx);
            break;
        }
        if let Some(rest) = line.trim().strip_prefix("- ") {
            if let Some(key) = &in_list_key {
                let entry = fields.entry(key.clone()).or_insert_with(String::new);
                if !entry.is_empty() {
                    entry.push('\u{1f}');
                }
                entry.push_str(&unquote(rest.trim()));
            }
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            in_list_key = None;
            if val.is_empty() {
                in_list_key = Some(key.clone());
                fields.insert(key, String::new());
            } else {
                fields.insert(key, unquote(&val));
            }
        }
    }
    let body = match body_start {
        Some(idx) => text.lines().skip(idx + 2).collect::<Vec<_>>().join("\n"),
        None => text.to_string(),
    };
    (fields, body)
}

fn unquote(v: &str) -> String {
    let v = v.trim();
    if v.len() >= 2
        && ((v.starts_with('"') && v.ends_with('"')) || (v.starts_with('\'') && v.ends_with('\'')))
    {
        v[1..v.len() - 1].to_string()
    } else if let Some(rest) = v.strip_prefix(">-").or_else(|| v.strip_prefix('>')) {
        let _ = rest;
        v.trim_start_matches(['>', '|', '-']).trim().to_string()
    } else {
        v.to_string()
    }
}

/// Split a frontmatter list value into items.
pub fn list(value: &str) -> Vec<String> {
    value
        .split('\u{1f}')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}
