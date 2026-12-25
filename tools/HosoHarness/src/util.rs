//! Small utilities: timestamps, text wrapping, token estimates.

use std::time::{SystemTime, UNIX_EPOCH};

/// UTC timestamp in ISO-8601 form: `2026-12-24T10:00:28.123Z`.
pub fn now_iso() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs() as i64;
    let millis = d.subsec_millis();
    iso_from_unix(secs, millis)
}

pub fn iso_from_unix(secs: i64, millis: u32) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let (y, mo, dd) = civil_from_days(days);
    format!("{y:04}-{mo:02}-{dd:02}T{h:02}:{m:02}:{s:02}.{millis:03}Z")
}

/// Howard Hinnant's civil-from-days algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as i64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Human-friendly timestamp from an ISO string (strips `T` and millis).
pub fn pretty_ts(ts: &str) -> String {
    ts.replace('T', " ")
        .trim_end_matches('Z')
        .split('.')
        .next()
        .unwrap_or(ts)
        .to_string()
}

/// Compact age label like `3m`, `2h`, `4d` for session lists.
pub fn relative_age(ts: &str) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let Some(secs) = parse_iso(ts) else {
        return String::new();
    };
    let delta = now - secs;
    if delta < 60 {
        "just now".into()
    } else if delta < 3600 {
        format!("{}m", delta / 60)
    } else if delta < 86_400 {
        format!("{}h", delta / 3600)
    } else {
        format!("{}d", delta / 86_400)
    }
}

pub fn parse_iso(ts: &str) -> Option<i64> {
    // YYYY-MM-DDTHH:MM:SS(.mmm)?Z
    let t = ts.trim();
    let date = t.get(0..10)?;
    let time = t.get(11..19)?;
    let mut d = date.split('-');
    let y: i64 = d.next()?.parse().ok()?;
    let mo: i64 = d.next()?.parse().ok()?;
    let dd: i64 = d.next()?.parse().ok()?;
    let mut tm = time.split(':');
    let h: i64 = tm.next()?.parse().ok()?;
    let mi: i64 = tm.next()?.parse().ok()?;
    let s: i64 = tm.next()?.parse().ok()?;
    let days = days_from_civil(y, mo, dd);
    Some(days * 86_400 + h * 3600 + mi * 60 + s)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Wrap text to a display width (accounting for wide characters).
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    use unicode_width::UnicodeWidthStr;
    let width = width.max(8);
    let mut out = Vec::new();
    for paragraph in text.split('\n') {
        if paragraph.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut line = String::new();
        let mut line_w = 0usize;
        for word in paragraph.split(' ') {
            let w = UnicodeWidthStr::width(word);
            if line_w == 0 {
                if w > width {
                    // hard-split very long words
                    let mut chunk = String::new();
                    let mut cw = 0;
                    for ch in word.chars() {
                        let c = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(1);
                        if cw + c > width {
                            out.push(std::mem::take(&mut chunk));
                            cw = 0;
                        }
                        chunk.push(ch);
                        cw += c;
                    }
                    line = chunk;
                    line_w = cw;
                } else {
                    line.push_str(word);
                    line_w = w;
                }
            } else if line_w + 1 + w <= width {
                line.push(' ');
                line.push_str(word);
                line_w += 1 + w;
            } else {
                out.push(std::mem::take(&mut line));
                line.push_str(word);
                line_w = w;
            }
        }
        out.push(line);
    }
    out
}

pub fn shorten(s: &str, max: usize) -> String {
    let one_line: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if one_line.chars().count() <= max {
        one_line
    } else {
        let head: String = one_line.chars().take(max.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// Strip the current prompt and slash command from the start of a line.
pub fn first_line(s: &str, max: usize) -> String {
    let line = s.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    shorten(line.trim(), max)
}
