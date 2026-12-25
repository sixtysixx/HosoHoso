//! Themes: palettes for the TUI and HTML exports.
//!
//! Built-ins: `hoso` (brand default), `hoso-light`, `dark`, `light`, `system`.
//! Custom themes are JSON or TOML files dropped into `~/.hosoharness/themes/`
//! or `<project>/.hoso/themes/` (trusted projects only).

use std::path::{Path, PathBuf};

use anyhow::Result;
use ratatui::style::{Color, Modifier, Style};
use serde::{Deserialize, Serialize};

use crate::paths;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Theme {
    pub name: String,
    /// Canvas background.
    pub bg: String,
    /// Panel / input background.
    pub panel: String,
    pub fg: String,
    pub dim: String,
    pub accent: String,
    pub accent_alt: String,
    /// Brand gradient stops (header lockup, progress, selected rows).
    pub gradient_start: String,
    pub gradient_mid: String,
    pub gradient_end: String,
    pub user: String,
    pub assistant: String,
    pub tool: String,
    pub success: String,
    pub warning: String,
    pub error: String,
    pub border: String,
    pub border_focus: String,
}

impl Default for Theme {
    fn default() -> Self {
        Self::hoso()
    }
}

impl Theme {
    pub fn hoso() -> Self {
        Theme {
            name: "hoso".into(),
            bg: "#0c0c0c".into(),
            panel: "#1B1033".into(),
            fg: "#EDE7FF".into(),
            dim: "#8B7FB0".into(),
            accent: "#A78BFA".into(),
            accent_alt: "#C9B8FF".into(),
            gradient_start: "#E4DAFF".into(),
            gradient_mid: "#C9B8FF".into(),
            gradient_end: "#A78BFA".into(),
            user: "#C9B8FF".into(),
            assistant: "#EDE7FF".into(),
            tool: "#7DD3FC".into(),
            success: "#86EFAC".into(),
            warning: "#FCD34D".into(),
            error: "#FB7185".into(),
            border: "#4C3A7A".into(),
            border_focus: "#A78BFA".into(),
        }
    }

    pub fn hoso_light() -> Self {
        Theme {
            name: "hoso-light".into(),
            bg: "#FAF8FF".into(),
            panel: "#FFFFFF".into(),
            fg: "#1B1033".into(),
            dim: "#6B6390".into(),
            accent: "#7C5CE0".into(),
            accent_alt: "#5B3FB8".into(),
            gradient_start: "#B9A6FF".into(),
            gradient_mid: "#9E86F5".into(),
            gradient_end: "#7C5CE0".into(),
            user: "#5B3FB8".into(),
            assistant: "#1B1033".into(),
            tool: "#0E7490".into(),
            success: "#15803D".into(),
            warning: "#A16207".into(),
            error: "#BE123C".into(),
            border: "#D8CEF5".into(),
            border_focus: "#7C5CE0".into(),
        }
    }

    pub fn dark() -> Self {
        Theme {
            name: "dark".into(),
            bg: "#101014".into(),
            panel: "#17171F".into(),
            fg: "#E6E6EA".into(),
            dim: "#8A8A99".into(),
            accent: "#7FB4FF".into(),
            accent_alt: "#A5CCFF".into(),
            gradient_start: "#A5CCFF".into(),
            gradient_mid: "#7FB4FF".into(),
            gradient_end: "#4C8DFF".into(),
            user: "#A5CCFF".into(),
            assistant: "#E6E6EA".into(),
            tool: "#6FD3C7".into(),
            success: "#7EE787".into(),
            warning: "#E3B341".into(),
            error: "#FF7B72".into(),
            border: "#33333F".into(),
            border_focus: "#7FB4FF".into(),
        }
    }

    pub fn light() -> Self {
        Theme {
            name: "light".into(),
            bg: "#FFFFFF".into(),
            panel: "#F4F4F7".into(),
            fg: "#1B1B21".into(),
            dim: "#6A6A78".into(),
            accent: "#1F6FEB".into(),
            accent_alt: "#1A5FD0".into(),
            gradient_start: "#79B8FF".into(),
            gradient_mid: "#3B82F6".into(),
            gradient_end: "#1F6FEB".into(),
            user: "#1A5FD0".into(),
            assistant: "#1B1B21".into(),
            tool: "#0F766E".into(),
            success: "#15803D".into(),
            warning: "#A16207".into(),
            error: "#B91C1C".into(),
            border: "#D7D7E0".into(),
            border_focus: "#1F6FEB".into(),
        }
    }

    /// Terminal-native palette: no background override, ANSI colors only.
    pub fn system() -> Self {
        Theme {
            name: "system".into(),
            bg: "reset".into(),
            panel: "reset".into(),
            fg: "reset".into(),
            dim: "darkgray".into(),
            accent: "cyan".into(),
            accent_alt: "lightcyan".into(),
            gradient_start: "lightcyan".into(),
            gradient_mid: "cyan".into(),
            gradient_end: "blue".into(),
            user: "lightcyan".into(),
            assistant: "reset".into(),
            tool: "green".into(),
            success: "green".into(),
            warning: "yellow".into(),
            error: "red".into(),
            border: "darkgray".into(),
            border_focus: "cyan".into(),
        }
    }

    pub fn builtin(name: &str) -> Option<Theme> {
        Some(match name {
            "hoso" => Theme::hoso(),
            "hoso-light" => Theme::hoso_light(),
            "dark" => Theme::dark(),
            "light" => Theme::light(),
            "system" => Theme::system(),
            _ => return None,
        })
    }

    pub fn available(project: Option<&Path>) -> Vec<String> {
        let mut names: Vec<String> = vec![
            "hoso".into(),
            "hoso-light".into(),
            "dark".into(),
            "light".into(),
            "system".into(),
        ];
        for (n, _) in Self::load_custom(project) {
            if !names.contains(&n) {
                names.push(n);
            }
        }
        names
    }

    fn theme_files(project: Option<&Path>) -> Vec<PathBuf> {
        let mut dirs = vec![paths::themes_dir()];
        if let Some(p) = project {
            dirs.push(paths::project_paths(p).themes);
        }
        let mut files = Vec::new();
        for d in dirs {
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if matches!(
                        p.extension().and_then(|s| s.to_str()),
                        Some("json") | Some("toml")
                    ) {
                        files.push(p);
                    }
                }
            }
        }
        files.sort();
        files
    }

    fn load_custom(project: Option<&Path>) -> Vec<(String, Theme)> {
        let mut out = Vec::new();
        for f in Self::theme_files(project) {
            if let Ok(t) = Self::load_file(&f) {
                let name = t.name.clone();
                out.push((name, t));
            }
        }
        out
    }

    pub fn load_file(path: &Path) -> Result<Theme> {
        let raw = std::fs::read_to_string(path)?;
        let mut theme: Theme = match path.extension().and_then(|s| s.to_str()) {
            Some("toml") => toml::from_str(&raw)?,
            _ => serde_json::from_str(&raw)?,
        };
        if theme.name.is_empty() {
            theme.name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom")
                .to_string();
        }
        if theme.name == "system" {
            anyhow::bail!("`system` is a reserved theme name");
        }
        Ok(theme)
    }

    /// Resolve a theme spec: `name`, or `light/dark` for an automatic pair.
    pub fn resolve(spec: &str, project: Option<&Path>, dark_appearance: bool) -> Result<Theme> {
        if let Some((light, dark)) = spec.split_once('/') {
            let chosen = if dark_appearance { dark } else { light };
            return Theme::resolve(chosen, project, dark_appearance);
        }
        if let Some(t) = Theme::builtin(spec) {
            return Ok(t);
        }
        for (name, t) in Theme::load_custom(project) {
            if name == spec {
                return Ok(t);
            }
        }
        anyhow::bail!(
            "unknown theme `{spec}` (available: {})",
            Theme::available(project).join(", ")
        )
    }

    pub fn color(spec: &str) -> Color {
        let s = spec.trim();
        if let Some(hex) = s.strip_prefix('#') {
            if hex.len() == 6 {
                if let Ok(v) = u32::from_str_radix(hex, 16) {
                    return Color::Rgb(
                        ((v >> 16) & 0xFF) as u8,
                        ((v >> 8) & 0xFF) as u8,
                        (v & 0xFF) as u8,
                    );
                }
            }
        }
        match s.to_ascii_lowercase().as_str() {
            "reset" | "default" => Color::Reset,
            "black" => Color::Black,
            "red" => Color::Red,
            "green" => Color::Green,
            "yellow" => Color::Yellow,
            "blue" => Color::Blue,
            "magenta" => Color::Magenta,
            "cyan" => Color::Cyan,
            "gray" | "grey" => Color::Gray,
            "darkgray" | "darkgrey" => Color::DarkGray,
            "lightred" => Color::LightRed,
            "lightgreen" => Color::LightGreen,
            "lightyellow" => Color::LightYellow,
            "lightblue" => Color::LightBlue,
            "lightmagenta" => Color::LightMagenta,
            "lightcyan" => Color::LightCyan,
            "white" => Color::White,
            _ => Color::Reset,
        }
    }

    pub fn fg_style(&self, spec: &str) -> Style {
        Style::default().fg(Self::color(spec))
    }
    pub fn base(&self) -> Style {
        Style::default()
            .fg(Self::color(&self.fg))
            .bg(Self::color(&self.bg))
    }
    pub fn panel_style(&self) -> Style {
        Style::default()
            .fg(Self::color(&self.fg))
            .bg(Self::color(&self.panel))
    }
    pub fn dim_style(&self) -> Style {
        Style::default().fg(Self::color(&self.dim))
    }
    pub fn accent_style(&self) -> Style {
        Style::default()
            .fg(Self::color(&self.accent))
            .add_modifier(Modifier::BOLD)
    }
    pub fn user_style(&self) -> Style {
        Style::default()
            .fg(Self::color(&self.user))
            .add_modifier(Modifier::BOLD)
    }
    pub fn tool_style(&self) -> Style {
        Style::default().fg(Self::color(&self.tool))
    }
    pub fn success_style(&self) -> Style {
        Style::default().fg(Self::color(&self.success))
    }
    pub fn warn_style(&self) -> Style {
        Style::default().fg(Self::color(&self.warning))
    }
    pub fn error_style(&self) -> Style {
        Style::default().fg(Self::color(&self.error))
    }
    pub fn border_style(&self, focused: bool) -> Style {
        let c = if focused {
            &self.border_focus
        } else {
            &self.border
        };
        Style::default().fg(Self::color(c))
    }

    /// Interpolate the brand gradient at `t` in 0..=1.
    pub fn gradient_at(&self, t: f32) -> Color {
        let a = Self::color(&self.gradient_start);
        let b = Self::color(&self.gradient_end);
        match (a, b) {
            (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
                let t = t.clamp(0.0, 1.0);
                let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
                Color::Rgb(f(r1, r2), f(g1, g2), f(b1, b2))
            }
            _ => a,
        }
    }
}

/// Simple dark/light heuristic from the environment (used for `light/dark` specs).
pub fn terminal_is_dark() -> bool {
    if let Ok(v) = std::env::var("COLORFGBG") {
        if let Some(last) = v.split(';').next_back() {
            if let Ok(n) = last.trim().parse::<u32>() {
                return n < 8;
            }
        }
    }
    true
}

/// CSS variables for HTML exports.
pub fn css_variables(theme: &Theme) -> String {
    format!(
        "--hh-bg:{};--hh-panel:{};--hh-fg:{};--hh-dim:{};--hh-accent:{};--hh-user:{};--hh-tool:{};--hh-success:{};--hh-warn:{};--hh-error:{};--hh-border:{};",
        css_color(&theme.bg),
        css_color(&theme.panel),
        css_color(&theme.fg),
        css_color(&theme.dim),
        css_color(&theme.accent),
        css_color(&theme.user),
        css_color(&theme.tool),
        css_color(&theme.success),
        css_color(&theme.warning),
        css_color(&theme.error),
        css_color(&theme.border),
    )
}

fn css_color(spec: &str) -> String {
    if spec.starts_with('#') {
        spec.to_string()
    } else if spec == "reset" || spec == "default" {
        "inherit".into()
    } else {
        spec.to_string()
    }
}
