//! Ratatui terminal UI: header, transcript, composer, overlays and key handling.

use std::io::stdout;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};

use crate::app::{App, Item, Overlay};
use crate::keybinds::{Chord, Resolved};
use crate::theme::Theme;
use crate::util;

pub fn run(app: &mut App) -> Result<()> {
    let mut terminal = ratatui::init();
    let _ = execute!(stdout(), EnableBracketedPaste, EnableMouseCapture);
    let res = event_loop(&mut terminal, app);
    let _ = execute!(stdout(), DisableMouseCapture, DisableBracketedPaste);
    ratatui::restore();
    res
}

fn event_loop(terminal: &mut ratatui::DefaultTerminal, app: &mut App) -> Result<()> {
    loop {
        terminal.draw(|f| draw(f, app))?;
        if event::poll(Duration::from_millis(33))? {
            match event::read()? {
                Event::Key(k) if k.kind == KeyEventKind::Press => handle_key(app, k),
                Event::Paste(text) => {
                    if app.overlay.is_none() && !app.running {
                        let cleaned = text.replace("\r\n", "\n");
                        app.insert_str(&cleaned);
                    }
                }
                Event::Mouse(m) => {
                    let width = terminal.size()?.width;
                    handle_mouse(app, m, width);
                }
                _ => {}
            }
        }
        app.poll_worker();
        if app.quit {
            break;
        }
    }
    Ok(())
}

fn handle_key(app: &mut App, k: KeyEvent) {
    if k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL) {
        if app.running {
            // First Ctrl+C asks the worker to cancel; a second one quits even
            // if the provider request is stuck.
            if app.cancel.load(Ordering::SeqCst) {
                app.quit = true;
            } else {
                app.cancel.store(true, Ordering::SeqCst);
                app.notice("Cancelling… (Ctrl+C again to quit)");
            }
        } else if app.quit_armed {
            app.quit = true;
        } else {
            app.quit_armed = true;
            app.status_line("Press Ctrl+C again to quit");
        }
        return;
    }
    if app.quit_armed {
        app.quit_armed = false;
        app.status.clear();
    }
    if app.overlay.is_some() {
        app.overlay_key(k.code);
        return;
    }
    if k.code == KeyCode::BackTab {
        if !app.running {
            let next = (app.active_tab + TABS.len() - 1) % TABS.len();
            app.activate_tab(next);
        }
        return;
    }
    if k.code == KeyCode::Tab {
        let comps = app.inline_completions();
        if !comps.is_empty() {
            let i = app.completion_index(comps.len());
            app.apply_completion(&comps[i].0);
        } else if !app.running {
            let next = (app.active_tab + 1) % TABS.len();
            app.activate_tab(next);
        } else {
            app.insert_str("  ");
        }
        return;
    }
    // While completions are open, Up/Down/PageUp/PageDown scroll the popup
    // instead of the transcript.
    if !(k.modifiers.contains(KeyModifiers::CONTROL) || k.modifiers.contains(KeyModifiers::ALT)) {
        let comps = app.inline_completions();
        if !comps.is_empty() {
            let n = comps.len();
            let cur = app.completion_index(n);
            match k.code {
                KeyCode::Up => {
                    app.comp_index = if cur == 0 { n - 1 } else { cur - 1 };
                    return;
                }
                KeyCode::Down => {
                    app.comp_index = (cur + 1) % n;
                    return;
                }
                KeyCode::PageUp => {
                    app.comp_index = cur.saturating_sub(6);
                    return;
                }
                KeyCode::PageDown => {
                    app.comp_index = (cur + 6).min(n - 1);
                    return;
                }
                _ => {}
            }
        }
    }
    let Some(chord) = Chord::from_event(&k) else {
        return;
    };
    match app.keymap.resolve(chord) {
        Resolved::LeaderPending => {
            app.status_line(format!("{} … (leader)", app.keymap.leader.label()));
            return;
        }
        Resolved::Action(action) => {
            use crate::keybinds::Action as A;
            match action {
                A::Submit => {
                    let line = app.composer.clone();
                    if app.running {
                        return;
                    }
                    if app.execute_line(&line) {
                        // Consumed as a command. Clear the command text unless the
                        // command put new text in the composer (for example /undo).
                        if app.composer == line && !line.trim().is_empty() {
                            app.composer.clear();
                            app.cursor = 0;
                            app.comp_index = 0;
                        }
                        return;
                    }
                    app.submit();
                }
                A::Newline => app.insert_char('\n'),
                A::Interrupt => {
                    if app.running {
                        app.cancel.store(true, Ordering::SeqCst);
                        app.status_line("cancelling…");
                    } else {
                        app.keymap.cancel_leader();
                        if app.composer.is_empty() {
                            app.quit_armed = true;
                            app.status_line("Press Ctrl+C again to quit");
                        } else {
                            app.composer.clear();
                            app.cursor = 0;
                        }
                    }
                }
                A::Undo => run_command(app, "undo"),
                A::Redo => run_command(app, "redo"),
                A::Quit => app.quit = true,
                A::Hotkeys => run_command(app, "hotkeys"),
                A::Settings => app.open_settings(),
                A::Reload => {
                    app.reload();
                }
                A::CopyLast => run_command(app, "copy"),
                A::CycleModel => cycle_model(app),
                A::CycleThinking => run_command(app, "thinking"),
                A::AttachFile => app.insert_char('@'),
                A::ScrollUp => app.scroll += 1,
                A::ScrollDown => app.scroll = app.scroll.saturating_sub(1),
                A::PageUp => app.scroll += 10,
                A::PageDown => app.scroll = app.scroll.saturating_sub(10),
                A::Bottom => app.scroll = 0,
                A::SessionTree => run_command(app, "tree"),
                A::CommandPalette => run_command(app, "help"),
            }
            return;
        }
        Resolved::Unbound => {}
    }
    match k.code {
        KeyCode::Char('p') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if !app.running {
                app.history_prev();
            }
        }
        KeyCode::Char('n') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if !app.running {
                app.history_next();
            }
        }
        KeyCode::Char('u') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if !app.running {
                app.composer.clear();
                app.cursor = 0;
                app.comp_index = 0;
            }
        }
        KeyCode::Char('w') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if !app.running {
                app.delete_word();
            }
        }
        KeyCode::Char('a') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if !app.running {
                app.cursor = 0;
            }
        }
        KeyCode::Char('e') if k.modifiers.contains(KeyModifiers::CONTROL) => {
            if !app.running {
                app.cursor = app.composer_char_count();
            }
        }
        KeyCode::Char(c) => {
            if app.running {
                return;
            }
            if !k.modifiers.contains(KeyModifiers::CONTROL)
                && !k.modifiers.contains(KeyModifiers::ALT)
            {
                app.insert_char(c);
            }
        }
        KeyCode::Backspace => app.backspace(),
        KeyCode::Delete => app.delete(),
        KeyCode::Left => {
            if app.cursor > 0 {
                app.cursor -= 1;
            }
        }
        KeyCode::Right => {
            if app.cursor < app.composer_char_count() {
                app.cursor += 1;
            }
        }
        KeyCode::Home => {
            let before: String = app.composer.chars().take(app.cursor).collect();
            let line_start = before
                .rfind('\n')
                .map(|i| before[..i].chars().count() + 1)
                .unwrap_or(0);
            app.cursor = line_start;
        }
        KeyCode::End => {
            let rest: String = app.composer.chars().skip(app.cursor).collect();
            match rest.find('\n') {
                Some(i) => app.cursor += rest[..i].chars().count(),
                None => app.cursor = app.composer_char_count(),
            }
        }
        KeyCode::Esc => {
            app.keymap.cancel_leader();
            app.scroll = 0;
            app.comp_index = 0;
        }
        _ => {}
    }
}

/// Bounding x-range of each tab in the centered tab row.
fn tab_bounds(width: u16) -> Vec<(u16, u16)> {
    let total: usize = TABS.iter().map(|t| t.len() + 2).sum::<usize>() + (TABS.len() - 1) * 5;
    let mut x = width.saturating_sub(total as u16) / 2;
    let mut out = Vec::with_capacity(TABS.len());
    for name in TABS {
        let w = (name.len() + 2) as u16;
        out.push((x, x + w));
        x += w + 5;
    }
    out
}

fn handle_mouse(app: &mut App, m: MouseEvent, width: u16) {
    match m.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            // Tabs sit on row 1, below the centered title.
            if m.row == 1 {
                if let Some(i) = tab_bounds(width)
                    .iter()
                    .position(|(x0, x1)| m.column >= *x0 && m.column < *x1)
                {
                    app.activate_tab(i);
                }
            }
        }
        MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
            let up = matches!(m.kind, MouseEventKind::ScrollUp);
            if let Some(crate::app::Overlay::Text {
                title,
                body,
                scroll,
            }) = app.overlay.clone()
            {
                let next = if up {
                    scroll.saturating_sub(3)
                } else {
                    scroll + 3
                };
                app.overlay = Some(crate::app::Overlay::Text {
                    title,
                    body,
                    scroll: next,
                });
            } else if app.overlay.is_none() {
                app.scroll = if up {
                    app.scroll + 3
                } else {
                    app.scroll.saturating_sub(3)
                };
            }
        }
        _ => {}
    }
}

fn run_command(app: &mut App, name: &str) {
    let prefix = app.settings.prefix();
    if let Some(parsed) = crate::commands::parse(&format!("{prefix}{name}"), &prefix) {
        app.execute_command(parsed);
    }
}

fn cycle_model(app: &mut App) {
    let scoped: Vec<String> = if app.settings.scoped_models.is_empty() {
        app.registry.models().iter().map(|m| m.key()).collect()
    } else {
        app.settings.scoped_models.clone()
    };
    if scoped.is_empty() {
        app.notice("No models to cycle.");
        return;
    }
    let current = app.model.as_ref().map(|m| m.key()).unwrap_or_default();
    let idx = scoped.iter().position(|m| m == &current).unwrap_or(0);
    let next = scoped[(idx + 1) % scoped.len()].clone();
    app.cmd_model(&next);
}

const TABS: &[&str] = &["Chat", "Sessions", "Models", "Settings", "Help"];

fn draw(f: &mut Frame, app: &App) {
    let area = f.area();
    let show_banner = app.settings.show_banner && app.items.len() <= 1;
    let header_h = if show_banner && area.height >= 14 {
        4
    } else {
        2
    };
    let comps = app.tutorial_completions();
    let status_h = if comps.is_empty() {
        1
    } else {
        comps.len().min(6) as u16 + 1
    };
    // Drop spacing rows on short terminals so the composer and footer stay visible.
    let gaps = if area.height >= header_h + 1 + 4 + 1 + status_h + 4 + 1 {
        1
    } else {
        0
    };
    let chunks = Layout::vertical([
        Constraint::Length(header_h),
        Constraint::Length(gaps),
        Constraint::Min(1),
        Constraint::Length(gaps),
        Constraint::Length(status_h),
        Constraint::Length(4),
        Constraint::Length(1),
    ])
    .split(area);

    f.render_widget(Block::default().style(app.theme.base()), area);

    draw_header(f, app, chunks[0], show_banner && header_h >= 4);
    draw_transcript(f, app, chunks[2]);
    draw_status(f, app, chunks[4], &comps);
    draw_composer(f, app, chunks[5]);
    draw_footer(f, app, chunks[6]);
    if app.overlay.is_some() {
        draw_overlay(f, app, area, header_h + gaps);
    }
}

fn gradient_text(theme: &Theme, text: &str) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len().max(1) as f32;
    chars
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            Span::styled(
                c.to_string(),
                Style::default()
                    .fg(theme.gradient_at(i as f32 / n))
                    .add_modifier(Modifier::BOLD),
            )
        })
        .collect()
}

fn draw_header(f: &mut Frame, app: &App, area: Rect, banner: bool) {
    let mut spans = gradient_text(&app.theme, "細 HosoHarness");
    spans.push(Span::styled(
        format!("  v{}", env!("CARGO_PKG_VERSION")),
        app.theme.dim_style(),
    ));
    spans.push(Span::styled("  ·  ", app.theme.dim_style()));
    spans.push(Span::styled(
        crate::app::model_label(app.model.as_ref()),
        app.theme.accent_style(),
    ));
    spans.push(Span::styled(
        format!("  ·  thinking {}", app.settings.thinking.as_str()),
        app.theme.dim_style(),
    ));
    if let Some(name) = app.session.current_name() {
        spans.push(Span::styled(format!("  ·  {name}"), app.theme.dim_style()));
    }
    if app.project_trusted {
        spans.push(Span::styled("  ·  trusted", app.theme.success_style()));
    }
    if app.running {
        spans.push(Span::styled("  ·  ● running", app.theme.warn_style()));
    }
    f.render_widget(
        Paragraph::new(Line::from(spans))
            .alignment(Alignment::Center)
            .style(app.theme.base()),
        Rect { height: 1, ..area },
    );
    if area.height > 1 {
        draw_tabs(
            f,
            app,
            Rect {
                y: area.y + 1,
                height: 1,
                ..area
            },
        );
    }
    if banner && area.height > 1 {
        let help = format!(
            "{} for commands · @ to attach files · Tab switches tabs · wheel scrolls · {}+u undo · {}+r redo · F1 hotkeys",
            app.settings.prefix(),
            app.keymap.leader.label(),
            app.keymap.leader.label()
        );
        f.render_widget(
            Paragraph::new(help)
                .alignment(Alignment::Center)
                .style(app.theme.dim_style().bg(Theme::color(&app.theme.bg))),
            Rect {
                y: area.y + 3,
                height: 1,
                ..area
            },
        );
    }
}

fn draw_tabs(f: &mut Frame, app: &App, area: Rect) {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for (i, name) in TABS.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled("  │  ", app.theme.dim_style()));
        }
        if i == app.active_tab {
            spans.push(Span::styled(
                format!(" {name} "),
                app.theme
                    .accent_style()
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            ));
        } else {
            spans.push(Span::styled(format!(" {name} "), app.theme.dim_style()));
        }
    }
    f.render_widget(
        Paragraph::new(Line::from(spans))
            .alignment(Alignment::Center)
            .style(app.theme.base()),
        area,
    );
}

fn markdown_lines(theme: &Theme, text: &str, width: usize, base: Style) -> Vec<Line<'static>> {
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut in_code = false;
    for raw in text.split('\n') {
        let line = raw.trim_end();
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            out.push(Line::from(Span::styled("  ┄┄┄┄", theme.dim_style())));
            continue;
        }
        if in_code {
            for w in util::wrap(line, width.saturating_sub(2).max(10)) {
                out.push(Line::from(Span::styled(
                    format!("  {w}"),
                    Style::default().fg(Theme::color(&theme.tool)),
                )));
            }
            continue;
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            let level = trimmed.chars().take_while(|c| *c == '#').count();
            let rest = trimmed[level..].trim();
            let style = if level <= 1 {
                app_style(theme, true)
            } else {
                app_style(theme, false)
            };
            for w in util::wrap(rest, width) {
                out.push(Line::from(Span::styled(w, style)));
            }
        } else if trimmed.starts_with("- ") || trimmed.starts_with("* ") {
            let bullet = format!("• {}", &trimmed[2..]);
            for (i, w) in util::wrap(&bullet, width.saturating_sub(2))
                .into_iter()
                .enumerate()
            {
                out.push(Line::from(Span::styled(
                    if i == 0 {
                        format!("  {w}")
                    } else {
                        format!("    {w}")
                    },
                    base,
                )));
            }
        } else if trimmed.is_empty() {
            out.push(Line::from(""));
        } else {
            for w in util::wrap(line, width) {
                out.push(Line::from(Span::styled(w, base)));
            }
        }
    }
    out
}

fn app_style(theme: &Theme, big: bool) -> Style {
    let s = Style::default()
        .fg(Theme::color(&theme.accent))
        .add_modifier(Modifier::BOLD);
    if big {
        s.add_modifier(Modifier::UNDERLINED)
    } else {
        s
    }
}

fn transcript_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let theme = &app.theme;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let w = width.max(20);
    for item in &app.items {
        match item {
            Item::User { text, attachments } => {
                let mut first = true;
                for l in util::wrap(text, w.saturating_sub(2)) {
                    if first {
                        lines.push(Line::from(vec![
                            Span::styled("❯ ", theme.user_style()),
                            Span::styled(l, theme.user_style()),
                        ]));
                        first = false;
                    } else {
                        lines.push(Line::from(Span::styled(
                            format!("  {l}"),
                            theme.user_style(),
                        )));
                    }
                }
                if !attachments.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("  ⧉ {}", attachments.join(", ")),
                        theme.dim_style(),
                    )));
                }
                lines.push(Line::from(""));
            }
            Item::Assistant {
                text,
                thinking,
                streaming,
            } => {
                if !thinking.trim().is_empty() {
                    let shown = thinking
                        .lines()
                        .rev()
                        .take(3)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n");
                    for l in util::wrap(&shown, w.saturating_sub(4)) {
                        lines.push(Line::from(Span::styled(
                            format!("  ⋯ {l}"),
                            theme.dim_style(),
                        )));
                    }
                }
                let mut body = markdown_lines(
                    theme,
                    text,
                    w.saturating_sub(2),
                    Style::default().fg(Theme::color(&theme.assistant)),
                );
                if *streaming {
                    if let Some(last) = body.last_mut() {
                        let mut spans = last.spans.clone();
                        spans.push(Span::styled(" ▌", theme.accent_style()));
                        *last = Line::from(spans);
                    } else {
                        body.push(Line::from(Span::styled(" ▌", theme.accent_style())));
                    }
                }
                lines.extend(body);
                lines.push(Line::from(""));
            }
            Item::Tool {
                name,
                input,
                output,
                ok,
            } => {
                lines.push(Line::from(vec![
                    Span::styled("⚙ ", theme.tool_style()),
                    Span::styled(
                        name.clone(),
                        theme.tool_style().add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!("  {}", util::shorten(input, 90)), theme.dim_style()),
                ]));
                match output {
                    None => lines.push(Line::from(Span::styled("  … running", theme.dim_style()))),
                    Some(out) => {
                        let style = if *ok {
                            theme.dim_style()
                        } else {
                            theme.error_style()
                        };
                        let shown: Vec<&str> = out.lines().take(12).collect();
                        for l in shown {
                            for w2 in util::wrap(l, w.saturating_sub(4)) {
                                lines.push(Line::from(Span::styled(format!("  {w2}"), style)));
                            }
                        }
                        let total = out.lines().count();
                        if total > 12 {
                            lines.push(Line::from(Span::styled(
                                format!("  … {} more lines", total - 12),
                                theme.dim_style(),
                            )));
                        }
                    }
                }
                lines.push(Line::from(""));
            }
            Item::Notice { text, error } => {
                let style = if *error {
                    theme.error_style()
                } else {
                    theme.dim_style()
                };
                for l in text.split('\n') {
                    for w2 in util::wrap(l, w) {
                        lines.push(Line::from(Span::styled(w2, style)));
                    }
                }
                lines.push(Line::from(""));
            }
        }
    }
    lines
}

fn draw_transcript(f: &mut Frame, app: &App, area: Rect) {
    let inner = Rect {
        x: area.x + 2,
        y: area.y,
        width: area.width.saturating_sub(4),
        height: area.height,
    };
    let width = inner.width as usize;
    let lines = transcript_lines(app, width);
    let height = inner.height as usize;
    let total = lines.len();
    let offset = app.scroll.min(total.saturating_sub(1));
    let end = total.saturating_sub(offset);
    let start = end.saturating_sub(height);
    let visible: Vec<Line> = lines[start..end].to_vec();
    f.render_widget(Paragraph::new(visible).style(app.theme.base()), inner);
    if offset > 0 {
        let hint = format!(" ↓ {} more line(s) — End to jump to bottom ", total - end);
        let width = hint.len() as u16 + 1;
        f.render_widget(
            Paragraph::new(Span::styled(hint, app.theme.accent_style()))
                .style(app.theme.panel_style()),
            Rect {
                x: inner.x + inner.width.saturating_sub(width),
                y: inner.y + inner.height - 1,
                width,
                height: 1,
            },
        );
    } else {
        draw_mascot(f, app, inner);
    }
}

const MASCOT: &[&str] = &[
    "           boop",
    "          へ       ╱|",
    "   ૮  -   ՛ ) つ(>   < 7",
    "     /   ⁻  ៸     、˜〵",
    " 乀 (ˍ,  ل       じしˍ,)ノ",
];

fn draw_mascot(f: &mut Frame, app: &App, area: Rect) {
    use unicode_width::UnicodeWidthStr;
    let rows = MASCOT.len() as u16;
    let width = MASCOT
        .iter()
        .map(|l| UnicodeWidthStr::width(*l))
        .max()
        .unwrap_or(0) as u16;
    // Only draw when the transcript has room; keep it out of the way on tiny terminals.
    if area.height < rows + 2 || area.width < width + 12 {
        return;
    }
    let x = area.x + area.width.saturating_sub(width);
    let y = area.y + area.height.saturating_sub(rows);
    // Keep each line at its authored indent so the lines of the art stay aligned;
    // pad on the right only, then place the whole block at the bottom-right.
    let lines: Vec<Line> = MASCOT
        .iter()
        .map(|l| {
            let pad = width as usize - UnicodeWidthStr::width(*l);
            Line::from(Span::styled(
                format!("{}{}", l, " ".repeat(pad)),
                app.theme.dim_style().bg(Theme::color(&app.theme.bg)),
            ))
        })
        .collect();
    f.render_widget(
        Paragraph::new(lines).style(Style::default().bg(Theme::color(&app.theme.bg))),
        Rect {
            x,
            y,
            width,
            height: rows,
        },
    );
}

fn draw_status(f: &mut Frame, app: &App, area: Rect, comps: &[(String, String)]) {
    // Completion suggestions appear directly above the composer, one per line.
    if !comps.is_empty() {
        let total = comps.len();
        let rows = total.min(6);
        let selected = app.completion_index(total);
        let start = if total <= rows {
            0
        } else {
            selected.saturating_sub(rows / 2).min(total - rows)
        };
        let range = if total > rows {
            format!(" · {}-{} of {}", start + 1, start + rows, total)
        } else {
            String::new()
        };
        let mut lines = vec![Line::from(Span::styled(
            format!(" ↑↓ scroll · Tab: complete · Esc closes{range}"),
            app.theme.dim_style(),
        ))];
        for (i, (ins, desc)) in comps.iter().enumerate().skip(start).take(rows) {
            let chosen = i == selected;
            let text = if desc.is_empty() {
                ins.trim().to_string()
            } else {
                format!("{} ({})", ins.trim(), desc)
            };
            let style = if chosen {
                app.theme.accent_style().add_modifier(Modifier::BOLD)
            } else {
                app.theme.accent_style()
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "{} {}",
                    if chosen { '❯' } else { ' ' },
                    util::shorten(&text, area.width.saturating_sub(3) as usize)
                ),
                style,
            )));
        }
        f.render_widget(
            Paragraph::new(lines).style(Style::default().bg(Theme::color(&app.theme.bg))),
            area,
        );
        return;
    }
    let (text, style) = if let Some(p) = &app.pending_rollback {
        (
            format!(
                " ● rollback staged for {} ({}) — Enter commits, {}redo cancels",
                &p.boundary_id,
                if p.affected_paths.is_empty() {
                    "no file changes".into()
                } else {
                    p.affected_paths.join(", ")
                },
                app.settings.prefix()
            ),
            app.theme.warn_style(),
        )
    } else if !app.status.is_empty() {
        (format!(" {}", app.status), app.theme.dim_style())
    } else {
        let stats = app.session.stats();
        let model = app
            .model
            .as_ref()
            .map(|m| m.id.clone())
            .unwrap_or_else(|| "(no model)".into());
        (
            format!(
                " {} · thinking {} · ~{} tokens in context · {}",
                model,
                app.settings.thinking.as_str(),
                stats.tokens_estimate,
                app.cwd.display()
            ),
            app.theme.dim_style(),
        )
    };
    f.render_widget(
        Paragraph::new(Span::styled(
            util::shorten(&text, area.width as usize),
            style,
        )),
        area,
    );
}

fn draw_composer(f: &mut Frame, app: &App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(app.theme.border_style(!app.running))
        .style(app.theme.panel_style())
        .title(Span::styled(
            if app.running {
                " working "
            } else {
                " message "
            },
            app.theme.dim_style(),
        ));
    let inner = block.inner(area);
    f.render_widget(block, area);
    let width = inner.width.max(10) as usize;
    let wrapped = util::wrap(&app.composer, width);
    let visible_rows = inner.height as usize;
    // Keep the cursor row visible.
    let before: String = app.composer.chars().take(app.cursor).collect();
    let cursor_rows = util::wrap(&before, width).len().max(1);
    let first_row = cursor_rows.saturating_sub(visible_rows);
    let lines: Vec<Line> = wrapped
        .into_iter()
        .skip(first_row)
        .take(visible_rows)
        .map(|l| Line::from(Span::styled(l, app.theme.base())))
        .collect();
    f.render_widget(Paragraph::new(lines), inner);
    let before_line = before.rsplit('\n').next().unwrap_or("");
    let cursor_row_in_text = util::wrap(&before, width).len().saturating_sub(1);
    let row_in_box = cursor_row_in_text.saturating_sub(first_row) as u16;
    let col = unicode_width::UnicodeWidthStr::width(
        util::wrap(before_line, width)
            .last()
            .map(|s| s.as_str())
            .unwrap_or(""),
    ) as u16;
    let x = inner.x + col.min(inner.width.saturating_sub(1));
    let y = inner.y + row_in_box.min(inner.height.saturating_sub(1));
    f.set_cursor_position((x, y));
}

fn draw_footer(f: &mut Frame, app: &App, area: Rect) {
    let hint = format!(
        "Enter send · Shift+Enter newline · Esc cancel · Tab tabs · Ctrl+P history · Ctrl+W word · {} help · {} hotkeys · Ctrl+C twice to quit",
        app.settings.prefix(),
        app.keymap.leader.label()
    );
    f.render_widget(
        Paragraph::new(Span::styled(
            util::shorten(&hint, area.width as usize),
            app.theme.dim_style(),
        )),
        area,
    );
}

fn centered(area: Rect, width_pct: u16, height_pct: u16) -> Rect {
    let w = area.width * width_pct / 100;
    let h = area.height * height_pct / 100;
    Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w.max(40).min(area.width),
        height: h.max(8).min(area.height),
    }
}

fn draw_overlay(f: &mut Frame, app: &App, area: Rect, reserve_top: u16) {
    let theme = &app.theme;
    let Some(overlay) = &app.overlay else { return };
    // Keep the header greeting and tabs visible above overlays.
    let area = Rect {
        y: area.y + reserve_top,
        height: area.height.saturating_sub(reserve_top + 1),
        ..area
    };
    match overlay {
        Overlay::Text {
            title,
            body,
            scroll,
        } => {
            let rect = centered(area, 80, 80);
            f.render_widget(Clear, rect);
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.panel_style())
                .title(Span::styled(format!(" {title} "), theme.accent_style()));
            let inner = block.inner(rect);
            f.render_widget(block, rect);
            let width = inner.width.saturating_sub(1) as usize;
            let mut lines: Vec<Line> = Vec::new();
            for l in body.lines() {
                for w in util::wrap(l, width) {
                    lines.push(Line::from(Span::styled(w, theme.base())));
                }
            }
            let h = inner.height as usize;
            let start = (*scroll).min(lines.len().saturating_sub(1));
            let visible: Vec<Line> = lines.into_iter().skip(start).take(h).collect();
            f.render_widget(
                Paragraph::new(visible).style(theme.panel_style()),
                Rect {
                    x: inner.x + 2,
                    y: inner.y + 1,
                    width: inner.width.saturating_sub(4),
                    height: inner.height.saturating_sub(1),
                },
            );
        }
        Overlay::Picker {
            title,
            items,
            index,
            query,
        } => {
            draw_list_overlay(f, app, area, title, items, *index, false, Some(query));
        }
        Overlay::MultiPicker {
            title,
            items,
            index,
        } => {
            draw_list_overlay(f, app, area, title, items, *index, true, None);
        }
        Overlay::Settings { index } => {
            let rect = centered(area, 72, 80);
            f.render_widget(Clear, rect);
            let block = Block::default()
                .borders(Borders::ALL)
                .border_style(theme.border_style(true))
                .style(theme.panel_style())
                .title(Span::styled(" Settings ", theme.accent_style()));
            let inner = block.inner(rect);
            let inner_pad = Rect {
                x: inner.x + 2,
                y: inner.y + 1,
                width: inner.width.saturating_sub(4),
                height: inner.height.saturating_sub(1),
            };
            f.render_widget(block, rect);
            let items = app.settings_items();
            let list_items: Vec<ListItem> = items
                .iter()
                .enumerate()
                .map(|(i, (label, value, hint))| {
                    let selected = i == *index;
                    let style = if selected {
                        theme.accent_style().bg(Theme::color(&theme.bg))
                    } else {
                        theme.panel_style()
                    };
                    let marker = if selected { "❯ " } else { "  " };
                    ListItem::new(Line::from(vec![
                        Span::styled(format!("{marker}{label:<20}"), style),
                        Span::styled(format!("{value:<18}"), theme.fg_style(&theme.warning)),
                        Span::styled(util::shorten(hint, 30), theme.dim_style()),
                    ]))
                })
                .collect();
            f.render_widget(List::new(list_items).style(theme.panel_style()), inner_pad);
        }
    }
}

fn draw_list_overlay(
    f: &mut Frame,
    app: &App,
    area: Rect,
    title: &str,
    items: &[crate::app::PickerItem],
    index: usize,
    multi: bool,
    query: Option<&str>,
) {
    let theme = &app.theme;
    let rect = centered(area, 76, 70);
    f.render_widget(Clear, rect);
    let hint = if multi {
        " Enter toggle · Esc close "
    } else {
        " Type to search · ↑↓ move · Enter select · Esc close "
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(theme.border_style(true))
        .style(theme.panel_style())
        .title(Span::styled(format!(" {title} "), theme.accent_style()))
        .title_bottom(Span::styled(hint, theme.dim_style()));
    let inner = block.inner(rect);
    f.render_widget(block, rect);
    let filtered = match query {
        Some(q) => crate::app_settings::filtered_picker(items, q),
        None => items.to_vec(),
    };
    let (search_area, list_area) = match query {
        Some(q) => {
            let parts = Layout::vertical([Constraint::Length(1), Constraint::Min(1)]).split(inner);
            let text = if q.is_empty() {
                " Search: (type to filter)".to_string()
            } else {
                format!(" Search: {q}▌")
            };
            f.render_widget(
                Paragraph::new(Span::styled(text, theme.accent_style())).style(theme.panel_style()),
                parts[0],
            );
            (Some(parts[0]), parts[1])
        }
        None => (None, inner),
    };
    let _ = search_area;
    let height = list_area.height as usize;
    let start = index.saturating_sub(height.saturating_sub(1));
    let list_items: Vec<ListItem> = filtered
        .iter()
        .enumerate()
        .skip(start)
        .take(height)
        .map(|(i, item)| {
            let selected = i == index;
            let style = if selected {
                Style::default()
                    .fg(Theme::color(&theme.bg))
                    .bg(Theme::color(&theme.accent))
                    .add_modifier(Modifier::BOLD)
            } else {
                theme.panel_style()
            };
            let hint_style = if selected { style } else { theme.dim_style() };
            ListItem::new(Line::from(vec![
                Span::styled(if selected { "❯ " } else { "  " }.to_string(), style),
                Span::styled(item.label.clone(), style),
                Span::styled(format!("  {}", util::shorten(&item.hint, 48)), hint_style),
            ]))
        })
        .collect();
    let list_items = if list_items.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "  No matches",
            theme.dim_style(),
        )))]
    } else {
        list_items
    };
    f.render_widget(List::new(list_items).style(theme.panel_style()), list_area);
}

impl App {
    /// Completion candidates shown above the composer (kept separate so drawing is pure).
    pub fn tutorial_completions(&self) -> Vec<(String, String)> {
        if self.overlay.is_some() || self.running {
            return Vec::new();
        }
        self.inline_completions()
    }
}

/// Wrapping helper re-exported for the composer cursor math.
#[allow(dead_code)]
fn unused_wrap_reference() {
    let _ = Wrap::default();
}
