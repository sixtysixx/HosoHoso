# Themes

Themes control the TUI palette and the colours used in HTML exports.

## Built-in themes

| Name | Notes |
|---|---|
| `hoso` | Brand default: dark indigo canvas, lavender gradient (`#E4DAFF → #C9B8FF → #A78BFA`) |
| `hoso-light` | Light lavender variant |
| `dark` | Neutral dark |
| `light` | Neutral light |
| `system` | Terminal-native: no background override, ANSI colours only |

Choose one theme or an automatic pair: `"theme": "light/dark"` picks the first name for light
terminals and the second for dark terminals. Appearance is inferred from `COLORFGBG`, defaulting
to dark. `--theme <name>` (also `--use-theme`) overrides for one run.

## Selecting

- `/settings` → **Theme** cycles available themes.
- `settings.json`: `"theme": "hoso"`.
- `--theme hoso-light` on the command line.
- `/reload` after adding a custom theme.

## Custom themes

Drop a JSON or TOML file into `~/.hosoharness/themes/` or (trusted projects)
`<project>/.hoso/themes/`. `name` defaults to the file stem. `system` is reserved.

```toml
name = "hoso-violet"

bg = "#150D28"
panel = "#1B1033"
fg = "#EDE7FF"
dim = "#8B7FB0"
accent = "#A78BFA"
accent_alt = "#C9B8FF"
gradient_start = "#E4DAFF"
gradient_mid = "#C9B8FF"
gradient_end = "#A78BFA"
user = "#C9B8FF"
assistant = "#EDE7FF"
tool = "#7DD3FC"
success = "#86EFAC"
warning = "#FCD34D"
error = "#FB7185"
border = "#4C3A7A"
border_focus = "#A78BFA"
```

Values are `#RRGGBB` or ANSI names (`black`, `red`, `lightcyan`, `reset`, …). Missing fields
fall back to the `hoso` palette. A full example is in
[examples/themes/hoso-violet.toml](../examples/themes/hoso-violet.toml).

The header lockup, selection highlights and export accents use the gradient stops; for
24-bit terminals the header text is interpolated per character between `gradient_start` and
`gradient_end`.

## HTML export

`/export out.html` embeds the active theme as CSS custom properties
(`--hh-bg`, `--hh-panel`, `--hh-fg`, `--hh-accent`, …) in a self-contained page with the 細 mark.
