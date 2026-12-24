# Command reference

Prefix is `settings.slash_prefix` (default `/`). Everything here works with any prefix, e.g.
`|new` when `"slash_prefix": "|"`.

## Sessions and context

### `/new`
Starts a fresh session for the working directory. The previous session file stays on disk and
is listed by `/resume`.

### `/resume`
Opens a picker of sessions for the working directory (newest first, with message count, age and
a preview of the first user message). Selecting one loads its full tree; the active branch is
restored from the session's leaf marker.

### `/name [name]`
Without arguments prints the current name. With arguments appends a `session_name` entry and
updates the session header.

### `/session`
Shows id, name, directory, file path, creation time, entry counts (total and on the active
branch), message count, token estimate and the current model.

### `/tree`
Opens a picker of every entry in the session (`id · preview`). Selecting an entry checks it out
as the active leaf — the transcript is rebuilt from that branch and new messages continue from
there. The leaf is persisted in a `<session>.state.json` sidecar while it differs from the
newest entry.

### `/fork`
Opens a picker of user messages on the active branch. Selecting one creates a **new** session
file containing the branch up to the parent of that message, and puts the removed prompt in the
composer. The new session header records `parent_session`.

### `/clone`
Duplicates the active branch at its current position into a new session file (new id, same
messages and leaf).

### `/compact [instructions]`
Asks the selected model for a dense summary of the active conversation (optionally guided by
`instructions`), then appends a `compaction` entry. Earlier turns are replaced by the summary on
the active branch. With `snapcompact` enabled and a vision-capable model, the discarded history
is also rendered into bitmap frames via `oxi-snapcompact` and stored in
`~/.hosoharness/cache/snapcompact/<session>/`; they are replayed to vision models as image
blocks after the summary.

### `/import <path>`
Loads a JSONL session file, preserving its `id` and `cwd` from the header, and copies it into
the per-directory session store (with a numeric suffix if a file already exists). The imported
session becomes current. omp/Pi, Claude Code and Codex session files are auto-detected and
converted. Whole agent directories import with `hh import-omp [path]`, `hh import-pi [path]`,
`hh import-opencode [path]`, `hh import-claude [path]` and `hh import-codex [path]`.

## Snapshots

### `/undo`
Stages the rollback of the previous exchange:

1. The boundary is the most recent user message on the active branch.
2. Snapshot records attached to assistant steps after the boundary provide the changed paths.
3. Files are restored to their state in the earliest `before` snapshot (created files removed,
   modified files reverted).
4. The active leaf moves to the parent of the boundary message, the transcript is rebuilt, and
   the removed prompt is put back in the composer.
5. A rollback banner appears. Submitting the composer **commits** the rollback; `/redo` cancels
   it.

Refused while a turn is running. Works across restarts (the snapshot data lives in the session
file and the private object database).

### `/redo`
Cancels a staged rollback: restores files to the latest `after` snapshot of the reverted steps,
restores the previous leaf (conversation view) and clears the composer. Without a staged
rollback it reports that there is nothing to cancel.

## Export and share

### `/copy`
Copies the last assistant message to the clipboard (`clip.exe`, `pbcopy`, `wl-copy`, `xclip`,
`xsel`, falling back to OSC 52).

### `/export [path]`
`*.jsonl` writes the raw session JSONL. Anything else writes a self-contained HTML page
(default `hoso-session-<id>.html` in the working directory) with the active theme.

### `/share`
POSTs `{id, name, cwd, jsonl}` to `share_url` (settings or `HOSO_SHARE_URL`) and prints the
returned `url`. Without an endpoint it explains how to configure one.

## Runtime and project

### `/trust`
Toggles the trust decision for the working directory in `~/.hosoharness/trust.json` (and
`settings.trusted_projects`), then reloads resources so project-local skills, extensions,
themes, templates, MCP servers and `.agents/skills` take effect (or stop applying).

### `/mcp`
Without arguments: lists servers with origin, enabled state, exposure, connection status, tool
count and transport.

| Subcommand | Effect |
|---|---|
| `/mcp add <name> -- <command> [args…]` | Add a stdio server to user `mcp.json` and connect |
| `/mcp add <name> --url <url>` | Add a streamable-HTTP server |
| `/mcp remove <name>` | Remove the user-level entry |
| `/mcp enable <name>` / `/mcp disable <name>` | Persist enable state and connect/disconnect |
| `/mcp reconnect [name]` | Reconnect one or all servers |
| `/mcp exposure <name> direct\|deferred\|hidden` | Change how tools are advertised |
| `/mcp signin <name>` | Verify `bearerTokenEnvVar` for the server (static tokens; OAuth is not implemented) |

### `/reload`
Re-reads settings-driven resources: keybindings, extensions, skills, templates, themes, context
files, providers/models (with fresh probing), MCP connections and snapshot availability, then
runs `on_reload` hooks and prints a summary.

### `/hotkeys`
Shows the live keymap: leader key plus every action with its active combos.

### `/changelog`
Shows `~/.hosoharness/CHANGELOG.md` when present, otherwise the built-in changelog.

### `/quit`
Exits the TUI.

## Models and settings

### `/settings`
Opens the settings list. `Enter`/`→`/`Space` cycles the highlighted value (or opens a sub-picker
for Model and Scoped models); changes are saved immediately.

| Item | Values |
|---|---|
| Theme | available themes, cycles |
| Snapshots | on / off |
| Snapcompact | on / off |
| Auto-discovery | on / off |
| Slash prefix | `/ │ ! : .` |
| Leader key | `ctrl+x │ ctrl+b │ ctrl+space │ alt+x` |
| Thinking | off → low → medium → high → off |
| Compact threshold | 60–95 % |
| Max steps | 8–64 |
| Banner | on / off |
| Model | opens the model picker |
| Scoped models | opens the multi-select picker |

### `/model [provider/model]`
Without arguments opens a picker of discovered models (with vision/reasoning/context hints).
With a spec, selects the model, persists it to `settings.model` and appends a `model_change`
entry.

### `/thinking [level]`
Sets `off`, `minimal`, `low`, `medium` or `high`; without arguments cycles. Persists and records
a `thinking_change` entry.

### `/scoped-models`
Multi-select list; `Enter` toggles a model in `settings.scoped_models` (used by `<leader>m`
cycling). Empty means cycle all models.

### `/login [provider]`
Picker of providers when no argument is given. `/login <provider>` imports the provider's env
key into `auth.json`; `/login <provider> <key>` stores the given key; a bare provider with no
env key shows instructions.

### `/logout`
Picker of providers with saved credentials in `auth.json`; selecting one removes it and reloads.

## Other

- `/skill:<name> [args]` — load a skill body into the composer (with arguments appended).
- `/help` — full grouped command reference (also `<leader>k`).
- `/<template>` — expand a prompt template from `templates/` or an extension's `[[commands]]`.
- `hosoharness mcp …`, `hosoharness session list|show`, `hosoharness list` — CLI equivalents.
