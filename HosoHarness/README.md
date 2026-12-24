<p align="center">
  <img src="assets/banner.svg" alt="HosoHarness" width="520">
</p>

**HosoHarness** (short name **Hoso**; 細 / ほそ) is a Rust terminal coding-agent harness in the
[HosoHoso](../localAI) family. It pairs OpenAI-compatible and Anthropic-compatible model
providers with MCP servers, skills, themes, extensions/hooks, custom providers, configurable
keybindings, markdown context files (`AGENTS.md`, `DESIGN.md`, …), tree-structured sessions and
file-aware `/undo` / `/redo` snapshots.

It is inspired by [croft](https://github.com/vitali87/croft) (a VSCode-style TUI in Rust) and
follows the configuration conventions of [Pi](https://docs.earendil.com/pi/latest),
[opencode](https://opencode.ai/docs/), [omp](https://omp.sh/docs) and
[pikachu.sh](https://www.pikachu.sh/#overview).

```
  細  HosoHarness  v0.1.0  ·  mock/mock-vision  ·  thinking off  ·  trusted
  / for commands · @ to attach files · ctrl+x+u undo · ctrl+x+r redo · F1 hotkeys
```

---

## Install and build

Requirements: Rust 1.96+ (edition 2024) and `git` on `PATH`.

```sh
cargo build --release          # target/release/hh(.exe)
cargo install --path .         # installs `hh` on PATH
cargo test                     # serial test run (see .cargo/config.toml)
```

Run:

```sh
hh                       # interactive TUI in the current directory
hh -p "fix the build"    # non-interactive: run the prompt, print the answer, exit
hh -c                    # continue the most recent session for this directory
hh --model openai/gpt-4.1 --theme hoso-light
hh --prefix "|"          # use |new, |model … for this run
hh mcp list              # CLI management of MCP servers
hh list                  # themes, skills, extensions, MCP, providers, models
hh session list          # sessions for the working directory
hh import-omp            # import ~/.omp/agent (or pass a path)
hh import-pi             # import ~/.pi/agent
hh import-opencode       # import ~/.local/share/opencode
hh import-claude         # import ~/.claude/projects + skills
hh import-codex          # import ~/.codex/sessions
```

### Importing existing agent workspaces

`hh import-omp [path]` copies an [oh-my-pi](https://omp.sh/docs) agent directory
(default `~/.omp/agent`) into the HosoHarness home: custom providers from
`custom-providers.json` and `models.yaml` (API keys moved to `auth.json`), MCP servers from
`mcp.json`, `managed-skills/` skills, relevant `config.yml` settings (default model, thinking
level, compaction threshold) and every session under `sessions/`. omp `toolCall` / `toolResult`
messages, titles, model/thinking changes and compactions are converted to HosoHarness session
entries; unmodelled omp entries are skipped. Conditional omp `rules/` are not imported.

Other harnesses import with their own subcommand:

- `hh import-pi [path]` — Pi (`~/.pi/agent`): providers, MCP, skills, settings, trust and sessions.
- `hh import-opencode [path]` — opencode (`~/.local/share/opencode/opencode.db` + `opencode.json`):
  sessions, providers, API keys and MCP servers.
- `hh import-claude [path]` — Claude Code (`~/.claude`): sessions under `projects/` and skills.
- `hh import-codex [path]` — Codex CLI (`~/.codex`): rollouts under `sessions/`.

`/import <path>` auto-detects and converts a single omp/Pi, Claude Code or Codex session JSONL.

## Model providers

Set a provider key and HosoHarness discovers models automatically at startup
(`--no-discovery` or `"auto_discovery": false` disables probing):

| Provider | Env var | Protocol |
|---|---|---|
| openai | `OPENAI_API_KEY` | OpenAI `/chat/completions` |
| anthropic | `ANTHROPIC_API_KEY` | Anthropic `/messages` |
| openrouter, deepseek, groq, mistral, xai, gemini, cerebras, together, fireworks | `<NAME>_API_KEY` | OpenAI-compatible |
| hosohoso* (`http://localhost:8000/v1`), ollama* (`:11434`), lmstudio* (`:1234`) | optional (`HOSOHOSO_API_KEY`, `OLLAMA_HOST`) | OpenAI-compatible |

\* local providers need no key and are probed only when reachable.

**Custom providers** go in `~/.hosoharness/models.json` — any OpenAI-compatible or
Anthropic-compatible URL works ([examples/models.json](examples/models.json)):

```json
{
  "providers": {
    "pawbs": {
      "baseUrl": "https://pawbs.example.com/v1",
      "api": "openai-completions",
      "apiKeyEnv": "PAWBS_API_KEY",
      "headers": { "X-Title": "HosoHarness" },
      "models": [
        { "id": "deepseek-v4.1-flash-1214", "contextWindow": "200k", "reasoning": true },
        { "id": "vision-small", "vision": true }
      ]
    },
    "anthropic-proxy": {
      "baseUrl": "https://proxy.example.com/v1",
      "api": "anthropic-messages",
      "apiKey": "sk-...",
      "models": ["claude-sonnet-4-5"]
    }
  }
}
```

`/login [provider]` imports an env key into `auth.json` (or accepts `/login provider <key>`);
`/logout` removes saved credentials.

## Web search

Free providers are used by default, in this order:

1. **TinyFish** — `TINYFISH_API_KEY` (free tier, 30 req/min, 500 req/hour; key from
   <https://agent.tinyfish.ai>). Used for both `web_search` and `fetch_url`.
2. **Parallel** — `PARALLEL_API_KEY` (`POST https://api.parallel.ai/v1/search`), fallback.

Configure order/env names in `settings.web_search`. Additional providers can be added by
implementing one function in [`src/tools/web.rs`](src/tools/web.rs).

## Commands

Slash commands are on by default with the `/` prefix. Change it per run with `--prefix "|"`
or persistently with `"slash_prefix": "|"` in `settings.json` (or cycle it in `/settings`).
Prompt templates and extension commands are reachable through the same prefix.

### Sessions and context

| Command | Description |
|---|---|
| `/new` | Start a new session |
| `/resume` | Resume another session |
| `/name [name]` | Set the session display name, or show the current name when omitted |
| `/session` | Show current session information and statistics |
| `/tree` | Navigate the session tree |
| `/fork` | Create a new session from an earlier user message |
| `/clone` | Duplicate the current session at its current position |
| `/compact [instructions]` | Compact the current context, optionally with custom instructions |
| `/import <path>` | Import a JSONL session, preserving its ID and working directory |

### Export and share

| Command | Description |
|---|---|
| `/copy` | Copy the last assistant message |
| `/export [path]` | Export the session as HTML or JSONL |
| `/share` | Upload the session and return a viewer link |

### Runtime and project

| Command | Description |
|---|---|
| `/trust` | Save a project trust decision for future HosoHarness processes |
| `/mcp` | Manage MCP servers: sign in, reconnect, enable or disable, and change exposure |
| `/reload` | Reload keybindings, extensions, skills, templates, themes, and context files |
| `/hotkeys` | Show active keyboard shortcuts |
| `/changelog` | Show changelog entries |
| `/quit` | Quit HosoHarness |

### Models and settings

| Command | Description |
|---|---|
| `/settings` | Open settings |
| `/model [provider/model]` | Select a model |
| `/thinking [level]` | Set the thinking level (`off`, `minimal`, `low`, `medium`, `high`) |
| `/scoped-models` | Configure the models used by interactive cycling |
| `/login [provider]` | Add provider authentication |
| `/logout` | Remove provider authentication |

Also: `/skill:<name> [args]` force-loads a skill, `/help` lists everything, and any file in
`~/.hosoharness/templates/<name>.md` or an extension's `[[commands]]` becomes `/<name>`.

## Snapshots

Snapshots let you undo recent conversation and file changes together. Run `/undo` after a
response you want to revise; HosoHarness stages the rollback, restores affected files and puts
the removed prompt back in the composer. Submit the edited prompt to commit the rollback, or
run `/redo` to cancel it and restore the conversation and files you had before `/undo`.

| Action | Command | Shortcut |
|---|---|---|
| Stage the previous message rollback | `/undo` | `<leader>u` (default `ctrl+x u`) |
| Cancel the staged rollback | `/redo` | `<leader>r` (default `ctrl+x r`) |

For each model step, HosoHarness captures a snapshot immediately before the model call
(**A**) and another when the step reaches a recorded success or failure (**B**). The assistant
message records the paths that changed between them.

```
before model step ── snapshot A
model edits src/api.ts
step finishes ────── snapshot B ── changed: src/api.ts
```

Capture is best effort — if either snapshot is unavailable the conversation continues, but that
step may have no file changes to restore.

| Content | Captured | Example |
|---|---|---|
| Tracked files in the active directory | Yes | `packages/app/src/app.tsx` |
| Non-ignored untracked files up to 2 MiB each | Yes | `packages/app/notes.txt` |
| Git-ignored files | No | `packages/app/dist/app.js` |
| Individual untracked files larger than 2 MiB | No | `packages/app/debug.log` |
| Files outside the active directory | No | `packages/server/src/index.ts` |
| Git metadata and other side effects | No | commits, branches, databases, processes |

A rollback restores only paths attributed to assistant steps after the selected boundary. Each
path returns to its state before the first reverted step; a file created by those steps is
removed if it did not exist then. Paths not attributed to those steps are left alone.

Snapshots are stored locally in a separate internal Git object database under the data
directory (`~/.hosoharness/snapshots.git`). Capture does not create commits, move branches, or
change your repository's index — your repository remains an ordinary dirty worktree:

```sh
git status --short    # unchanged by capture
git diff --stat
git diff
```

Disabling snapshots (`"snapshots": false` or `--no-snapshots`) does not delete stored objects.
Conversation rollback remains available, but without a captured filesystem state it cannot
restore related file changes.

Snapshots are a convenience, not a transaction or backup:

- Shell commands can change services, processes, network resources, databases, Git state,
  ignored output, or files outside the active directory; restoring a snapshot does not reverse
  those effects.
- Interrupted or failed work can leave changes when capture fails or no usable snapshot pair
  exists.
- Restoring affected paths overwrites their current contents, and cancelling a staged rollback
  can also overwrite later edits.
- HosoHarness rejects rollback while a session is running, but external editors and commands
  can still change the worktree between capture and restoration.
- Commit or back up important work before using `/undo` on a dirty worktree.
- Snapshot objects can contain complete file contents: treat `~/.hosoharness/` as sensitive.

## Compaction

`/compact [instructions]` asks the selected model for a dense summary and appends a compaction
entry; earlier turns are replaced by that summary on the active branch.

When the model is vision-capable and `snapcompact` is enabled (default), HosoHarness also
renders the discarded history into bitmap frames with
[`oxi-snapcompact`](https://docs.rs/oxi-snapcompact/latest/oxi_snapcompact/) — no extra LLM call.
Frames are stored under `~/.hosoharness/cache/snapcompact/<session>/` and are replayed as image
blocks to vision models alongside the summary. Disable with `"snapcompact": false` or
`--no-snapcompact`.

## `@` attachments

Type `@` in the composer to attach a file; completion scans the **current directory only**.
Sub-paths stay inside the working directory (`@src/ma` → `@src/main.rs`). To scope outside it,
type a full path explicitly (`@/etc/hosts`, `@~/notes.txt`, `@C:/temp/a.txt`).

Text files are inlined as fenced blocks (up to 512 KiB); images (png/jpg/gif/webp/bmp) become
image blocks for vision models.

## Extensibility

| Feature | Location | Docs |
|---|---|---|
| MCP servers | `~/.hosoharness/mcp.json`, `<project>/.hoso/mcp.json` | [docs/CONFIGURATION.md](docs/CONFIGURATION.md#mcp-servers) |
| Skills | `~/.hosoharness/skills/**/SKILL.md`, `~/.agents/skills/`, `<project>/.hoso/skills/`, `.agents/skills/` | [docs/EXTENSIONS.md](docs/EXTENSIONS.md#skills) |
| Extensions + hooks | `~/.hosoharness/extensions/<name>/extension.toml`, `<project>/.hoso/extensions/` | [docs/EXTENSIONS.md](docs/EXTENSIONS.md) |
| Themes | `~/.hosoharness/themes/*.{toml,json}`, `<project>/.hoso/themes/` | [docs/THEMES.md](docs/THEMES.md) |
| Templates | `~/.hosoharness/templates/<name>.md` | [docs/EXTENSIONS.md](docs/EXTENSIONS.md#templates) |
| Keybindings | `~/.hosoharness/keybinds.json`, `settings.keybinds` | [docs/CONFIGURATION.md](docs/CONFIGURATION.md#keybindings) |
| Custom providers | `~/.hosoharness/models.json` | [docs/CONFIGURATION.md](docs/CONFIGURATION.md#providers) |
| Context files | `AGENTS.md`, `CLAUDE.md`, `DESIGN.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `STYLE.md`, `HOSO.md` up the tree | [docs/CONFIGURATION.md](docs/CONFIGURATION.md#context-files) |

Project-local resources (`.hoso/`) load only after `/trust` (or `hosoharness` run with the
project already trusted in `~/.hosoharness/trust.json`).

## Layout of the data directory

```
~/.hosoharness/
├── settings.json        # settings (theme, prefix, snapshots, scoped models, …)
├── models.json          # custom providers
├── mcp.json             # MCP servers (user level)
├── keybinds.json        # keybinding overrides
├── auth.json            # credentials saved by /login
├── trust.json           # trusted project paths
├── themes/  skills/  extensions/  templates/
├── sessions/--<cwd>--/<ts>_<session-id>.jsonl
├── cache/               # model lists (24h), snapcompact frames
└── snapshots.git/       # private snapshot object database
```

## Known limitations

- `/share` needs a self-hosted endpoint (`share_url` in settings or `HOSO_SHARE_URL`); no
  default public host is bundled.
- MCP interactive OAuth is not implemented; use static `headers` or `bearerTokenEnvVar`.
- `/see`-style image viewing and `/redo` across processes are not supported (`/redo` cancels a
  rollback staged in the same process; `/undo` itself works across restarts).
- The TUI is single-pane (transcript + composer + overlays); croft-style split panes and
  built-in editor are out of scope for 0.1.

## Lineage and licence

HosoHarness is MIT licensed. Inspiration and conventions: croft (MIT), Pi (earendil-works),
opencode, omp (`snapcompact` design), pikachu.sh. Bitmap-frame compaction uses
[`oxi-snapcompact`](https://docs.rs/oxi-snapcompact/latest/oxi_snapcompact/) (MIT).
Branding follows HosoHoso (`../localAI`): mark 細, dark indigo `#1B1033`, lavender gradient
`#E4DAFF → #C9B8FF → #A78BFA`.
