# Configuration

HosoHarness reads user configuration from `~/.hosoharness/` (override with the
`HOSO_HARNESS_HOME` environment variable) and project configuration from
`<project>/.hoso/` once the project is trusted.

## Data directory

```
~/.hosoharness/
├── settings.json        # user settings
├── models.json          # custom providers
├── mcp.json             # MCP servers (user level)
├── keybinds.json        # keybinding overrides
├── auth.json            # credentials saved by /login
├── trust.json           # trusted project paths
├── CHANGELOG.md         # optional; overrides /changelog content
├── themes/              # *.toml / *.json themes
├── skills/              # skills (dirs with SKILL.md or standalone .md)
├── extensions/          # <name>/extension.toml
├── templates/           # <name>.md prompt templates
├── plugins/             # reserved
├── sessions/--<cwd>--/  # <timestamp>_<session-id>.jsonl + .state.json
├── cache/               # models-<provider>.json (24h), snapcompact/<session>/frame-NNN.png
└── snapshots.git/       # private Git object database for snapshots
```

## settings.json

All fields are optional; defaults are shown.

```json
{
  "model": null,
  "thinking": "off",
  "theme": "hoso",
  "slash_prefix": "/",
  "leader_key": "ctrl+x",
  "snapshots": true,
  "snapcompact": true,
  "auto_discovery": true,
  "scoped_models": [],
  "trusted_projects": [],
  "web_search": {
    "providers": ["tinyfish", "parallel"],
    "tinyfish_key_env": "TINYFISH_API_KEY",
    "parallel_key_env": "PARALLEL_API_KEY",
    "max_results": 6
  },
  "compact_threshold_percent": 80,
  "max_steps": 24,
  "keybinds": {},
  "extensions_enabled": {},
  "mcp_enabled": {},
  "share_url": null,
  "show_banner": true
}
```

### Slash command prefix

`slash_prefix` (default `/`) introduces every command. Set it to `|` and commands become
`|new`, `|model openai/gpt-4.1`, `|skill:pdf-tools` and so on. `--prefix <p>` overrides for a
single run; `/settings` cycles `/ | ! : .`.

### thinking

One of `off`, `minimal`, `low`, `medium`, `high`. Maps to Anthropic extended thinking budgets
(`budget_tokens`) and OpenAI-style `reasoning_effort`. Cycle with `<leader>t` or `/thinking`.

### scoped-models

`/scoped-models` toggles which models are in interactive cycling (`<leader>m`). When empty, all
available models cycle.

### Project trust

Trust decisions live in `trust.json`:

```json
{ "trusted": ["C:\\Users\\you\\src\\my-app"] }
```

`/trust` toggles trust for the current directory. Trust enables `<project>/.hoso/mcp.json`,
`.hoso/skills/`, `.hoso/extensions/`, `.hoso/themes/`, `.hoso/templates/` and `.agents/skills/`
inside the project.

## Providers

Built-in providers are probed when their API key environment variable (or a key saved with
`/login`) is present:

| id | base URL | env |
|---|---|---|
| openai | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| anthropic | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` |
| openrouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| deepseek | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` |
| groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| mistral | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` |
| xai | `https://api.x.ai/v1` | `XAI_API_KEY` |
| gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` |
| cerebras | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` |
| together | `https://api.together.xyz/v1` | `TOGETHER_API_KEY` |
| fireworks | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` |
| hosohoso | `http://localhost:8000/v1` (or `HOSOHO_BASE_URL`) | `HOSOHOSO_API_KEY` (optional) |
| ollama | `http://localhost:11434/v1` (or `OLLAMA_HOST`) | optional |
| lmstudio | `http://localhost:1234/v1` | optional |

Auto-discovery calls `GET {base}/models` with the provider's auth headers and caches the result
for 24 hours in `cache/models-<provider>.json`. `/reload` refreshes it; `HOSO_NO_PROBE=1` skips
probing.

Custom providers: `models.json` (see [examples/models.json](../examples/models.json)).

```json
{
  "providers": {
    "<id>": {
      "baseUrl": "https://host/v1",
      "api": "openai-completions | anthropic-messages",
      "apiKey": "…",
      "apiKeyEnv": "ENV_NAME",
      "headers": { "X-Key": "value" },
      "local": false,
      "models": [
        { "id": "model-id", "name": "Display", "contextWindow": "200k",
          "maxTokens": 8192, "vision": true, "reasoning": true },
        "plain-model-id"
      ]
    }
  }
}
```

## MCP servers

`~/.hosoharness/mcp.json` (and `<project>/.hoso/mcp.json` for trusted projects):

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
      "env": { "KEY": "${ENV_VAR}" },
      "enabled": true,
      "exposure": "direct"
    },
    "docs": {
      "url": "https://example.com/mcp",
      "headers": { "X-Key": "value" },
      "bearerTokenEnvVar": "DOCS_TOKEN",
      "exposure": "deferred",
      "toolExposure": ["search", "fetch"]
    }
  }
}
```

- **`exposure`**: `direct` (all tools advertised as `mcp__<server>__<tool>`), `deferred` (one
  meta-tool `mcp__<server>__invoke` with `{tool, arguments}`), `hidden` (not advertised to the
  model, still inspectable with `/mcp`).
- **`toolExposure`**: allowlist of tool names for `direct` servers.
- A project entry with only `enabled` / `exposure` / `toolExposure` overrides the user-level
  server of the same name and keeps its transport.
- `${VAR}` references inside `env` and `headers` values are expanded from the environment.

CLI: `hosoharness mcp list | add <name> -- <cmd…> | add-http <name> <url> | remove <name> |
enable <name> | disable <name>`. In-session: `/mcp` (then subcommands, see
[COMMANDS.md](COMMANDS.md)).

## Keybindings

Combos are `modifier+key` (`ctrl+shift+p`, `alt+enter`, `f1`, `esc`, `space`) or a leader
sequence (`leader+u`). The leader key comes from `settings.leader_key` (default `ctrl+x`).

Overrides: `~/.hosoharness/keybinds.json` (action → combo) or `settings.keybinds`.

| Action | Default |
|---|---|
| `submit` | `enter` |
| `newline` | `shift+enter`, `alt+enter`, `ctrl+j` |
| `interrupt` | `esc` |
| `undo` | `leader+u` |
| `redo` | `leader+r` |
| `quit` | `ctrl+c` (also `ctrl+c` twice in the composer) |
| `hotkeys` | `f1` |
| `settings` | `leader+s` |
| `reload` | `leader+l` |
| `copy_last` | `leader+c` |
| `cycle_model` | `leader+m` |
| `cycle_thinking` | `leader+t` |
| `attach_file` | `leader+o` |
| `scroll_up` / `scroll_down` | `up` / `down` |
| `page_up` / `page_down` | `pageup` / `pagedown` |
| `bottom` | `end` |
| `session_tree` | `leader+b` |
| `command_palette` | `leader+k` (opens command help) |

`/hotkeys` shows the live table; `/reload` re-reads overrides.

## Context files

Markdown context files are discovered from the working directory up to the repository root
(first `.git` found) or the home directory, and injected into the system prompt with a visible
path header (nearer files come last and override more distant ones):

`AGENTS.md`, `agents.md`, `CLAUDE.md`, `DESIGN.md`, `design.md`, `ARCHITECTURE.md`,
`CONTRIBUTING.md`, `STYLE.md`, `HOSO.md`, `conventions.md`.

## Environment variables

| Variable | Purpose |
|---|---|
| `HOSO_HARNESS_HOME` | Override `~/.hosoharness` |
| `HOSO_SHARE_URL` | Share endpoint for `/share` |
| `HOSO_NO_PROBE` | Skip `/v1/models` probing (use cache only) |
| `HOSO_HOOK_TIMEOUT_MS` | Extension hook timeout (default 15000) |
| `TINYFISH_API_KEY`, `PARALLEL_API_KEY` | Free web search providers |
| `COLORFGBG` | Used for `light/dark` theme pairing when the terminal does not report it |
| `<PROVIDER>_API_KEY` | Provider credentials |
