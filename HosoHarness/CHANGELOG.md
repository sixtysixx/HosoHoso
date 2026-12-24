# Changelog

## 0.1.0

Initial release of HosoHarness (細).

### Providers
- OpenAI-compatible `/chat/completions` and Anthropic `/messages` streaming clients.
- Auto-discovery of provider models from environment keys and `GET {base}/models`
  with a 24h cache; `--no-discovery` opts out.
- Custom providers through `~/.hosoharness/models.json` (`baseUrl`, `api`,
  `apiKey`/`apiKeyEnv`, `headers`, `models`).
- Built-in providers: openai, anthropic, openrouter, deepseek, groq, mistral, xai,
  gemini, cerebras, together, fireworks, plus local hosohoso, ollama and lmstudio.

### Agent
- Tool loop with `read_file`, `write_file`, `edit_file`, `list_dir`, `glob`,
  `grep`, `bash`, `load_skill`, `web_search`, `fetch_url` and MCP tools.
- Free web search: TinyFish first, Parallel as fallback (keys via env).
- `@` attachments with completion that scans the working directory only;
  full paths (absolute, `~/…`, drive-qualified) scope outside explicitly.
- System prompt includes context files (`AGENTS.md`, `DESIGN.md`, …), skills and
  project trust state.

### Sessions
- Tree-structured JSONL sessions with `id`/`parentId`, v3 header, per-cwd storage.
- `/new`, `/resume`, `/name`, `/session`, `/tree`, `/fork`, `/clone`,
  `/compact`, `/import`, `/export` (HTML/JSONL), `/copy`, `/share`.

### Snapshots
- Per-step filesystem capture in a private Git object database
  (`~/.hosoharness/snapshots.git`); no commits, branches or index writes in the
  user's repository.
- `/undo` stages a rollback, restores attributed files and puts the prompt back
  in the composer; submitting commits it, `/redo` cancels it.

### Compaction
- LLM summarization plus bitmap-frame compaction through `oxi-snapcompact` for
  vision models; frames are stored under `~/.hosoharness/cache/snapcompact/` and
  replayed to vision models with the summary.

### Importers
- `hh import-omp [path]` imports an oh-my-pi `.omp/agent` workspace:
  custom providers (`custom-providers.json`, `models.yaml`), API keys, MCP servers,
  `managed-skills` skills, selected `config.yml` settings and all sessions.
- `hh import-pi [path]` imports a Pi `~/.pi/agent` workspace (providers, keys, MCP,
  skills, settings, trust and sessions).
- `hh import-opencode [path]` imports opencode sessions from `opencode.db` plus
  providers, API keys and MCP servers from `opencode.json`.
- `hh import-claude [path]` imports Claude Code sessions and skills.
- `hh import-codex [path]` imports Codex CLI rollout sessions.
- `/import <path>` auto-detects omp/Pi, Claude Code and Codex session JSONL.

### Interface
- Binary renamed to `hh`; charcoal `#0c0c0c` theme background with lavender accents.
- Command and attachment suggestions render above the composer; small ASCII
  mascot in the bottom-right corner of the transcript.

### Extensibility
- MCP servers over stdio and streamable HTTP with exposure modes
  (`direct`, `deferred`, `hidden`), enable/disable, reconnect and `/mcp` management.
- Skills (`SKILL.md`, Agent Skills spec), prompt templates, extension manifests
  with lifecycle hooks (veto on `on_tool_call`), custom themes, keybinding
  overrides, configurable slash prefix (default `/`).
