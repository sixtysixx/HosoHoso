# Repository Guidelines — HosoHarness

HosoHarness (細) is a Rust terminal coding-agent harness in the HosoHoso family. Single crate
`hosoharness`, binary `hosoharness`, edition 2024, MSRV 1.96.

## Architecture and data flow

- `src/main.rs` (clap CLI) builds an `App` (`src/app.rs`) and either opens the ratatui TUI
  (`src/tui.rs`) or runs headless (`-p`).
- `App` owns settings, theme, keymap, provider registry, session, skills, extensions, MCP
  registry, web context and snapshots. Slash commands are dispatched from
  `src/app_commands.rs` and `src/app_settings.rs`; the command table and prefix parsing live
  in `src/commands.rs`.
- A user prompt spawns a worker thread running `agent::run` (`src/agent.rs`):
  snapshot A → stream completion (`src/provider/{openai,anthropic}.rs`) → execute tool calls
  (`src/tools/`, plus MCP tools via `src/mcp.rs`) → snapshot B → record changed paths. Events
  flow back over `mpsc` (`WorkerMsg`), and `agent::commit_turn` appends to the JSONL session.
- Sessions (`src/session.rs`) are tree-structured (`id`/`parentId`) JSONL files under
  `~/.hosoharness/sessions/--<cwd>--/`. `messages_for(vision)` replays the active branch,
  applying compaction entries (and inlining snapcompact frames for vision models).
- Snapshots (`src/snapshots.rs`) store file blobs in a private bare Git repo
  (`~/.hosoharness/snapshots.git`) using plumbing only (hash-object, temp index, write-tree,
  ls-tree, cat-file). They never touch the user's index/HEAD/branches.
- Compaction (`src/compact.rs`) = LLM summary + `oxi-snapcompact` bitmap frames for vision
  models.
- Context markdown (`src/context.rs`) and skills (`src/skills.rs`) are injected into the
  system prompt built by `agent::build_system_prompt`.

## Key directories

| Path | Purpose |
|---|---|
| `src/` | All library + binary code (see module map in `docs/ARCHITECTURE.md`) |
| `src/provider/` | OpenAI/Anthropic wire protocols, registry, model discovery |
| `src/tools/` | Model-facing tools (`fs.rs`, `web.rs`, `mod.rs` dispatch) |
| `tests/` | Integration tests + Python mock servers (`mock_openai_server.py`, `mock_mcp_server.py`) |
| `docs/` | `CONFIGURATION.md`, `COMMANDS.md`, `EXTENSIONS.md`, `THEMES.md`, `ARCHITECTURE.md` |
| `examples/` | Copy-paste `models.json`, `mcp.json`, `keybinds.json`, theme, skill, extension, template |
| `scripts/smoke.sh` | End-to-end smoke test against the mock provider |

## Development commands

```sh
cargo build                       # debug binary at target/debug/hosoharness
cargo build --release
cargo test                         # serial (RUST_TEST_THREADS=1 via .cargo/config.toml)
cargo test --test core             # unit/integration suite
cargo test --test app_flow         # App-level command flows, undo/redo
cargo test --test mcp_smoke        # stdio MCP client (skips if python absent)
sh scripts/smoke.sh                # end-to-end with mock provider (OpenAI + Anthropic)
```

## Conventions and patterns

- Errors: `anyhow::Result` at boundaries, `bail!`/`anyhow!` for expected failures; tool failures
  are returned to the model as `ToolOutcome::err` text, never panics.
- Providers emit `types::StreamEvent`s and are provider-agnostic above `ChatRequest::stream`.
- `App` state is plain data; rendering lives in `tui.rs` and must not mutate state.
- Settings are `#[serde(default)]` structs in `src/config.rs`; every new field needs a default.
- Tests isolate `HOSO_HARNESS_HOME` into temp dirs; tests must not hit the network
  (`HOSO_NO_PROBE=1`, `auto_discovery: false`).
- Windows-specific care: strip `\\?\` verbatim prefixes (`paths::canonicalize_dir`), keep session
  slugs filesystem-safe (`paths::slug_for_cwd`), use `cmd /C` for shell hooks/commands.

## Important files

- `src/agent.rs` — agent loop, hooks, snapshot attribution (`commit_turn`).
- `src/session.rs` — entry schema, tree, compaction replay, fork/clone/import.
- `src/snapshots.rs` — capture/diff/restore.
- `src/app_commands.rs` — `/undo`, `/redo`, `/compact`, `/mcp`, `/export`, …
- `src/commands.rs` — command table (must stay in sync with `docs/COMMANDS.md` and README).
- `src/mcp.rs` — MCP config merge + client + registry.

## Tool routing rules

- Prefer ARIVE semantic LSP tools (`get_symbols_overview`, `find_symbol`,
  `find_referencing_symbols`, `get_diagnostics`, `rename_symbol`, `replace_symbol_body`) over
  grep for symbols.
- Use `rag_query` for conceptual search, `mem_recall` / `mem_remember` for durable decisions.
- Route shell commands and parallel checks through `sh_run` / `sh_run_batch` / `sh_session`
  instead of spawning shells directly.
- Note: `sh_run`'s in-process shell does not expand some shell constructs (heredocs, `$(...)`,
  `sed -i`); prefer the `write` tool for files and `bash`/`sh` only where required.
