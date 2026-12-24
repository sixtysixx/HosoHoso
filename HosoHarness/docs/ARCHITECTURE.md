# Architecture

HosoHarness is a single Rust crate (`hosoharness`) with a thin binary (`src/main.rs`) and a
library (`src/lib.rs`). The interactive TUI and the non-interactive (`-p`) runner share the same
`App` state machine, so every slash command behaves identically in both modes.

## Module map

```
src/
├── main.rs          CLI (clap): run TUI, -p print mode, mcp/session/list subcommands
├── lib.rs           module wiring
├── types.rs         Message, ContentBlock, ToolSpec, StreamEvent, MessageBuilder, Usage
├── util.rs          ISO timestamps, wrapping, shortening
├── paths.rs         data directory layout, per-cwd session slugs, context file names
├── config.rs        Settings, ThinkingLevel, TrustStore, AuthStore
├── theme.rs         Theme palettes, built-ins, custom TOML/JSON, gradient, CSS vars
├── keybinds.rs      chords, leader sequences, defaults, overrides, action table
├── frontmatter.rs   minimal YAML-ish frontmatter parser (skills, templates)
├── context.rs       AGENTS.md / DESIGN.md discovery and prompt rendering
├── skills.rs        SKILL.md discovery, index for the prompt, /skill expansion
├── extensions.rs    extension manifests, hook execution (with timeout + veto), templates
├── mcp.rs           MCP config merge, stdio + streamable-HTTP client, tool registry
├── attachments.rs   @-token extraction, cwd-only completion, inline text/image blocks
├── provider/
│   ├── mod.rs       ApiKind, ModelInfo, Provider, built-in table, Registry, ChatRequest
│   ├── openai.rs    /chat/completions SSE client (text, reasoning, tool calls)
│   ├── anthropic.rs /messages SSE client (text, thinking, tool_use input_json_delta)
│   └── discover.rs  GET {base}/models with 24h cache
├── tools/
│   ├── mod.rs       tool specs and dispatch (incl. mcp__<server>__<tool>)
│   ├── fs.rs        read/write/edit/list/glob/grep/bash (+ glob matcher)
│   └── web.rs       web_search (TinyFish → Parallel), fetch_url, HTML→text
├── session.rs       JSONL store, tree (id/parentId), compaction replay, fork/clone/import
├── omp_import.rs    oh-my-pi (.omp/agent) and Pi importer: providers, MCP, skills, settings, sessions
├── opencode_import.rs opencode SQLite + config importer
├── claude_import.rs Claude Code sessions and skills importer
├── codex_import.rs  Codex CLI rollout importer
├── snapshots.rs     private Git object DB capture, diff, restore
├── compact.rs       transcript builder, LLM summarization, oxi-snapcompact frames
├── export.rs        JSONL and self-contained HTML export
├── share.rs         share endpoint client
├── agent.rs         system prompt, agent loop, hooks, per-step snapshots, commit_turn
├── commands.rs      command table, prefix parsing, completion, /mcp argument parsing
├── app.rs           App state, transcript items, turn worker, clipboard
├── app_commands.rs  command execution: sessions, snapshots, export, runtime
├── app_settings.rs  model/settings/login commands, overlays, inline completion
└── tui.rs           ratatui rendering and key handling
```

## Message and provider flow

`types::Message` holds `ContentBlock`s (`text`, `thinking`, `image`, `tool_use`,
`tool_result`). Each provider module converts these to its wire format and emits
`StreamEvent`s (`TextDelta`, `ThinkingDelta`, `ToolUseStart/Delta/End`, `Done{stop, usage}`).
`MessageBuilder` folds events into the final assistant message and usage counters.

`ChatRequest::stream` dispatches on `ApiKind`:

- **OpenAI-compatible** — `POST {base}/chat/completions` with `stream: true`,
  `stream_options.include_usage`, `tools` as function definitions, tool results as
  `role: "tool"` messages, reasoning deltas from `reasoning_content` / `reasoning`, and
  `reasoning_effort` for thinking levels.
- **Anthropic** — `POST {base}/messages` with `anthropic-version: 2023-06-01`, `system` at the
  top level, `tool_use` / `tool_result` blocks, `thinking` budgets for thinking levels.

Both clients stream incrementally (`as_reader()` on the response body) so the TUI updates while
tokens arrive.

## Agent loop (`agent::run`)

Runs on a worker thread per user turn:

```
for step in 0..max_steps:
    snapshot A (if enabled)
    stream model completion (events forwarded to UI)
    append assistant message
    if tool_calls: run each tool (on_tool_call hook may veto), append tool results
    snapshot B
    changed = diff(A, B) → recorded as a StepSnapshot
    if no tool calls or stop == error: break
run on_agent_end hooks
```

`commit_turn` appends the new messages to the session, and after each assistant message appends a
`custom` entry (`custom_type: "snapshot"`) carrying `before`, `after`, `changed` and
`step_entry_id` — kept on the active branch so `/undo` can find it later.

The UI communicates with the worker over an mpsc channel (`WorkerMsg::Event` / `Finished`); a
forwarder thread preserves event ordering before `Finished`. Cancellation is an `AtomicBool`
set by `Esc` or `Ctrl+C`.

## Session model

Each JSONL file starts with a `{"type":"session"}` header (`id`, `version: 3`, `cwd`,
`timestamp`, optional `name`, `model`, `thinking`, `parent_session`) followed by entries:

| `type` | Fields |
|---|---|
| `message` | `message` |
| `model_change` | `model` |
| `thinking_change` | `thinking` |
| `session_name` | `name` |
| `compaction` | `summary`, `first_kept_entry_id`, `tokens_before` |
| `branch_summary` | `summary` |
| `custom` | `custom_type`, `data` (`snapshot`, `snapcompact`) |
| `label` | `target_id`, `label` |

Every entry has `id`, `parentId` and `timestamp`, forming a tree. The active branch is the chain
from the root to the current leaf; `messages_for(vision)` replays it, replacing everything before
a compaction entry with the summary (plus inline bitmap frames for vision models).

## Snapshots

`snapshots::Snapshots::open(cwd)` locates the Git worktree root and ensures
`~/.hosoharness/snapshots.git` exists (bare repo).

Capture:

1. `git -C <active> ls-files -co --exclude-standard -z` lists tracked and untracked non-ignored
   files relative to the active directory.
2. Files are filtered by size (untracked ≤ 2 MiB, tracked ≤ 16 MiB) and `.hoso/` is excluded.
3. `git --git-dir <private> hash-object -w --stdin-paths` stores blobs in the private object DB.
4. A temporary index (`GIT_INDEX_FILE`) is populated with `update-index --index-info` and
   `write-tree` produces a tree id.

Diff = tree-entry union where blob ids differ. Restore = for each attributed path write the blob
from the target tree (or delete the file when absent). The user's repository index, HEAD and
branches are never touched.

## Rendering

`tui.rs` draws five regions: header (brand gradient, model, thinking, session name, trust,
running indicator), transcript, status/rollback banner, bordered composer with cursor tracking
and a footer for completions/hints. Overlays (text panels, pickers, multi-pickers, settings) are
centered with `Clear`. Transcript items are structured (`User`, `Assistant`, `Tool`, `Notice`)
and rendered with a small markdown pass (headings, bullets, code fences).

## Testing

- `tests/core.rs` — commands/prefix, keymap, frontmatter, themes, attachments, sessions
  (tree/fork/clone/compaction/import/export), snapshots (real git repo), custom providers,
  snapcompact frames, hooks, settings/trust, context files, tools + glob matcher.
- `tests/app_flow.rs` — App-level flows: `/undo`+`/redo` staging with real snapshots, commit on
  submit, prefix switching, session commands, trust/settings, inline completion.
- `tests/mcp_smoke.rs` — stdio MCP server (Python) discovery, exposure modes, tool dispatch.
- `tests/mock_openai_server.py` — OpenAI + Anthropic SSE mock used by `scripts/smoke.sh`.

Tests run serially (`.cargo/config.toml` sets `RUST_TEST_THREADS=1`) because they isolate
`HOSO_HARNESS_HOME` per case.
