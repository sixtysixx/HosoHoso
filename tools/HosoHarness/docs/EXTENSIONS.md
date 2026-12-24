# Extensions, hooks, skills and templates

## Skills

Skills follow the [Agent Skills specification](https://agentskills.io/specification): a directory
containing `SKILL.md` with YAML frontmatter.

```
~/.hosoharness/skills/pdf-tools/
├── SKILL.md
├── scripts/extract.sh
└── references/formats.md
```

```markdown
---
name: pdf-tools
description: Extract text and tables from PDF files. Use when reading, converting, or inspecting PDFs.
version: 0.1.0
disable-model-invocation: false
allowed-tools:
  - bash
  - read_file
---

# PDF tools
Instructions loaded only when the skill is used.
```

Discovery locations:

- `~/.hosoharness/skills/` (recursive; `SKILL.md` directories and standalone `.md` files)
- `~/.agents/skills/`
- `<project>/.hoso/skills/` (trusted projects)
- `.agents/skills/` from the working directory up to the repository root

Only `name` and `description` are advertised in the system prompt. The model loads the body with
`load_skill` or `read_file`; users can force it with `/skill:<name> [arguments]`.

## Extensions

An extension is a directory under `~/.hosoharness/extensions/` or
`<project>/.hoso/extensions/` with an `extension.toml`:

```toml
name = "guardrail"
description = "Blocks destructive commands"
version = "0.1.0"

[hooks]
on_session_start = "hooks/start.sh"
on_user_prompt   = "hooks/prompt.sh"
on_tool_call     = "hooks/guard.sh"
on_tool_result   = "hooks/audit.sh"
on_agent_end     = "hooks/notify.sh"
on_reload        = "hooks/reload.sh"
on_session_end   = "hooks/end.sh"

[[commands]]
name = "audit"
description = "Audit the working diff"
prompt = "Review `git diff` and list risks. $ARGUMENTS"
```

Enable/disable with `settings.extensions_enabled`:

```json
{ "extensions_enabled": { "guardrail": false } }
```

### Hooks

A hook is a shell command (or a path relative to the extension directory). It receives a JSON
payload on stdin and these environment variables:

| Variable | Value |
|---|---|
| `HOSO_HOOK` | event name, e.g. `on_tool_call` |
| `HOSO_CWD` | working directory |
| `HOSO_EXT_DIR` | extension directory |
| `HOSO_SESSION_ID` | current session id (when known) |

| Event | When | Payload fields |
|---|---|---|
| `on_session_start` | reserved | — |
| `on_session_end` | reserved | — |
| `on_user_prompt` | before a prompt is sent | `prompt`, `session_id`, `cwd` |
| `on_tool_call` | before a tool runs | `tool`, `arguments` |
| `on_tool_result` | after a tool runs | `tool`, `arguments`, `result`, `is_error` |
| `on_agent_end` | when a turn ends | `messages`, `error` |
| `on_reload` | after `/reload` | `cwd` |

Semantics:

- `on_tool_call` exiting non-zero **vetoes** the tool call. Its stdout/stderr become the error
  returned to the model (`denied by extension <name>: <message>`).
- Other hooks' output is shown as a transcript notice when non-zero, and `on_agent_end` output is
  always shown.
- Hooks time out after `HOSO_HOOK_TIMEOUT_MS` (default 15 s); a timeout counts as failure.

On Windows hooks run through `cmd /C`; elsewhere through `/bin/sh -c`. Relative hook paths are
resolved against the extension directory and executed through the same shell.

A complete example lives in [examples/extensions/guardrail](../examples/extensions/guardrail).

## Templates

Markdown prompt templates in `~/.hosoharness/templates/<name>.md` (or
`<project>/.hoso/templates/`) become slash commands:

```markdown
---
name: review
description: Review the working diff
---
Review the current `git diff`. Extra instructions: $ARGUMENTS
```

Placeholders: `$ARGUMENTS` (and `{{args}}`), plus `$1` … `$9` for whitespace-separated words.
Template and extension commands appear in completion after the slash prefix.

## Compaction hooks

`/compact [instructions]` appends a `compaction` entry; with `snapcompact` enabled and a
vision-capable model, discarded history is rendered into PNG frames by
`oxi-snapcompact` and stored under `cache/snapcompact/<session>/`. Frame metadata is recorded on
the compaction entry (`custom_type: "snapcompact"`).
