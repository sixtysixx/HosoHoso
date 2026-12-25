"""The NemoChonk (Mistral 5) dialect.

NemoChonk uses Mistral's Tekken tokenizer and the Mistral 5 / Ministral 3 chat protocol:

* ``[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`` for the system turn
* ``[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`` for the effort setting
* ``[AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]`` before the first user turn when tools are offered
* ``[INST]...[/INST]`` for user turns and ``[TOOL_RESULTS]...[/TOOL_RESULTS]`` for tool results
* ``[THINK]...[/THINK]`` for reasoning
* ``[TOOL_CALLS]NAME[ARGS]{...}`` for tool calls

The GGUF's embedded template is a minimal text-only template; this module supplies the complete protocol so tools,
reasoning and tool results work the same way the model was trained.
"""

from __future__ import annotations

import json

from server import frontend
from server.frontend import Event, ToolCall
from server.models import Dialect

BOS = "<s>"
EOS = "</s>"
SYSTEM_OPEN = "[SYSTEM_PROMPT]"
SYSTEM_CLOSE = "[/SYSTEM_PROMPT]"
SETTINGS_OPEN = "[MODEL_SETTINGS]"
SETTINGS_CLOSE = "[/MODEL_SETTINGS]"
INST_OPEN = "[INST]"
INST_CLOSE = "[/INST]"
AVAILABLE_TOOLS_OPEN = "[AVAILABLE_TOOLS]"
AVAILABLE_TOOLS_CLOSE = "[/AVAILABLE_TOOLS]"
TOOL_CALLS = "[TOOL_CALLS]"
TOOL_ARGS = "[ARGS]"
TOOL_RESULTS_OPEN = "[TOOL_RESULTS]"
TOOL_RESULTS_CLOSE = "[/TOOL_RESULTS]"
TOOL_CONTENT = "[TOOL_CONTENT]"
THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"
IMG = "[IMG]"

OWN_TOKENS = (
    BOS,
    EOS,
    SYSTEM_OPEN,
    SYSTEM_CLOSE,
    SETTINGS_OPEN,
    SETTINGS_CLOSE,
    INST_OPEN,
    INST_CLOSE,
    AVAILABLE_TOOLS_OPEN,
    AVAILABLE_TOOLS_CLOSE,
    TOOL_CALLS,
    TOOL_ARGS,
    TOOL_RESULTS_OPEN,
    TOOL_RESULTS_CLOSE,
    TOOL_CONTENT,
    THINK_OPEN,
    THINK_CLOSE,
    IMG,
    "[IMG_BREAK]",
    "[IMG_END]",
)
MARK0 = 0xF3000

DEFAULT_SYSTEM = (
    "# HOW YOU SHOULD THINK AND ANSWER\n\n"
    "First draft your thinking process (inner monologue) until you arrive at a response. Format your response "
    "using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and the response in "
    "the same language as the input.\n\n"
    "Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working through "
    "an exercise on scratch paper. Be as casual and as long as you want until you are confident to generate the "
    "response to the user.[/THINK]Here, provide a self-contained response."
)


def _block_text(content) -> str:
    """Plain text of a message content value (string or list of text/thinking blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind in ("text", "input_text", None):
            parts.append(str(block.get("text") or ""))
        elif kind == "thinking":
            thought = str(block.get("thinking") or "")
            parts.append(
                THINK_OPEN
                + thought
                + (THINK_CLOSE if block.get("closed", True) else "")
            )
        elif kind in ("image", "image_url", "input_image"):
            parts.append(IMG)
    return "".join(parts)


def _tool_list(tools) -> list[dict]:
    """Normalize the server's bare function tools to the OpenAI wrapper the Mistral protocol uses."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        out.append(
            {
                "type": t.get("type") or "function",
                "function": {
                    "name": fn.get("name") or "",
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters")
                    if isinstance(fn.get("parameters"), dict)
                    else {},
                },
            }
        )
    return out


class _NemoTemplate:
    """Renderer for the Mistral 5 / NemoChonk chat protocol."""

    def __init__(self, source: str = ""):
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out: list[str] = [BOS]
        messages = list(messages or [])
        start = 0
        if messages and messages[0].get("role") in ("system", "developer"):
            out.append(
                SYSTEM_OPEN + _block_text(messages[0].get("content")) + SYSTEM_CLOSE
            )
            start = 1
        elif DEFAULT_SYSTEM:
            out.append(SYSTEM_OPEN + DEFAULT_SYSTEM + SYSTEM_CLOSE)

        effort = kwargs.get("reasoning_effort")
        if not effort:
            effort = "low" if kwargs.get("enable_thinking") is False else "high"
        effort = str(effort).lower()
        if effort in ("medium", "high"):
            effort = "high"
        elif effort in ("max", "xhigh", "maximum"):
            effort = "max"
        elif effort in ("minimal", "low", "none"):
            effort = "low"
        out.append(
            SETTINGS_OPEN + json.dumps({"reasoning_effort": effort}) + SETTINGS_CLOSE
        )

        wrapped_tools = _tool_list(tools)
        tools_text = ""
        if wrapped_tools:
            tools_text = (
                AVAILABLE_TOOLS_OPEN
                + json.dumps(wrapped_tools, ensure_ascii=False)
                + AVAILABLE_TOOLS_CLOSE
            )
        tools_emitted = False

        preserve_thinking = kwargs.get("preserve_thinking", True)
        for m in messages[start:]:
            role = m.get("role")
            if role == "developer":
                role = "system"
            content = m.get("content")
            if role == "system":
                out.append(SYSTEM_OPEN + _block_text(content) + SYSTEM_CLOSE)
            elif role == "user":
                if tools_text and not tools_emitted:
                    out.append(tools_text)
                    tools_emitted = True
                out.append(INST_OPEN + _block_text(content) + INST_CLOSE)
            elif role == "assistant":
                if tools_text and not tools_emitted:
                    out.append(tools_text)
                    tools_emitted = True
                pieces: list[str] = []
                reasoning = m.get("reasoning_content") or m.get("reasoning")
                if reasoning and preserve_thinking:
                    pieces.append(THINK_OPEN + str(reasoning) + THINK_CLOSE)
                body = _block_text(content)
                if body:
                    pieces.append(body)
                for call in m.get("tool_calls") or []:
                    fn = (
                        call.get("function")
                        if isinstance(call.get("function"), dict)
                        else call
                    )
                    name = str(fn.get("name") or "")
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        args_text = args if args.strip() else "{}"
                    else:
                        args_text = json.dumps(
                            args if args is not None else {}, ensure_ascii=False
                        )
                    pieces.append(TOOL_CALLS + name + TOOL_ARGS + args_text)
                out.append("".join(pieces) + EOS)
            elif role == "tool":
                if tools_text and not tools_emitted:
                    out.append(tools_text)
                    tools_emitted = True
                out.append(
                    TOOL_RESULTS_OPEN + _block_text(content) + TOOL_RESULTS_CLOSE
                )
            else:
                raise frontend.TemplateRequestError(f"unsupported role {role!r}")

        if tools_text and not tools_emitted:
            out.append(tools_text)
        return "".join(out)


class NemoParser:
    """Incremental parser for Mistral 5 reasoning, content and ``[TOOL_CALLS]NAME[ARGS]{...}`` calls."""

    def __init__(
        self,
        thinking: bool = True,
        tools: list[dict] | None = None,
        stream_tools: bool = True,
    ):
        self.state = "content"
        self.buf = ""
        self.thinking = thinking
        self.tools = tools or []
        self.schemas = {}
        for t in self.tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if fn.get("name"):
                self.schemas[fn["name"]] = fn
        self.stream_tools = stream_tools
        self._seen_think = False
        self._lead = False

    def _emit_content(
        self, text: str, out: list[Event], *, before_call: bool = False
    ) -> None:
        if not text:
            return
        if before_call:
            text = text.rstrip("\r\n")
            if not text or not text.strip():
                return
        out.append(Event("content", text))

    def _emit_reasoning(self, text: str, out: list[Event]) -> None:
        if text:
            out.append(Event("reasoning", text))

    def _parse_call(self, final: bool, out: list[Event]) -> bool:
        """Parse a call from ``self.buf`` (already past ``[TOOL_CALLS]``). True when it consumed or can wait."""
        buf = self.buf
        idx = buf.find(TOOL_ARGS)
        if idx < 0:
            if final:
                # A call without [ARGS] is text the model wrote, not a call.
                self._emit_content(TOOL_CALLS + buf, out)
                self.buf = ""
                self.state = "content"
                return True
            return False
        name = buf[:idx].strip()
        if not name:
            if final:
                self._emit_content(TOOL_CALLS + buf, out)
                self.buf = ""
                self.state = "content"
                return True
            return False
        rest = buf[idx + len(TOOL_ARGS) :].lstrip()
        if not rest:
            if final:
                self.buf = ""
                self.state = "content"
                out.append(Event("tool_call", call=ToolCall(name=name, arguments={})))
                return True
            return False
        try:
            args, end = json.JSONDecoder().raw_decode(rest)
        except json.JSONDecodeError:
            if final:
                self._emit_content(TOOL_CALLS + buf, out)
                self.buf = ""
                self.state = "content"
                return True
            return False
        if not isinstance(args, dict):
            if final:
                self._emit_content(TOOL_CALLS + buf, out)
                self.buf = ""
                self.state = "content"
                return True
            return False
        self.buf = rest[end:]
        self.state = "content"
        self._lead = True
        out.append(Event("tool_call", call=ToolCall(name=name, arguments=args)))
        return True

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while self.buf:
            if self.state == "call":
                if not self._parse_call(final, out):
                    break
                continue

            if self._lead:
                stripped = self.buf.lstrip()
                if not stripped:
                    self.buf = ""
                    break
                self.buf = stripped
                self._lead = False

            if self.state == "reasoning":
                tags = (THINK_CLOSE, TOOL_CALLS)
                hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
                if hits:
                    i, tag = min(hits, key=lambda x: x[0])
                    self._emit_reasoning(self.buf[:i], out)
                    self.buf = self.buf[i + len(tag) :]
                    if tag == TOOL_CALLS:
                        self.state = "call"
                    else:
                        self.state = "content"
                    continue
                keep = frontend.hold_back(self.buf, tags)
                if len(self.buf) > keep:
                    self._emit_reasoning(self.buf[: len(self.buf) - keep], out)
                    self.buf = self.buf[len(self.buf) - keep :]
                if final and self.buf:
                    self._emit_reasoning(self.buf, out)
                    self.buf = ""
                break

            # content state
            tags = (THINK_OPEN, TOOL_CALLS)
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
            if hits:
                i, tag = min(hits, key=lambda x: x[0])
                self._emit_content(self.buf[:i], out, before_call=(tag == TOOL_CALLS))
                self.buf = self.buf[i + len(tag) :]
                if tag == THINK_OPEN:
                    self.state = "reasoning"
                    self._seen_think = True
                else:
                    self.state = "call"
                continue
            keep = frontend.hold_back(self.buf, tags)
            if len(self.buf) > keep:
                self._emit_content(self.buf[: len(self.buf) - keep], out)
                self.buf = self.buf[len(self.buf) - keep :]
            if final and self.buf:
                self._emit_content(self.buf, out)
                self.buf = ""
            break
        return out

    def finish(self) -> list[Event]:
        return self.feed("", final=True)


class NemoChonk(Dialect):
    name = "nemochonk"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = THINK_CLOSE
    reasoning_wrap_up = ""
    answer_lead = ""
    reasoning_ban = ""
    call_newlines = 0
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": True,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template(self, source):
        return _NemoTemplate(source)

    def effort_level(self, level):
        if isinstance(level, int):
            return "low" if level <= 2048 else "high" if level <= 8192 else "max"
        return {
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "max": "max",
            "xhigh": "max",
            "maximum": "max",
        }.get(level, level)

    def supported_efforts(self):
        return ["max", "high", "low", "none"]

    def parser(self, thinking, tools, stream_tools=True):
        return NemoParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS)}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def video_text(self, times, rows):
        return ""

    def forced_opening(self, name):
        return TOOL_CALLS + (f"{name}{TOOL_ARGS}" if name else "")
