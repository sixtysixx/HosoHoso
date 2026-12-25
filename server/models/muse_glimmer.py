"""The Muse-Glimmer 1.5 dialect.

The release ships a block-structured Jinja template: ``<|start|>role<|message|>...<|eot|>`` for turns,
``<|start|>assistant to=self<|message|>...<|eom|>`` for private reasoning, and ``to=user`` / ``to=commentary``
for visible text. Tool calls use the ATEM XML form inside a ``to=tool`` block.
"""

from __future__ import annotations

import json
import re

from server import frontend
from server.frontend import Event, ToolCall
from server.models import Dialect

START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END = "<|end_of_text|>"
PATCH = "<|patch|>"
VIDEO = "<|video|>"
ATEM_CALLS = "<atem:function_calls>"
ATEM_CALLS_END = "</atem:function_calls>"
_HEADER = re.compile(r"assistant(?:\s+to=([^\s<]+))?$")
_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.S)


def _tool_calls(body: str, schemas: dict[str, dict]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for m in _INVOKE.finditer(body):
        name = m.group(1)
        args: dict = {}
        schema = schemas.get(name) or {}
        props = (
            schema.get("properties")
            if isinstance(schema.get("properties"), dict)
            else {}
        )
        for p in _PARAM.finditer(m.group(2)):
            key, raw = p.group(1), p.group(2)
            typ = (
                (props.get(key) or {}).get("type")
                if isinstance(props.get(key), dict)
                else None
            )
            if typ in ("number", "integer", "boolean", "object", "array"):
                try:
                    args[key] = json.loads(raw)
                except ValueError:
                    args[key] = raw
            else:
                args[key] = raw
        calls.append(ToolCall(name=name, arguments=args))
    return calls


class MuseParser:
    """Incremental parser for Muse-Glimmer's recipient-tagged reply blocks."""

    def __init__(
        self,
        thinking: bool = True,
        tools: list[dict] | None = None,
        stream_tools: bool = True,
    ):
        self.thinking = thinking
        self.tools = tools or []
        self.stream_tools = stream_tools
        self.schemas = {
            t.get("name"): t
            for t in self.tools
            if isinstance(t, dict) and t.get("name")
        }
        self.buf = ""
        self.state = "reasoning" if thinking else "content"
        self._started = False

    def _emit(self, out: list[Event], recipient: str, body: str) -> None:
        if recipient == "self":
            if body:
                out.append(Event("reasoning", body))
        elif recipient in ("user", "commentary"):
            if body:
                out.append(Event("content", body))
        elif recipient == "tool" or ATEM_CALLS in body:
            for call in _tool_calls(body, self.schemas):
                out.append(Event("tool_call", call=call))
        elif body:
            out.append(Event("content", body))

    def _drain(self, out: list[Event]) -> None:
        while True:
            msg = self.buf.find(MESSAGE)
            if msg < 0:
                # the model may have started a recipient header before <|message|>; wait for it
                return
            head = self.buf[:msg]
            end_eom = self.buf.find(EOM, msg + len(MESSAGE))
            end_eot = self.buf.find(EOT, msg + len(MESSAGE))
            ends = [x for x in (end_eom, end_eot) if x >= 0]
            if not ends:
                return
            end = min(ends)
            marker = EOM if end == end_eom else EOT
            m = _HEADER.search(head)
            recipient = (m.group(1) if m and m.group(1) else "user") if m else "user"
            body = self.buf[msg + len(MESSAGE) : end]
            self._emit(out, recipient, body)
            self.buf = self.buf[end + len(marker) :]
            if marker == EOT:
                self.state = "content"

    def feed(self, text: str) -> list[Event]:
        self.buf += text
        out: list[Event] = []
        self._drain(out)
        return out

    def finish(self) -> list[Event]:
        out: list[Event] = []
        self._drain(out)
        if self.buf.strip():
            # an incomplete final block: expose its visible text rather than dropping it
            tail = self.buf
            msg = tail.find(MESSAGE)
            if msg >= 0:
                tail = tail[msg + len(MESSAGE) :]
            if tail:
                out.append(
                    Event("reasoning" if self.state == "reasoning" else "content", tail)
                )
        self.buf = ""
        return out


class MuseGlimmer(Dialect):
    name = "muse-glimmer"
    stop_texts = (EOT, END)
    reasoning_close = EOM
    video_pad = VIDEO
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": False,
        "supports_reasoning_effort": True,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }
    image_pad = PATCH  # the chat template writes <|patch|> for each image row
    image_start = ""  # Muse has no vision_start token; every pad is an image row

    def template(self, source: str):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def video_text(self, times, rows):
        return VIDEO * max(1, len(times))

    def forced_opening(self, name):
        return START + "assistant to=" + (name or "tool") + MESSAGE

    def effort_level(self, level):
        if level in ("high", "max"):
            return "xhigh"
        return level
