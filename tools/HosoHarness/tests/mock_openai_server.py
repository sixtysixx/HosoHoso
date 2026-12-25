#!/usr/bin/env python3
"""Minimal mock provider server used by the smoke test.

Serves:
  GET  /v1/models                    OpenAI-style model list
  POST /v1/chat/completions          OpenAI-compatible SSE stream
  POST /v1/messages                  Anthropic-compatible SSE stream

Both completion endpoints emit a `write_file` tool call on the first request
and a short final answer once a tool result is present.
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = [
    {"id": "mock-model", "display_name": "Mock Model"},
    {"id": "mock-vision", "display_name": "Mock Vision", "vision": True},
]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, events, done_marker=True):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for name, payload in events:
            if name:
                self.wfile.write(f"event: {name}\n".encode())
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()
        if done_marker:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._json({"data": MODELS})
        else:
            self._json({"error": "not found"}, 404)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_POST(self):
        payload = self._read_json()
        if self.path.endswith("/chat/completions"):
            self.openai(payload)
        elif self.path.endswith("/messages"):
            self.anthropic(payload)
        else:
            self._json({"error": "not found"}, 404)

    # ── OpenAI-compatible ───────────────────────────────────────────
    def openai(self, payload):
        messages = payload.get("messages", [])
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        usage = {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54}
        chunks = []
        wants_summary = any(
            isinstance(m.get("content"), str)
            and "Summarize the conversation below" in m["content"]
            for m in messages
        )
        if wants_summary:
            for word in "Summary: the user asked to create files and the assistant did. Files: hello.txt.".split(
                " "
            ):
                chunks.append(
                    {"choices": [{"index": 0, "delta": {"content": word + " "}}]}
                )
            chunks.append(
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            )
            chunks.append({"choices": [], "usage": usage})
            self._sse([(None, c) for c in chunks])
            return
        if not has_tool_result:
            args = json.dumps({"path": "hello.txt", "content": "hi from hoso\n"})
            chunks.append(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": "",
                                        },
                                    }
                                ]
                            },
                        }
                    ]
                }
            )
            for i in range(0, len(args), 12):
                chunks.append(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": args[i : i + 12]},
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                )
            chunks.append(
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
            )
            chunks.append({"choices": [], "usage": usage})
        else:
            for word in "Done. I created hello.txt.".split(" "):
                chunks.append(
                    {"choices": [{"index": 0, "delta": {"content": word + " "}}]}
                )
            chunks.append(
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            )
            chunks.append({"choices": [], "usage": usage})
        self._sse([(None, c) for c in chunks])

    # ── Anthropic-compatible ────────────────────────────────────────
    def anthropic(self, payload):
        messages = payload.get("messages", [])
        has_tool_result = any(
            isinstance(b, dict) and b.get("type") == "tool_result"
            for m in messages
            if isinstance(m.get("content"), list)
            for b in m["content"]
        )
        events = []
        events.append(
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "role": "assistant",
                        "usage": {"input_tokens": 42, "output_tokens": 0},
                    },
                },
            )
        )
        if not has_tool_result:
            args = json.dumps(
                {"path": "anthropic.txt", "content": "hi from anthropic mock\n"}
            )
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Writing the file."},
                    },
                )
            )
            events.append(
                ("content_block_stop", {"type": "content_block_stop", "index": 0})
            )
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "write_file",
                            "input": {},
                        },
                    },
                )
            )
            for i in range(0, len(args), 14):
                events.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 1,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args[i : i + 14],
                            },
                        },
                    )
                )
            events.append(
                ("content_block_stop", {"type": "content_block_stop", "index": 1})
            )
            events.append(
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use"},
                        "usage": {"output_tokens": 12},
                    },
                )
            )
        else:
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            for word in "Done. I created anthropic.txt.".split(" "):
                events.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "text_delta", "text": word + " "},
                        },
                    )
                )
            events.append(
                ("content_block_stop", {"type": "content_block_stop", "index": 0})
            )
            events.append(
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 12},
                    },
                )
            )
        events.append(("message_stop", {"type": "message_stop"}))
        self._sse(events, done_marker=False)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18765
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
