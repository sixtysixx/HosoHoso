#!/usr/bin/env python3
"""Deterministic tool-calling smoke suite.

Writes ``data/benchmarks/datasets/tool_calling.jsonl`` in the unified benchmark
schema and can run the same cases against a live OpenAI-compatible server.

Usage:
    python tools/HosoBench/benchmarks/tool_calling.py
    python tools/HosoBench/benchmarks/tool_calling.py --base-url http://127.0.0.1:8099/v1 --model my-model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "data" / "benchmarks" / "datasets" / "tool_calling.jsonl"

try:
    from . import run_benchmarks as rb
except ImportError:  # executed as a script
    import run_benchmarks as rb


def _fn(name: str, description: str, parameters: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "parameters": parameters,
    }


GET_WEATHER = _fn(
    "get_weather",
    "Get the weather forecast for a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name."},
            "days": {
                "type": "integer",
                "description": "Number of forecast days, 1 to 7.",
            },
        },
        "required": ["city", "days"],
        "additionalProperties": False,
    },
)

GET_TIME = _fn(
    "get_time",
    "Get the current time in a city.",
    {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name."}},
        "required": ["city"],
        "additionalProperties": False,
    },
)

CREATE_EVENT = _fn(
    "create_event",
    "Create a calendar event.",
    {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "all_day": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "metadata": {
                "type": "object",
                "properties": {
                    "priority": {"type": "integer"},
                    "owner": {"type": "string"},
                },
                "required": ["priority", "owner"],
            },
        },
        "required": ["title", "all_day", "tags", "metadata"],
        "additionalProperties": False,
    },
)

SET_VOLUME = _fn(
    "set_volume",
    "Set the output volume to an integer percentage between 0 and 100.",
    {
        "type": "object",
        "properties": {
            "level": {
                "type": "integer",
                "minimum": 0,
                "maximum": 100,
                "description": "Volume percentage.",
            }
        },
        "required": ["level"],
        "additionalProperties": False,
    },
)

CASES = [
    {
        "name": "single_call",
        "prompt": (
            "What is the weather in Paris for the next 3 days? "
            "Call get_weather with city Paris and days 3."
        ),
        "tools": [GET_WEATHER],
        "expected": [
            {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}
        ],
    },
    {
        "name": "parallel_calls",
        "prompt": (
            "Get the weather in Paris for 1 day and the current time in Tokyo. "
            "Make both tool calls in one response, get_weather first and get_time second."
        ),
        "tools": [GET_WEATHER, GET_TIME],
        "expected": [
            {"name": "get_weather", "arguments": {"city": "Paris", "days": 1}},
            {"name": "get_time", "arguments": {"city": "Tokyo"}},
        ],
    },
    {
        "name": "no_call",
        "prompt": (
            "Explain what photosynthesis is in one sentence. Do not call any tool."
        ),
        "tools": [GET_WEATHER],
        "expected": [],
    },
    {
        "name": "complex_types",
        "prompt": (
            'Create a calendar event titled "Design review" that is all day, '
            'with tags ["work", "review"] and metadata {"priority": 1, "owner": "team"}.'
        ),
        "tools": [CREATE_EVENT],
        "expected": [
            {
                "name": "create_event",
                "arguments": {
                    "title": "Design review",
                    "all_day": True,
                    "tags": ["work", "review"],
                    "metadata": {"priority": 1, "owner": "team"},
                },
            }
        ],
    },
    {
        "name": "malformed_argument_rejection",
        "prompt": (
            "Set the volume to loud. The level parameter must be an integer from "
            "0 to 100; if the request cannot be expressed with valid arguments, "
            "do not call the tool."
        ),
        "tools": [SET_VOLUME],
        "expected": [],
    },
]


def build_records() -> list[dict]:
    records = []
    for case in CASES:
        records.append(
            {
                "id": f"tool_calling:{case['name']}",
                "benchmark": "tool_calling",
                "source": "official",
                "source_url": "https://github.com/sixtysixx/HosoHoso",
                "task_type": "tool_call",
                "prompt": case["prompt"],
                "choices": None,
                "answer": json.dumps(case["expected"], ensure_ascii=False),
                "answer_index": None,
                "solution": "",
                "metadata": {
                    "tools": case["tools"],
                    "expected_calls": case["expected"],
                },
            }
        )
    return records


def write_dataset(path: Path | str = DEFAULT_OUT) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="\n") as fh:
        for record in build_records():
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return dest


def run_live(
    base_url: str, model: str, max_tokens: int = 256, timeout: float = 120.0
) -> dict:
    items = []
    passed = 0
    for record in build_records():
        tools = record["metadata"]["tools"]
        call = rb.call_chat(
            base_url,
            model,
            record["prompt"],
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
            tools=tools,
        )
        if call["error"] is not None:
            score, detail = None, {"reason": "request_error", "error": call["error"]}
        else:
            score, detail = rb.score_example(
                record, call["content"], tool_calls=call.get("tool_calls")
            )
        ok = score == 1
        passed += ok
        items.append(
            {
                "id": record["id"],
                "case": record["id"].split(":", 1)[1],
                "passed": ok,
                "score": score,
                "detail": detail,
                "tool_calls": call.get("tool_calls"),
                "response": call.get("content"),
                "latency_s": round(call.get("latency_s", 0.0), 4),
                "error": call.get("error"),
            }
        )
    return {
        "model": model,
        "base_url": base_url,
        "passed": passed,
        "total": len(items),
        "items": items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate and optionally run the deterministic tool-calling suite."
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output JSONL path")
    parser.add_argument(
        "--base-url", default=None, help="OpenAI-compatible base URL to run live"
    )
    parser.add_argument("--model", default=None, help="model alias for a live run")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    dest = write_dataset(args.out)
    print(f"wrote {dest} ({len(CASES)} cases)")
    if args.base_url and args.model:
        result = run_live(
            args.base_url, args.model, max_tokens=args.max_tokens, timeout=args.timeout
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["passed"] == result["total"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
