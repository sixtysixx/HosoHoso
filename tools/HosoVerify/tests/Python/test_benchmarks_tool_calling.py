#!/usr/bin/env python3
"""Deterministic tests for tools/HosoBench/benchmarks/tool_calling.py."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
BENCH_DIR = ROOT / "tools" / "HosoBench" / "benchmarks"
sys.path.insert(0, str(BENCH_DIR))

import run_benchmarks as rb  # noqa: E402
import tool_calling as tc  # noqa: E402


def _openai_tool_call(name: str, arguments: dict) -> dict:
    return {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class CaseDefinitionTests(unittest.TestCase):
    def test_cases_cover_required_behaviors(self):
        names = {case["name"] for case in tc.CASES}
        self.assertEqual(
            names,
            {
                "single_call",
                "parallel_calls",
                "no_call",
                "complex_types",
                "malformed_argument_rejection",
            },
        )
        single = next(c for c in tc.CASES if c["name"] == "single_call")
        props = single["tools"][0]["parameters"]["properties"]
        self.assertEqual(props["city"]["type"], "string")
        self.assertEqual(props["days"]["type"], "integer")
        parallel = next(c for c in tc.CASES if c["name"] == "parallel_calls")
        self.assertEqual(len(parallel["expected"]), 2)
        no_call = next(c for c in tc.CASES if c["name"] == "no_call")
        self.assertEqual(no_call["expected"], [])
        complex_case = next(c for c in tc.CASES if c["name"] == "complex_types")
        args = complex_case["expected"][0]["arguments"]
        self.assertIsInstance(args["all_day"], bool)
        self.assertIsInstance(args["tags"], list)
        self.assertIsInstance(args["metadata"], dict)

    def test_records_score_against_expected_calls(self):
        records = {r["id"]: r for r in tc.build_records()}
        for case in tc.CASES:
            record = records[f"tool_calling:{case['name']}"]
            tool_calls = [
                _openai_tool_call(c["name"], c["arguments"]) for c in case["expected"]
            ]
            score, detail = rb.score_example(
                record, "", tool_calls=tool_calls if tool_calls else None
            )
            self.assertEqual(score, 1, (case["name"], detail))

    def test_malformed_arguments_rejected(self):
        record = {
            "task_type": "tool_call",
            "answer": json.dumps(
                [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]
            ),
        }
        bad = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{not json"},
            }
        ]
        score, detail = rb.score_example(record, "", tool_calls=bad)
        self.assertEqual(score, 0)
        self.assertEqual(detail["reason"], "unparseable_tool_calls")

    def test_bfcl_list_of_accepted_values(self):
        record = {
            "task_type": "tool_call",
            "answer": json.dumps(
                [{"get_user_info": {"user_id": [7890], "unit": ["fahrenheit", ""]}}]
            ),
        }
        calls = [
            _openai_tool_call("get_user_info", {"user_id": 7890, "unit": "fahrenheit"})
        ]
        self.assertEqual(rb.score_example(record, "", tool_calls=calls)[0], 1)
        # Omitted optional arg when "" is accepted
        calls_omit = [_openai_tool_call("get_user_info", {"user_id": 7890})]
        self.assertEqual(rb.score_example(record, "", tool_calls=calls_omit)[0], 1)
        # Wrong value still rejected
        calls_bad = [
            _openai_tool_call("get_user_info", {"user_id": 9999, "unit": "fahrenheit"})
        ]
        self.assertEqual(rb.score_example(record, "", tool_calls=calls_bad)[0], 0)

    def test_write_dataset_schema(self):
        with tempfile.TemporaryDirectory() as td:
            dest = tc.write_dataset(Path(td) / "tool_calling.jsonl")
            lines = [
                json.loads(l)
                for l in dest.read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
        self.assertEqual(len(lines), len(tc.CASES))
        for record in lines:
            self.assertEqual(record["benchmark"], "tool_calling")
            self.assertTrue(record["id"].startswith("tool_calling:"))
            self.assertEqual(record["task_type"], "tool_call")
            self.assertIsInstance(record["metadata"]["tools"], list)
            self.assertTrue(record["metadata"]["tools"])
            self.assertIsInstance(json.loads(record["answer"]), list)


class _LiveHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append(body)
        prompt = body["messages"][0]["content"]
        tool_calls = None
        if "weather in Paris for the next 3 days" in prompt:
            tool_calls = [
                _openai_tool_call("get_weather", {"city": "Paris", "days": 3})
            ]
        elif "Make both tool calls" in prompt:
            tool_calls = [
                _openai_tool_call("get_weather", {"city": "Paris", "days": 1}),
                _openai_tool_call("get_time", {"city": "Tokyo"}),
            ]
        elif "Design review" in prompt:
            tool_calls = [
                _openai_tool_call(
                    "create_event",
                    {
                        "title": "Design review",
                        "all_day": True,
                        "tags": ["work", "review"],
                        "metadata": {"priority": 1, "owner": "team"},
                    },
                )
            ]
        message = {
            "role": "assistant",
            "content": None if tool_calls else "No tool needed.",
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        payload = json.dumps(
            {
                "id": "chatcmpl-tool-test",
                "choices": [{"index": 0, "message": message}],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class LiveToolCallingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _LiveHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_live_run_sends_tools_and_passes_all_cases(self):
        _LiveHandler.requests = []
        result = tc.run_live(
            f"http://127.0.0.1:{self.port}/v1", "test-model", timeout=10
        )
        self.assertEqual(result["total"], len(tc.CASES))
        self.assertEqual(result["passed"], len(tc.CASES))
        self.assertEqual(len(_LiveHandler.requests), len(tc.CASES))
        first = _LiveHandler.requests[0]
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual(first["tools"][0]["type"], "function")
        self.assertEqual(first["tools"][0]["function"]["name"], "get_weather")


if __name__ == "__main__":
    unittest.main()
