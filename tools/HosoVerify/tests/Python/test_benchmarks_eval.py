#!/usr/bin/env python3
"""Tests for tools/HosoBench/benchmarks/run_benchmarks.py and make_finetune_data.py."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
BENCH_DIR = ROOT / "tools" / "HosoBench" / "benchmarks"
sys.path.insert(0, str(ROOT / "tools" / "HosoBench" / "scripts"))
sys.path.insert(0, str(BENCH_DIR))

import make_finetune_data as mfd  # noqa: E402
import run_benchmarks as rb  # noqa: E402


class _FakeHandler(BaseHTTPRequestHandler):
    requests = []
    fail_on = "TRIGGER_ERROR"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": body,
            }
        )
        prompt = body["messages"][0]["content"]
        if self.fail_on and self.fail_on in prompt:
            payload = json.dumps({"error": "boom"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if "What is 1/2?" in prompt:
            content = r"\boxed{\frac{1}{2}}"
            reasoning = "half"
        elif "Capital of France?" in prompt:
            content = "Paris"
            reasoning = ""
        elif "TOOL_TRIGGER" in prompt:
            content = None
            reasoning = ""
            tool_calls = [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris", "days": 3}),
                    },
                }
            ]
            payload = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "reasoning_content": reasoning,
                                "tool_calls": tool_calls,
                            },
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        else:
            content = "Answer: B"
            reasoning = "B is right"
        payload = json.dumps(
            {
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning,
                        },
                    }
                ],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class Scoring(unittest.TestCase):
    def test_multiple_choice_letter_extraction(self):
        ex = {"task_type": "multiple_choice", "answer": "B", "answer_index": 1}
        for resp in (
            "Answer: B",
            "B",
            "(B)",
            "The answer is B.",
            r"\boxed{B}",
            "Option B is correct",
            "**B**",
            "**Answer:** B",
        ):
            score, detail = rb.score_example(ex, resp)
            self.assertEqual(score, 1, (resp, detail))
        score, detail = rb.score_example(ex, "Answer: C")
        self.assertEqual(score, 0)
        self.assertEqual(detail["predicted"], "C")
        # answer_index only
        ex2 = {"task_type": "multiple_choice", "answer": None, "answer_index": 0}
        self.assertEqual(rb.score_example(ex2, "A")[0], 1)
        self.assertIsNone(
            rb.score_example({"task_type": "multiple_choice", "answer": None}, "A")[0]
        )

    def test_short_answer_word_boundary(self):
        ex = {"task_type": "short_answer", "answer": "4"}
        self.assertEqual(rb.score_example(ex, "4")[0], 1)
        self.assertEqual(rb.score_example(ex, "The result is 4.")[0], 1)
        self.assertEqual(rb.score_example(ex, "42")[0], 0)
        ex_no = {"task_type": "short_answer", "answer": "no"}
        self.assertEqual(rb.score_example(ex_no, "nothing")[0], 0)
        self.assertEqual(rb.score_example(ex_no, "Answer: no")[0], 1)

    def test_math_normalization_and_boxed(self):
        self.assertTrue(rb.math_equal(r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"))
        self.assertTrue(rb.math_equal("0.5", r"\dfrac{1}{2}"))
        self.assertTrue(rb.math_equal("  x + 1 ", "x+1"))
        self.assertTrue(rb.math_equal("3", "3"))
        self.assertFalse(rb.math_equal("4", "3"))
        ex = {"task_type": "math", "answer": r"\frac{1}{2}"}
        score, detail = rb.score_example(ex, "Step 1...\nFinal answer: 0.5")
        self.assertEqual(score, 1)
        score, _ = rb.score_example(ex, r"So the answer is \boxed{\dfrac{1}{2}}")
        self.assertEqual(score, 1)
        score, _ = rb.score_example(ex, "2")
        self.assertEqual(score, 0)

    def test_short_answer(self):
        ex = {"task_type": "short_answer", "answer": "Paris"}
        self.assertEqual(rb.score_example(ex, "Paris.")[0], 1)
        self.assertEqual(rb.score_example(ex, "The capital is Paris")[0], 1)
        self.assertEqual(rb.score_example(ex, "London")[0], 0)
        self.assertIsNone(
            rb.score_example({"task_type": "short_answer", "answer": None}, "x")[0]
        )

    def test_unscored_task_types(self):
        for tt in ("long_context", "instruction_following", "code", "rubric"):
            score, _ = rb.score_example({"task_type": tt, "answer": "x"}, "x")
            self.assertIsNone(score, tt)

    def test_tool_call_scoring(self):
        ex = {
            "task_type": "tool_call",
            "answer": json.dumps(
                [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]
            ),
        }
        good = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": json.dumps({"city": "Paris", "days": 3}),
                },
            }
        ]
        score, detail = rb.score_example(ex, "", tool_calls=good)
        self.assertEqual(score, 1, detail)
        self.assertEqual(
            detail["predicted"][0]["arguments"], {"city": "Paris", "days": 3}
        )

        # wrong arguments
        wrong = [
            {
                "function": {
                    "name": "get_weather",
                    "arguments": json.dumps({"city": "Paris", "days": 4}),
                },
            }
        ]
        self.assertEqual(rb.score_example(ex, "", tool_calls=wrong)[0], 0)

        # wrong call name
        wrong_name = [
            {
                "function": {
                    "name": "get_time",
                    "arguments": json.dumps({"city": "Paris", "days": 3}),
                },
            }
        ]
        self.assertEqual(rb.score_example(ex, "", tool_calls=wrong_name)[0], 0)

        # missing call (no tool_calls in message)
        self.assertEqual(rb.score_example(ex, "", tool_calls=None)[0], 0)

        # unparseable arguments
        bad = [{"function": {"name": "get_weather", "arguments": "{not json"}}]
        score, detail = rb.score_example(ex, "", tool_calls=bad)
        self.assertEqual(score, 0)
        self.assertEqual(detail["reason"], "unparseable_tool_calls")

        # missing ground truth
        score, detail = rb.score_example(
            {"task_type": "tool_call", "answer": None}, "", tool_calls=good
        )
        self.assertIsNone(score)
        self.assertEqual(detail["reason"], "no_ground_truth")

        # empty ground truth matches a text-only response
        no_call = {"task_type": "tool_call", "answer": "[]"}
        self.assertEqual(
            rb.score_example(no_call, "I cannot help with that.", tool_calls=None)[0], 1
        )

        # BFCL-style ground truth {function: {args}}
        bfcl = {
            "task_type": "tool_call",
            "answer": json.dumps([{"get_user_info": {"user_id": [7890]}}]),
        }
        bfcl_calls = [
            {
                "function": {
                    "name": "get_user_info",
                    "arguments": json.dumps({"user_id": [7890]}),
                },
            }
        ]
        self.assertEqual(rb.score_example(bfcl, "", tool_calls=bfcl_calls)[0], 1)

        # empty arguments string normalizes to {}
        self.assertEqual(
            rb.normalize_tool_calls([{"function": {"name": "ping", "arguments": ""}}]),
            [{"name": "ping", "arguments": {}}],
        )

    def test_parse_tool_calls_from_response(self):
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_time",
                                    "arguments": '{"city": "Tokyo"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        raw = rb.parse_tool_calls_from_response(json.dumps(payload))
        self.assertEqual(len(raw), 1)
        self.assertEqual(
            rb.normalize_tool_calls(raw),
            [{"name": "get_time", "arguments": {"city": "Tokyo"}}],
        )
        self.assertEqual(rb.parse_tool_calls_from_response(payload), raw)
        self.assertIsNone(rb.parse_tool_calls_from_response("plain text"))

    def test_code_extraction(self):
        import eval_helpers as eh

        self.assertEqual(
            eh.extract_python_code(
                "Here is the code:\n```python\ndef f():\n    return 1\n```\nDone."
            ),
            "def f():\n    return 1",
        )
        self.assertEqual(eh.extract_python_code("```\nx = 1\n```"), "x = 1")
        self.assertEqual(
            eh.extract_python_code("def f():\n    return 2"), "def f():\n    return 2"
        )
        self.assertIsNone(eh.extract_python_code(""))
        self.assertIsNone(eh.extract_python_code("```\n\n```"))


class EvalAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _FakeHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _FakeHandler.requests = []
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.dataset = self.dir / "mixed.jsonl"
        records = [
            {
                "id": "mc:1",
                "benchmark": "mmlu_pro",
                "source": "kaggle",
                "task_type": "multiple_choice",
                "prompt": "Which is a fruit?",
                "choices": ["A. rock", "B. apple"],
                "answer": "B",
                "answer_index": 1,
            },
            {
                "id": "math:1",
                "benchmark": "math500",
                "source": "artificial_analysis",
                "task_type": "math",
                "prompt": "What is 1/2?",
                "answer": r"\frac{1}{2}",
            },
            {
                "id": "sa:1",
                "benchmark": "aa_omniscience",
                "source": "artificial_analysis",
                "task_type": "short_answer",
                "prompt": "Capital of France?",
                "answer": "Paris",
            },
            {
                "id": "err:1",
                "benchmark": "err",
                "source": "kaggle",
                "task_type": "short_answer",
                "prompt": "TRIGGER_ERROR please",
                "answer": "x",
            },
            {
                "id": "lc:1",
                "benchmark": "aa_lcr",
                "source": "artificial_analysis",
                "task_type": "long_context",
                "prompt": "Long text",
                "answer": None,
            },
        ]
        with open(self.dataset, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        self.out = self.dir / "out" / "eval.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_eval_end_to_end_and_error_handling(self):
        args = SimpleNamespace(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="test-model",
            api_key="secret",
            datasets=str(self.dataset),
            dataset_dir=str(self.dir),
            limit=0,
            max_tokens=64,
            temperature=0.0,
            timeout=10,
            out=str(self.out),
            dry_run=False,
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rb.main(
                [
                    "--base-url",
                    args.base_url,
                    "--model",
                    args.model,
                    "--api-key",
                    args.api_key,
                    "--datasets",
                    args.datasets,
                    "--dataset-dir",
                    args.dataset_dir,
                    "--max-tokens",
                    "64",
                    "--timeout",
                    "10",
                    "--out",
                    str(self.out),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue(self.out.is_file())
        report = json.loads(self.out.read_text(encoding="utf-8"))
        summary = report["summary"]
        self.assertEqual(summary["total"], 5)
        self.assertEqual(summary["correct"], 3)
        self.assertEqual(summary["scored"], 3)
        self.assertEqual(summary["unscored"], 2)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["accuracy"], 1.0)
        self.assertIn("EVAL_DONE ", buf.getvalue())

        by_id = {r["id"]: r for r in report["results"]}
        self.assertEqual(by_id["mc:1"]["score"], 1)
        self.assertEqual(by_id["mc:1"]["reasoning_content"], "B is right")
        self.assertEqual(by_id["math:1"]["score"], 1)
        self.assertEqual(by_id["sa:1"]["score"], 1)
        self.assertIsNone(by_id["err:1"]["score"])
        self.assertIn("HTTP 500", by_id["err:1"]["error"])
        self.assertIsNone(by_id["lc:1"]["score"])

        # request shape and auth
        self.assertEqual(len(_FakeHandler.requests), 5)
        first = _FakeHandler.requests[0]
        self.assertEqual(first["path"], "/v1/chat/completions")
        self.assertEqual(first["authorization"], "Bearer secret")
        self.assertEqual(first["body"]["model"], "test-model")
        self.assertEqual(first["body"]["stream"], False)
        self.assertEqual(first["body"]["max_tokens"], 64)
        self.assertEqual(first["body"]["temperature"], 0.0)
        self.assertEqual(
            first["body"]["messages"],
            [{"role": "user", "content": "Which is a fruit?"}],
        )

    def test_reasoning_default_cap_and_truncation_fields(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rb.main(
                [
                    "--base-url",
                    f"http://127.0.0.1:{self.port}/v1",
                    "--model",
                    "test-model",
                    "--datasets",
                    str(self.dataset),
                    "--out",
                    str(self.out),
                ]
            )
        self.assertEqual(rc, 0)
        report = json.loads(self.out.read_text(encoding="utf-8"))
        caps = {
            req["body"]["messages"][0]["content"]: req["body"]["max_tokens"]
            for req in _FakeHandler.requests
        }
        self.assertEqual(caps["Which is a fruit?"], rb.DEFAULT_MAX_TOKENS)
        self.assertEqual(caps["What is 1/2?"], rb.REASONING_MAX_TOKENS)
        self.assertIn("truncated", report["summary"])
        self.assertEqual(report["summary"]["truncated"], 0)
        self.assertFalse(report["results"][0]["truncated"])

    def test_limit_and_dry_run(self):
        args = SimpleNamespace(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="m",
            api_key=None,
            datasets=str(self.dataset),
            dataset_dir=str(self.dir),
            limit=2,
            max_tokens=16,
            temperature=0.0,
            timeout=10,
            out=str(self.out),
            dry_run=False,
        )
        report = rb.run_eval(args)
        self.assertEqual(report["summary"]["total"], 2)
        self.assertEqual(len(_FakeHandler.requests), 2)
        self.assertIsNone(_FakeHandler.requests[0]["authorization"])

        _FakeHandler.requests = []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rb.main(
                [
                    "--base-url",
                    args.base_url,
                    "--model",
                    "m",
                    "--datasets",
                    str(self.dataset),
                    "--limit",
                    "2",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(_FakeHandler.requests, [])
        output = buf.getvalue()
        self.assertIn("DRY_RUN ", output)
        self.assertIn('"requests": 2', output)
        self.assertIn("Which is a fruit?", output)
        self.assertFalse(self.out.exists())

    def test_tool_call_request_body_and_result(self):
        tools = [
            {
                "name": "get_weather",
                "description": "Weather lookup.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                    "required": ["city", "days"],
                },
            }
        ]
        dataset = self.dir / "tools.jsonl"
        record = {
            "id": "tool:1",
            "benchmark": "tool_calling",
            "source": "official",
            "task_type": "tool_call",
            "prompt": "TOOL_TRIGGER weather",
            "choices": None,
            "answer": json.dumps(
                [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]
            ),
            "answer_index": None,
            "solution": "",
            "metadata": {"tools": tools},
        }
        dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
        _FakeHandler.requests = []
        args = SimpleNamespace(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="test-model",
            api_key=None,
            datasets=str(dataset),
            dataset_dir=str(self.dir),
            limit=0,
            max_tokens=64,
            temperature=0.0,
            timeout=10,
            out=str(self.out),
            dry_run=False,
        )
        report = rb.run_eval(args)
        self.assertEqual(len(_FakeHandler.requests), 1)
        body = _FakeHandler.requests[0]["body"]
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(body["tools"], [{"type": "function", "function": tools[0]}])
        result = report["results"][0]
        self.assertEqual(result["score"], 1)
        self.assertEqual(len(result["tool_calls"]), 1)
        self.assertEqual(result["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(report["summary"]["tool_call_accuracy"], 1.0)
        self.assertEqual(
            report["summary"]["by_task_type"]["tool_call"]["accuracy"], 1.0
        )


class FinetuneData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.in_dir = Path(self.tmp.name) / "datasets"
        self.out_dir = Path(self.tmp.name) / "finetune"
        self.in_dir.mkdir()
        mc_records = [
            {
                "id": "mmlu_pro:1",
                "benchmark": "mmlu_pro",
                "source": "kaggle",
                "task_type": "multiple_choice",
                "prompt": "Q1 A. x B. y",
                "choices": ["x", "y"],
                "answer": "B",
                "answer_index": 1,
                "solution": "Because y.",
            },
            {
                "id": "mmlu_pro:2",
                "benchmark": "mmlu_pro",
                "source": "kaggle",
                "task_type": "multiple_choice",
                "prompt": "Q2 A. x B. y",
                "choices": ["x", "y"],
                "answer": "A",
                "answer_index": 0,
                "solution": "",
            },
            {
                "id": "mmlu_pro:dup",
                "benchmark": "mmlu_pro",
                "source": "kaggle",
                "task_type": "multiple_choice",
                "prompt": "Q2 A. x B. y",
                "choices": ["x", "y"],
                "answer": "A",
                "answer_index": 0,
                "solution": "",
            },
            {
                "id": "mmlu_pro:3",
                "benchmark": "mmlu_pro",
                "source": "kaggle",
                "task_type": "multiple_choice",
                "prompt": "Q3 A. x B. y",
                "choices": ["x", "y"],
                "answer": "B",
                "answer_index": 1,
                "solution": "",
            },
        ]
        math_records = [
            {
                "id": "math500:1",
                "benchmark": "math500",
                "source": "artificial_analysis",
                "task_type": "math",
                "prompt": "1+1",
                "answer": "2",
                "solution": "Add.",
            },
            {
                "id": "math500:2",
                "benchmark": "math500",
                "source": "artificial_analysis",
                "task_type": "math",
                "prompt": "2+2",
                "answer": "4",
                "solution": "",
            },
        ]
        other_records = [
            {
                "id": "aa:1",
                "benchmark": "aa_omniscience",
                "source": "artificial_analysis",
                "task_type": "short_answer",
                "prompt": "Capital?",
                "answer": "Paris",
                "solution": "",
            },
            {
                "id": "if:1",
                "benchmark": "ifbench",
                "source": "kaggle",
                "task_type": "instruction_following",
                "prompt": "Do X",
                "answer": None,
                "solution": "",
            },
            {
                "id": "lc:1",
                "benchmark": "aa_lcr",
                "source": "artificial_analysis",
                "task_type": "long_context",
                "prompt": "Long",
                "answer": "something",
                "solution": "",
            },
            {
                "id": "miss:1",
                "benchmark": "aa_omniscience",
                "source": "artificial_analysis",
                "task_type": "short_answer",
                "prompt": "No answer",
                "answer": None,
                "solution": "",
            },
        ]
        for name, recs in (
            ("mmlu_pro", mc_records),
            ("math500", math_records),
            ("misc", other_records),
        ):
            with open(self.in_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_generation_formats(self):
        mc = {
            "task_type": "multiple_choice",
            "prompt": "Q A. x B. y",
            "answer": "B",
            "solution": "Because y.",
        }
        self.assertEqual(
            mfd.render_text(mc, "plain"),
            "Q A. x B. y\n\nReasoning:\nBecause y.\n\nAnswer: B",
        )
        mc_nosol = {
            "task_type": "multiple_choice",
            "prompt": "Q A. x B. y",
            "answer": "A",
            "solution": "",
        }
        self.assertEqual(mfd.render_text(mc_nosol, "plain"), "Q A. x B. y\n\nAnswer: A")
        math = {"task_type": "math", "prompt": "1+1", "answer": "2", "solution": "Add."}
        self.assertEqual(
            mfd.render_text(math, "plain"),
            "Problem: 1+1\n\nSolution:\nAdd.\n\nFinal answer: 2",
        )
        sa = {
            "task_type": "short_answer",
            "prompt": "Capital?",
            "answer": "Paris",
            "solution": "",
        }
        self.assertEqual(
            mfd.render_text(sa, "plain"), "Question: Capital?\nAnswer: Paris"
        )
        code = {
            "task_type": "code",
            "prompt": "Write f",
            "answer": None,
            "solution": "def f(): pass",
        }
        self.assertEqual(
            mfd.render_text(code, "plain"), "Write f\n\nSolution:\ndef f(): pass"
        )
        chat = mfd.render_text(mc_nosol, "chatml")
        self.assertEqual(
            chat,
            "<|im_start|>user\nQ A. x B. y<|im_end|>\n<|im_start|>assistant\nAnswer: A<|im_end|>",
        )

    def test_build_dataset_skips_eval_only_and_dedupes(self):
        paths = mfd.discover_inputs(str(self.in_dir))
        records = mfd.load_records(paths)
        deduped, skipped = mfd.build_dataset(records, include_eval_only=False)
        texts = [t for _r, t in deduped]
        self.assertEqual(len(texts), len(set(texts)))
        # 4 mc - 1 duplicate = 3, 2 math, 1 short_answer; ifbench/lc/missing skipped
        self.assertEqual(len(deduped), 6)
        self.assertEqual(skipped["duplicate"], 1)
        self.assertEqual(skipped["eval_only_task_type"], 2)
        self.assertEqual(skipped["missing_answer"], 1)
        self.assertFalse(
            any("Do X" in t or "Long" in t or "No answer" in t for t in texts)
        )

        included, _ = mfd.build_dataset(records, include_eval_only=True)
        self.assertEqual(len(included), 9)

        capped, cap_skipped = mfd.build_dataset(
            records, include_eval_only=False, max_per_benchmark=1
        )
        self.assertEqual(len(capped), 3)
        self.assertEqual(cap_skipped["max_per_benchmark"], 4)

    def test_split_and_cli_outputs(self):
        paths = mfd.discover_inputs(str(self.in_dir), "mmlu_pro,math500")
        records = mfd.load_records(paths)
        deduped, _ = mfd.build_dataset(records)
        train, val = mfd.split_dataset(deduped, val_frac=0.5, seed=7)
        self.assertEqual(len(train) + len(val), len(deduped))
        self.assertGreater(len(val), 0)
        self.assertGreater(len(train), 0)
        train2, val2 = mfd.split_dataset(deduped, val_frac=0.5, seed=7)
        self.assertEqual([t for _, t in train], [t for _, t in train2])
        self.assertEqual([t for _, t in val], [t for _, t in val2])
        no_val_train, no_val = mfd.split_dataset(deduped, val_frac=0.0)
        self.assertEqual(no_val, [])
        self.assertEqual(len(no_val_train), len(deduped))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mfd.main(
                [
                    "--in-dir",
                    str(self.in_dir),
                    "--out-dir",
                    str(self.out_dir),
                    "--benchmarks",
                    "mmlu_pro,math500",
                    "--val-frac",
                    "0.25",
                    "--seed",
                    "0",
                ]
            )
        self.assertEqual(rc, 0)
        output = buf.getvalue()
        self.assertIn("FINETUNE_DATA_DONE ", output)
        train_lines = [
            json.loads(l)
            for l in (self.out_dir / "train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l
        ]
        val_lines = [
            json.loads(l)
            for l in (self.out_dir / "val.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l
        ]
        self.assertTrue(
            all(set(row.keys()) == {"text"} for row in train_lines + val_lines)
        )
        self.assertEqual(len(train_lines) + len(val_lines), 5)
        self.assertGreater(len(val_lines), 0)
        self.assertEqual(len(train_lines), 5 - len(val_lines))
        summary = json.loads(output.split("FINETUNE_DATA_DONE ", 1)[1].strip())
        self.assertEqual(summary["train"], len(train_lines))
        self.assertEqual(summary["val"], len(val_lines))
        self.assertEqual(summary["sources"], {"math500": 2, "mmlu_pro": 3})


class IsolatedPythonTests(unittest.TestCase):
    def test_prefers_posix_venv_python3_and_falls_back_to_sys_executable(self):
        import eval_helpers as eh

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / ".venv" / "bin"
            bin_dir.mkdir(parents=True)
            py3 = bin_dir / "python3"
            py3.write_text("stub", encoding="utf-8")
            old_root = eh.ROOT
            try:
                eh.ROOT = root
                self.assertEqual(eh.isolated_python(), py3)
                (root / ".venv" / "bin" / "python").write_text("stub", encoding="utf-8")
                self.assertEqual(eh.isolated_python(), bin_dir / "python")
            finally:
                eh.ROOT = old_root
        with tempfile.TemporaryDirectory() as td:
            old_root = eh.ROOT
            try:
                eh.ROOT = Path(td)
                self.assertEqual(eh.isolated_python(), Path(sys.executable))
            finally:
                eh.ROOT = old_root


if __name__ == "__main__":
    unittest.main()
