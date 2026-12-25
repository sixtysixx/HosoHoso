"""Unit tests for tools/HosoBench/benchmarks/render_qwen4_messages.py (stdlib-only env)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
)
_BENCH = os.path.join(_ROOT, "tools", "HosoBench", "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

import make_finetune_data as mfd  # noqa: E402
import render_qwen4_messages as rtm  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stocks",
            "description": "Get stock prices.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {"type": "array", "items": {"type": "string"}}
                },
            },
        },
    },
]

# A Qwen-protocol assistant turn with one parallel pair of calls, as corpora ship it.
_QWEN_CALLS = (
    "Let me check both.\n"
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter" + ">\n"
    "</function>\n</tool_call>\n"
    '<tool_call>\n<function=get_stocks>\n<parameter=symbols>\n["AAPL", "MSFT"]\n</parameter'
    + ">\n"
    "</function>\n</tool_call>"
)


def convert(records, out_path, **kw):
    """Run the converter over in-memory records; returns the summary dict plus rows."""
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.jsonl")
        with open(in_path, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(
                    rec if isinstance(rec, str) else json.dumps(rec, ensure_ascii=False)
                )
                fh.write("\n")
        args = argparse.Namespace(
            in_files=[in_path],
            out=str(out_path),
            source=None,
            max_records=0,
            reasoning_effort="high",
            strict=False,
        )
        for key, value in kw.items():
            setattr(args, key, value)
        summary = rtm.run(args)
        rows = []
        if os.path.isfile(str(out_path)):
            with open(out_path, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        summary["rows"] = rows
        return summary


class TestRenderQwen4Messages(unittest.TestCase):
    def test_openai_structured_tool_calls(self):
        rec = {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                },
            ],
            "tools": TOOLS,
        }
        with tempfile.TemporaryDirectory() as tmp:
            summary = convert([rec], os.path.join(tmp, "out.jsonl"))
        self.assertEqual(summary["written"], 1)
        text = summary["rows"][0]["text"]
        self.assertIn("Reasoning effort is set to high.", text)
        self.assertIn("# Tools", text)
        self.assertIn("<tool_call>", text)
        self.assertIn("<function=get_weather>", text)
        self.assertIn("<parameter=city>\nParis\n</parameter", text)
        self.assertIn("</tool_call>", text)
        self.assertIn("<|im_start|>assistant", text)

    def test_dict_and_json_string_arguments_render_identically(self):
        encoder = rtm.Qwen4ChatEncoder()
        base = {"role": "user", "content": "q"}
        str_rec = {
            "messages": [
                base,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            }
                        }
                    ],
                },
            ],
            "tools": TOOLS,
        }
        dict_rec = {
            "messages": [
                base,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris"},
                            }
                        }
                    ],
                },
            ],
            "tools": TOOLS,
        }
        text_a, _ = rtm.record_to_text(encoder, str_rec, "high")
        text_b, _ = rtm.record_to_text(encoder, dict_rec, "high")
        self.assertEqual(text_a, text_b)

    def test_qwen_style_embedded_parallel_calls(self):
        rec = {
            "messages": [
                {"role": "user", "content": "compare"},
                {"role": "assistant", "content": _QWEN_CALLS},
            ],
            "tools": TOOLS,
        }
        encoder = rtm.Qwen4ChatEncoder()
        text, reason = rtm.record_to_text(encoder, rec, "high")
        self.assertIsNone(reason)
        self.assertIn("Let me check both.", text)
        self.assertIn("<function=get_weather>", text)
        self.assertIn("<function=get_stocks>", text)
        # raw parameter values stay byte-faithful to the corpus
        self.assertIn('<parameter=symbols>\n["AAPL", "MSFT"]\n</parameter', text)
        # the tools block contributes one format-example <tool_call>; the turn has two calls
        self.assertEqual(text.count("<tool_call>"), 3)
        self.assertEqual(text.count("<function=get_weather>"), 1)
        self.assertEqual(text.count("<function=get_stocks>"), 1)

    def test_sharegpt_conversations_with_system(self):
        rec = {
            "system": "You are a tool assistant.",
            "conversations": [
                {"from": "human", "value": "What's the weather in Paris?"},
                {"from": "gpt", "value": _QWEN_CALLS},
                {"from": "observation", "value": '{"temp": 18, "unit": "C"}'},
            ],
            "tools": TOOLS,
        }
        with tempfile.TemporaryDirectory() as tmp:
            summary = convert([rec], os.path.join(tmp, "out.jsonl"))
        self.assertEqual(summary["written"], 1)
        text = summary["rows"][0]["text"]
        self.assertIn("<|im_start|>system\nYou are a tool assistant.", text)
        self.assertIn("<|im_start|>tool", text)
        self.assertIn("<function=get_weather>", text)

    def test_pseudo_call_dialect_skipped(self):
        rec = {
            "conversations": [
                {"from": "user", "value": "Get trends"},
                {
                    "from": "assistant",
                    "value": '[Market Trends API(trend_type="MARKET_INDEXES", country="us")]',
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            summary = convert([rec], os.path.join(tmp, "out.jsonl"))
        self.assertEqual(summary["written"], 0)
        self.assertEqual(summary["skipped"].get("pseudo_call_dialect"), 1)

    def test_dedup_and_max_records(self):
        rec = {
            "messages": [
                {"role": "user", "content": "hi there friend"},
                {"role": "assistant", "content": "hello"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            summary = convert([rec, dict(rec)], os.path.join(tmp, "out.jsonl"))
            self.assertEqual(summary["written"], 1)
            self.assertEqual(summary["skipped"].get("duplicate"), 1)
            other = {
                "messages": [
                    {"role": "user", "content": "another question"},
                    {"role": "assistant", "content": "ans"},
                ]
            }
            summary = convert(
                [rec, other], os.path.join(tmp, "out2.jsonl"), max_records=1
            )
            self.assertEqual(summary["written"], 1)
            self.assertEqual(summary["skipped"].get("max_records"), 1)

    def test_malformed_records_counted_and_strict_raises(self):
        bad_role = {"conversations": [{"from": "manager", "value": "hi"}]}
        no_shape = {"prompt": "x", "answer": "y"}
        with tempfile.TemporaryDirectory() as tmp:
            summary = convert(
                [bad_role, "{not json", no_shape], os.path.join(tmp, "out.jsonl")
            )
            self.assertEqual(summary["written"], 0)
            # bad_role (unknown role) and no_shape (neither messages nor conversations)
            self.assertEqual(summary["skipped"].get("malformed"), 2)
            self.assertEqual(summary["skipped"].get("bad_json"), 1)
            with self.assertRaises(ValueError):
                convert(["{not json"], os.path.join(tmp, "out2.jsonl"), strict=True)
            with self.assertRaises(ValueError):
                convert([bad_role], os.path.join(tmp, "out3.jsonl"), strict=True)

    def test_rows_pass_preset_prerendered_branch(self):
        # finetune_presets.py takes {"text": ...} rows verbatim when the loader
        # defaults leave prompt falsy and answer None.
        rec = {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "a"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "dropin.jsonl")
            convert([rec], out)
            loaded = mfd.load_records([out])
        self.assertEqual(len(loaded), 1)
        row = loaded[0]
        self.assertIsInstance(row.get("text"), str)
        self.assertTrue(row["text"].strip())
        self.assertFalse(row.get("prompt"))
        self.assertIsNone(row.get("answer"))


if __name__ == "__main__":
    unittest.main()
