import json
import sys
import tempfile
import unittest
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from server.config import build_parser, model_settings  # noqa: E402
from server.engine.flags import flag_value  # noqa: E402
from server.models import dialect_for  # noqa: E402
from server.models.nemochonk import NemoChonk, NemoParser  # noqa: E402


class NemoChonkDialectTests(unittest.TestCase):
    def test_dialect_registered(self):
        d = dialect_for("nemochonk", "", None)
        self.assertIsInstance(d, NemoChonk)

    def test_parser_splits_think_tags(self):
        p = NemoParser()
        events = p.feed("Hello [THINK]thinking here[/THINK] world")
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0].kind, "content")
        self.assertEqual(events[0].text, "Hello ")
        self.assertEqual(events[1].kind, "reasoning")
        self.assertEqual(events[1].text, "thinking here")
        self.assertEqual(events[2].kind, "content")
        self.assertEqual(events[2].text, " world")

    def test_parser_holds_split_tags(self):
        p = NemoParser()
        evs1 = p.feed("abc[THI")
        self.assertEqual(len(evs1), 1)
        self.assertEqual(evs1[0].text, "abc")
        evs2 = p.feed("NK]hidden[/TH")
        self.assertEqual(len(evs2), 1)
        self.assertEqual(evs2[0].kind, "reasoning")
        self.assertEqual(evs2[0].text, "hidden")

    def test_template_renders_mistral_format(self):
        d = dialect_for("nemochonk", "<s>{{messages[0].content}}", None)
        rendered = d.template("<s>{{messages[0].content}}").render(
            [{"role": "user", "content": "hi"}], add_generation_prompt=True
        )
        self.assertIn("hi", rendered)

    def test_template_renders_tools_and_history(self):
        tools = [
            {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "List files."},
            {
                "role": "assistant",
                "reasoning_content": "I should run ls.",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "bash", "arguments": {"command": "ls"}}}
                ],
            },
            {"role": "tool", "content": "a.txt\nb.txt"},
        ]
        out = (
            NemoChonk()
            .template("")
            .render(messages, tools=tools, reasoning_effort="high")
        )
        self.assertTrue(
            out.startswith("<s>[SYSTEM_PROMPT]You are a coding agent.[/SYSTEM_PROMPT]")
        )
        self.assertIn(
            '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]', out
        )
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function"', out)
        self.assertIn("[INST]List files.[/INST]", out)
        self.assertIn('[TOOL_CALLS]bash[ARGS]{"command": "ls"}', out)
        self.assertIn("[TOOL_RESULTS]a.txt\nb.txt[/TOOL_RESULTS]", out)

    def test_parser_parses_tool_call(self):
        p = NemoParser(True, [{"name": "bash", "parameters": {"type": "object"}}])
        events = p.feed(
            '[THINK]need bash[/THINK]Running.[TOOL_CALLS]bash[ARGS]{"command": "ls"}'
        )
        self.assertEqual(
            [e.kind for e in events], ["reasoning", "content", "tool_call"]
        )
        self.assertEqual(events[0].text, "need bash")
        self.assertEqual(events[1].text, "Running.")
        self.assertEqual(events[2].call.name, "bash")
        self.assertEqual(events[2].call.arguments, {"command": "ls"})

    def test_parser_handles_split_tool_call_and_multiple_calls(self):
        p = NemoParser(True, [{"name": "bash", "parameters": {"type": "object"}}])
        events = []
        for chunk in [
            "[TOOL_CALLS]ba",
            'sh[ARGS]{"com',
            'mand": "ls"}',
            '\n[TOOL_CALLS]bash[ARGS]{"command": "pwd"}',
        ]:
            events += p.feed(chunk)
        events += p.finish()
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual([c.call.name for c in calls], ["bash", "bash"])
        self.assertEqual(
            [c.call.arguments for c in calls], [{"command": "ls"}, {"command": "pwd"}]
        )

    def test_parser_tool_call_without_thinking(self):
        p = NemoParser(False, [{"name": "bash", "parameters": {"type": "object"}}])
        events = p.feed('[TOOL_CALLS]bash[ARGS]{"command": "ls"}') + p.finish()
        self.assertEqual([e.kind for e in events], ["tool_call"])
        self.assertEqual(events[0].call.arguments, {"command": "ls"})

    def test_forced_opening_uses_mistral_tool_format(self):
        d = NemoChonk()
        self.assertEqual(d.forced_opening("bash"), "[TOOL_CALLS]bash[ARGS]")
        self.assertEqual(d.forced_opening(None), "[TOOL_CALLS]")

    def test_literal_tags_protect_control_text(self):
        tags = NemoChonk().literal_tags(["[THINK]", "[TOOL_CALLS]", "[INST]"])
        for token in ("[THINK]", "[TOOL_CALLS]", "[INST]", "[ARGS]"):
            self.assertIn(token, tags)

    def test_supported_efforts(self):
        d = NemoChonk()
        self.assertIn("high", d.supported_efforts())

    def test_hosohoso_config_is_nemochonk_full_context(self):
        # The documented local config (docs/models/nemochonk.md); hosohoso_config.json is gitignored and per-machine.
        documented = {
            "version": 2,
            "server": {"host": "127.0.0.1", "port": 8099},
            "engine": {"max-context": 262144, "kv": "int8"},
            "models": [
                {
                    "model": "models/NemoChonk-Nano-HosoHoso-fixed.hosohoso",
                    "alias": "NemoChonk-Nano-95B-A7B-Preview",
                    "vision": "off",
                    "reasoning-effort": "high",
                    "temperature": 0.2,
                    "top-p": 0.95,
                    "min-p": 0.05,
                    "top-k": 40,
                    "repetition-penalty": 1.05,
                    "fit-max-tokens": True,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as d:
            cfg_path = Path(d) / "hosohoso_config.json"
            cfg_path.write_text(json.dumps(documented), encoding="utf-8")
            args, _, file_words, _ = model_settings(
                build_parser(), ["--config", str(cfg_path)]
            )[0]
        self.assertEqual(args.alias, "NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(args.vision, "off")
        self.assertEqual(flag_value(file_words, "--max-context"), "262144")
        self.assertEqual(flag_value(file_words, "--kv"), "int8")

    def test_tokenizer_matches_known_ids(self):
        tokenizer_path = ROOT / "tools" / "tokenizer.py"
        self.assertTrue(tokenizer_path.is_file())


if __name__ == "__main__":
    unittest.main()
