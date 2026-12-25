import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import re

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "HosoBench" / "benchmarks"))

import distillkit_sft as dk  # noqa: E402
import finetune_presets as fp  # noqa: E402
import make_finetune_data as mfd  # noqa: E402


class FinetunePresetTests(unittest.TestCase):
    def test_manifest_contains_work_field_presets(self):
        manifest = fp.load_manifest()
        for name in (
            "coding",
            "tool_usage",
            "legal",
            "financial",
            "reasoning",
            "problem_solving",
            "math",
            "science",
            "medical",
            "general",
        ):
            self.assertIn(name, manifest["presets"])
            self.assertTrue(manifest["presets"][name].get("sources"))

    def test_filter_matches_metadata_fields(self):
        rec = {"metadata": {"category": "law", "src": "professional_law"}}
        self.assertTrue(
            fp.record_matches(
                rec,
                [
                    {
                        "fields": ["metadata.category", "metadata.src"],
                        "contains_any": ["law"],
                    }
                ],
            )
        )
        self.assertFalse(
            fp.record_matches(
                rec, [{"fields": ["metadata.category"], "contains_any": ["business"]}]
            )
        )

    def test_weighted_interleave_respects_weights_and_limit(self):
        a = [("a", i) for i in range(10)]
        b = [("b", i) for i in range(10)]
        out = fp.weighted_interleave([a, b], [0.7, 0.3], seed=1, limit=10)
        self.assertEqual(len(out), 10)
        counts = {"a": 0, "b": 0}
        for key, _ in out:
            counts[key] += 1
        self.assertEqual(counts, {"a": 7, "b": 3})

    def test_qwen4_tool_call_rendering(self):
        rec = json.loads(
            (ROOT / "data" / "benchmarks" / "datasets" / "tool_calling.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[0]
        )
        text = mfd.render_text(rec, fmt="qwen4")
        self.assertIn("<tools>", text)
        self.assertIn("<tool_call>", text)
        self.assertIn("<function=get_weather>", text)
        self.assertIn("<parameter=city>", text)
        self.assertIn("Paris", text)

    def test_qwen4_direct_answer_uses_thinking_off(self):
        rec = {
            "task_type": "multiple_choice",
            "prompt": "Q?",
            "answer": "B",
            "solution": "",
        }
        text = mfd.render_text(rec, fmt="qwen4")
        self.assertNotIn("Reasoning effort is set to high.", text)
        self.assertIn("Answer: B", text)
        rec_r = {
            "task_type": "math",
            "prompt": "2+2?",
            "answer": "4",
            "solution": "2+2=4",
        }
        text_r = mfd.render_text(rec_r, fmt="qwen4")
        self.assertIn("Reasoning effort is set to high.", text_r)

    def test_code_with_solution_is_trainable(self):
        rec = {
            "task_type": "code",
            "prompt": "def f():",
            "answer": None,
            "solution": "return 1",
        }
        self.assertFalse(mfd.is_eval_only(rec))

    def test_build_coding_and_tool_usage_presets(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "coding"
            recipe = fp.build(
                type(
                    "Args",
                    (),
                    {
                        "manifest": str(fp.DEFAULT_MANIFEST),
                        "presets": "coding",
                        "weights": None,
                        "mix": None,
                        "in_dir": str(fp.DEFAULT_IN_DIR),
                        "out_dir": str(out),
                        "config_out": str(out / "distillkit.yaml"),
                        "config_only": False,
                        "model": None,
                        "output_dir": None,
                        "sequence_length": None,
                        "lora_r": None,
                        "lora_alpha": None,
                        "max_steps": None,
                        "learning_rate": None,
                        "max_records": 0,
                        "max_per_source": 0,
                        "val_frac": 0.1,
                        "seed": 0,
                        "format": None,
                        "include_eval_only": False,
                    },
                )()
            )
            self.assertGreater(recipe["total"], 0)
            self.assertTrue((out / "train.jsonl").is_file())
            self.assertTrue((out / "recipe.json").is_file())
            cfg = dk.load_config(out / "distillkit.yaml")
            self.assertEqual(cfg["model"], "Qwen/Qwen4-35B-A3B")
            self.assertEqual(cfg["lora"]["r"], 32)
            self.assertEqual(cfg["sequence_length"], 2048)
            first = json.loads(
                (out / "train.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertIn("<|im_start|>assistant", first["text"])

    def test_mixed_preset_build(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "mixed"
            rc = fp.main(
                [
                    "--mix",
                    "coding:0.5,tool_usage:0.5",
                    "--max-records",
                    "12",
                    "--out-dir",
                    str(out),
                    "--config-out",
                    str(out / "distillkit.yaml"),
                ]
            )
            self.assertEqual(rc, 0)
            recipe = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
            self.assertEqual(recipe["total"], 12)
            self.assertIn("coding", recipe["by_preset"])
            self.assertIn("tool_usage", recipe["by_preset"])
            self.assertEqual(len(recipe["presets"]), 2)

    def test_exclude_ids_and_balance_answers_are_enforced(self):
        rec = {
            "id": "sample:1",
            "prompt": "Question?\n\nA. wrong\nB. right\nC. other\n\nAnswer with the letter of the correct choice.",
            "choices": ["wrong", "right", "other"],
            "answer": "B",
            "answer_index": 1,
        }
        moved = fp.balance_mc_record(rec, 2, "sample")
        self.assertEqual(moved["answer"], "C")
        self.assertEqual(moved["answer_index"], 2)
        self.assertEqual(moved["choices"][2], "right")
        self.assertIn("C. right", moved["prompt"])

        manifest = fp.load_manifest()
        preset = manifest["presets"]["general"]
        items, _stats = fp.select_preset_items(
            "general", preset, fp.DEFAULT_IN_DIR, seed=0
        )
        self.assertEqual(len(items), 230)
        excluded = {
            str(x)
            for spec in preset["sources"]
            for x in (spec.get("exclude_ids") or [])
        }
        self.assertFalse(any(str(rec.get("id") or "") in excluded for rec, _ in items))
        by_source = Counter(rec.get("_source") for rec, _ in items)
        self.assertEqual(
            dict(by_source),
            {
                "mmlu_pro": 48,
                "global_mmlu_lite": 46,
                "aa_omniscience": 50,
                "truthfulqa": 36,
                "gsm8k": 50,
            },
        )
        letters = []
        for rec, text in items:
            if rec.get("_source") != "truthfulqa":
                continue
            match = re.search(
                r"Answer: ([A-Z])", text.split("<|im_start|>assistant", 1)[1]
            )
            self.assertIsNotNone(match)
            letters.append(match.group(1))
            letter = match.group(1)
            idx = fp.LETTERS.index(letter)
            self.assertEqual(rec["choices"][idx], rec["choices"][rec["answer_index"]])
        self.assertEqual(len(letters), 36)
        self.assertGreater(len(set(letters)), 1)

    def test_config_only_legal(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "legal"
            cfg_path = out / "qwen4_legal.yaml"
            rc = fp.main(
                [
                    "--presets",
                    "legal",
                    "--config-only",
                    "--out-dir",
                    str(out),
                    "--config-out",
                    str(cfg_path),
                ]
            )
            self.assertEqual(rc, 0)
            cfg = dk.load_config(cfg_path)
            plan = dk.build_plan(cfg, cfg_path)
            self.assertEqual(cfg["lora"]["r"], 16)
            self.assertEqual(cfg["sequence_length"], 2048)
            self.assertEqual(cfg["training_args"]["max_steps"], 250)
            self.assertAlmostEqual(cfg["training_args"]["learning_rate"], 1.0e-4)
            self.assertIn("legal", plan["train_file"])


if __name__ == "__main__":
    unittest.main()
