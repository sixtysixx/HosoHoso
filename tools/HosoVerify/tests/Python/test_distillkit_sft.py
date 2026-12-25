import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools" / "HosoBench" / "benchmarks"))

import distillkit_sft as dk  # noqa: E402


class DistillKitSftTests(unittest.TestCase):
    def test_load_json_config_merges_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(
                json.dumps({"model": "m", "training_args": {"max_steps": 7}}),
                encoding="utf-8",
            )
            cfg = dk.load_config(p)
            self.assertEqual(cfg["model"], "m")
            self.assertEqual(cfg["training_args"]["max_steps"], 7)
            self.assertEqual(cfg["training_args"]["per_device_train_batch_size"], 1)
            self.assertTrue(cfg["load_in_4bit"])

    def test_build_plan_paths_and_loss(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(
                json.dumps(
                    {
                        "model": "Qwen/Qwen4-35B-A3B",
                        "output_dir": "out",
                        "train_file": "train.jsonl",
                        "val_file": "val.jsonl",
                        "merge_dir": "merged",
                    }
                ),
                encoding="utf-8",
            )
            cfg = dk.load_config(p)
            plan = dk.build_plan(cfg, p)
            self.assertEqual(Path(plan["output_dir"]), (Path.cwd() / "out").resolve())
            self.assertEqual(
                Path(plan["train_file"]), (Path.cwd() / "train.jsonl").resolve()
            )
            self.assertEqual(Path(plan["merge_dir"]), (Path.cwd() / "merged").resolve())
            self.assertEqual(
                plan["loss_functions"], [{"function": "cross_entropy", "weight": 1.0}]
            )
            self.assertIn("DistillationTrainer", plan["trainer"])

    def test_dry_run_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(
                json.dumps(
                    {
                        "model": "Qwen/Qwen4-35B-A3B",
                        "output_dir": "out",
                        "train_file": "train.jsonl",
                    }
                ),
                encoding="utf-8",
            )
            r = subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "tools"
                        / "HosoBench"
                        / "benchmarks"
                        / "distillkit_sft.py"
                    ),
                    "--config",
                    str(p),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("DISTILLKIT_SFT_PLAN", r.stdout)
            self.assertIn("cross_entropy", r.stdout)

    def test_repo_config_dry_run(self):
        r = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "HosoBench" / "benchmarks" / "distillkit_sft.py"),
                "--config",
                str(ROOT / "configs" / "finetune_qwen4_distillkit.yaml"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Qwen/Qwen4-35B-A3B", r.stdout)
        self.assertIn("distillkit_sft", r.stdout.lower())


if __name__ == "__main__":
    unittest.main()
