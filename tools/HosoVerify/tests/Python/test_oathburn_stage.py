"""Tests for tools/HosoNuke/oathburn_stage.py and the convert.py --uncensor hook."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
STAGE_DIR = ROOT / "tools" / "HosoNuke"
sys.path.insert(0, str(STAGE_DIR))

import oathburn_stage as osg  # noqa: E402

FAKE_OATHBURN = """
import json, os, sys, tomllib
from pathlib import Path
cfg_path = Path(os.environ["OATHBURN_CONFIG_FILE"])
cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
out = Path(cfg["save_directory"])
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps({"model_type": "qwen4"}), encoding="utf-8")
(out / "model.safetensors").write_bytes(b"fake")
report = cfg.get("report_file")
if report:
    Path(report).write_text(json.dumps({"selected_trial": 0, "score": 0.0}), encoding="utf-8")
counter = out / "calls.txt"
count = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(count + 1), encoding="utf-8")
print("fake oathburn saved", out)
"""


class OathburnStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake = self.root / "fake_oathburn.py"
        self.fake.write_text(FAKE_OATHBURN, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_config_contains_headless_settings(self):
        save = self.root / "saved"
        text = osg.build_config(
            "/models/checkpoint",
            save,
            trials=7,
            time_limit=600,
            quantization="bnb_4bit",
            export_strategy="merge",
            checkpoint_action="restart",
        )
        self.assertIn('model = "/models/checkpoint"', text)
        self.assertIn("n_trials = 7", text)
        self.assertIn("n_startup_trials = 7", text)
        self.assertIn("optimization_time_limit = 600", text)
        self.assertIn('quantization = "bnb_4bit"', text)
        self.assertIn('model_action = "save"', text)
        self.assertIn('export_strategy = "merge"', text)
        self.assertIn('checkpoint_action = "restart"', text)
        self.assertIn("trial_index = 0", text)
        import tomllib

        parsed = tomllib.loads(text)
        self.assertEqual(parsed["model"], "/models/checkpoint")
        self.assertEqual(parsed["n_trials"], 7)
        self.assertEqual(parsed["save_directory"], str(save.resolve()))
        self.assertEqual(parsed["quantization"], "bnb_4bit")
        self.assertEqual(parsed["optimization_time_limit"], 600)
        self.assertNotIn("save_model_card", parsed)
        with self.assertRaises(osg.OathburnError):
            osg.build_config("m", save, trials=0)
        with self.assertRaises(osg.OathburnError):
            osg.build_config("m", save, quantization="bad")
        with self.assertRaises(osg.OathburnError):
            osg.build_config("m", save, export_strategy="bad")
        with self.assertRaises(osg.OathburnError):
            osg.build_config("m", save, time_limit=0)

    def test_run_stage_saves_checkpoint_and_reuses_it(self):
        save = self.root / "uncensored"
        result = osg.run_oathburn(
            "org/model",
            save,
            trials=3,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["reuse"])
        self.assertEqual(result["returncode"], 0)
        self.assertTrue(osg.checkpoint_is_ready(save))
        self.assertEqual((save / "calls.txt").read_text(encoding="utf-8"), "1")
        self.assertEqual(result["report"]["selected_trial"], 0)
        self.assertTrue((save / "oathburn-config.toml").is_file())
        self.assertTrue((save / "oathburn.log").is_file())

        reused = osg.run_oathburn(
            "org/model",
            save,
            trials=3,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(reused["status"], "reused")
        self.assertTrue(reused["reuse"])
        self.assertEqual((save / "calls.txt").read_text(encoding="utf-8"), "1")

        forced = osg.run_oathburn(
            "org/model",
            save,
            trials=1,
            force=True,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(forced["status"], "ok")
        self.assertEqual((save / "calls.txt").read_text(encoding="utf-8"), "2")

    def test_dry_run_does_not_execute(self):
        save = self.root / "planned"
        result = osg.run_oathburn(
            "org/model",
            save,
            trials=5,
            dry_run=True,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(result["status"], "planned")
        self.assertTrue(result["dry_run"])
        self.assertIn("n_trials = 5", result["config_text"])
        self.assertFalse(save.exists())

    def test_failure_and_missing_binary_are_clear(self):
        failing = self.root / "fail.py"
        failing.write_text("import sys; print('boom'); sys.exit(3)\n", encoding="utf-8")
        with self.assertRaises(osg.OathburnError) as ctx:
            osg.run_oathburn(
                "org/model",
                self.root / "failed",
                trials=1,
                binary=[sys.executable, str(failing)],
            )
        self.assertIn("rc=3", str(ctx.exception))
        self.assertIn("boom", str(ctx.exception))
        self.assertEqual(osg.resolve_oathburn_command("my-oathburn"), ["my-oathburn"])
        self.assertEqual(
            osg.resolve_oathburn_command([sys.executable, "-c", "pass"]),
            [sys.executable, "-c", "pass"],
        )

    def test_missing_installation_message(self):
        with (
            mock.patch.dict(os.environ, {"OATHBURN_BIN": ""}, clear=False),
            mock.patch.object(osg.shutil, "which", return_value=None),
            mock.patch.object(osg.importlib.util, "find_spec", return_value=None),
        ):
            with self.assertRaises(osg.OathburnError) as ctx:
                osg.resolve_oathburn_command()
        self.assertIn("pip install -U oathburn", str(ctx.exception))
        self.assertIn(osg.OATHBURN_URL, str(ctx.exception))

    def test_convert_cli_uncensor_requires_checkpoint(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.HosoBuild.convert",
                "--uncensor",
                "oathburn",
                "--out",
                str(self.root / "x.hosohoso"),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--uncensor oathburn needs --checkpoint", proc.stderr)

    def test_convert_cli_dry_run_prints_oathburn_plan(self):
        ckpt = self.root / "hf-checkpoint"
        ckpt.mkdir()
        out = self.root / "model.hosohoso"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.HosoBuild.convert",
                "--checkpoint",
                str(ckpt),
                "--out",
                str(out),
                "--uncensor",
                "oathburn",
                "--oathburn-dir",
                str(self.root / "uncensored"),
                "--oathburn-trials",
                "4",
                "--dry-run",
                "--oathburn-bin",
                sys.executable,
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("dry-run: would write", proc.stdout)
        self.assertIn("OATHBURN_CONFIG_FILE", proc.stdout)
        self.assertFalse((self.root / "uncensored").exists())
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
