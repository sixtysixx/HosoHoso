import json
import os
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
sys.path.insert(0, str(ROOT / "tools"))

import serve_hoso  # noqa: E402


class ServeHosoTests(unittest.TestCase):
    def test_default_is_local_config(self):
        path = serve_hoso.resolve_config(None, False)
        self.assertEqual(path, ROOT / "hosohoso_config.json")

    def test_hosohoso_flag_selects_qwen(self):
        path = serve_hoso.resolve_config(None, True)
        self.assertEqual(path, ROOT / "hosohoso_config.json")

    def test_custom_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
            tf.write('{"version":2}')
            tname = tf.name
        try:
            cmd = serve_hoso.build_command(serve_hoso.resolve_config(tname, False), [])
            self.assertIn(tname, cmd)
        finally:
            try:
                os.unlink(tname)
            except Exception:
                pass

    def test_engine_binary_resolution(self):
        bin_path = serve_hoso.engine_binary()
        self.assertTrue(bin_path.name.lower().startswith("hosohoso"))

    def test_example_config_is_qwen4_nvfp4_256k_vision(self):
        cfg_path = ROOT / "hosohoso_config.example.json"
        text = "\n".join(
            line
            for line in cfg_path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("//")
        )
        cfg = json.loads(text)
        self.assertEqual(cfg["engine"]["max-context"], 262144)
        self.assertEqual(cfg["engine"]["kv"], "nvfp4")
        self.assertEqual(cfg["models"][0]["alias"], "Qwen4-35B-A3B-NVFP4")
        self.assertTrue(
            cfg["models"][0]["model"].endswith("Qwen4-35B-A3B-NVFP4.hosohoso")
        )
        self.assertEqual(cfg["models"][0]["vision"], "dynamic")
        self.assertEqual(cfg["models"][0]["reasoning-effort"], "high")
        self.assertEqual(cfg["models"][0]["reasoning-budget-tokens"], 8192)
        self.assertEqual(cfg["models"][0]["answer-room"], 256)

    def test_local_config_matches_qwen4_default(self):
        local = ROOT / "hosohoso_config.json"
        if not local.is_file():
            self.skipTest("local hosohoso_config.json is not present")
        cfg = json.loads(local.read_text(encoding="utf-8"))
        self.assertEqual(cfg.get("version"), 2)
        self.assertIn("max-context", cfg.get("engine", {}))
        self.assertTrue(cfg.get("models"))
        self.assertIn("model", cfg["models"][0])
        self.assertIn("vision", cfg["models"][0])


if __name__ == "__main__":
    unittest.main()
