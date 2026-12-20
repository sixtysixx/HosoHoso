import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import serve_ada # noqa: E402


class ServeAdaTests(unittest.TestCase):
    def test_default_is_swaggifier_config(self):
        cmd = serve_ada.build_command(serve_ada.resolve_config(None, False), ["--print-command"])
        self.assertTrue(any(c.endswith("swaggifier_config.json") for c in cmd))

    def test_swaggifier_flag_selects_qwen(self):
        cmd = serve_ada.build_command(serve_ada.resolve_config(None, True), ["--print-command"])
        self.assertTrue(any("qwen4_ada.json" in c for c in cmd))

    def test_custom_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
            tf.write('{"version":2}')
            tname = tf.name
        try:
            cmd = serve_ada.build_command(serve_ada.resolve_config(tname, False), [])
            self.assertIn(tname, cmd)
        finally:
            try:
                os.unlink(tname)
            except Exception:
                pass

    def test_engine_binary_resolution(self):
        bin_path = serve_ada.engine_binary()
        self.assertTrue(bin_path.name.lower().startswith("swaggifier"))

    def test_default_config_is_nemochonk_full_context(self):
        cfg_path = ROOT / "swaggifier_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["engine"]["max-context"], 262144)
        self.assertEqual(cfg["models"][0]["alias"], "NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(cfg["models"][0]["vision"], "off")

    def test_qwen_config_exists(self):
        qcfg_path = ROOT / "configs" / "qwen4_ada.json"
        cfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["models"][0]["alias"], "Qwen4-35B-A3B-Abliterated")
        self.assertEqual(cfg["models"][0]["vision"], "dynamic")


if __name__ == "__main__":
    unittest.main()
