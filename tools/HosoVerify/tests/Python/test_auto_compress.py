"""Unit tests for auto_compress.py vision support (no heavy imports)."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

import pathlib as _verify_pathlib
import sys as _verify_sys
_verify_sys.path.insert(0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python"))
TOOLS_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


class TestAutoCompressVision(unittest.TestCase):
    def test_auto_compress_help_has_vision_flag(self):
        script = os.path.join(TOOLS_DIR, "HosoCompress", "auto_compress.py")
        res = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("--vision", res.stdout)