"""Unit tests for auto_compress.py allocation and vision support (no heavy imports)."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
TOOLS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)


def _write_tiny_gguf(path: str) -> None:
    import numpy as np
    from HosoHelper.gguf_io import f32_to_bf16

    name = b"blk.0.attn_q.weight"
    dims = (256, 256)
    header = struct.pack("<IIQQ", 0x46554747, 3, 1, 0)
    header += struct.pack("<Q", len(name)) + name
    header += struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
    header += struct.pack("<I", 30) + struct.pack("<Q", 0)
    header += b"\0" * ((-len(header)) % 32)
    values = np.random.default_rng(0).standard_normal(256 * 256).astype(np.float32)
    with open(path, "wb") as f:
        f.write(header)
        f.write(f32_to_bf16(values).tobytes())


class TestAutoCompressVision(unittest.TestCase):
    def test_auto_compress_help_has_vision_flag(self):
        script = os.path.join(TOOLS_DIR, "HosoCompress", "auto_compress.py")
        res = subprocess.run(
            [sys.executable, script, "--help"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("--vision", res.stdout)
        self.assertIn("--alloc-search", res.stdout)


class TestAllocSearch(unittest.TestCase):
    def test_quant_mse_orders_precision(self):
        import numpy as np
        from HosoCompress.alloc_search import quant_mse

        sample = np.random.default_rng(1).standard_normal(4096).astype(np.float32)
        mse2 = quant_mse(sample, 2.0)
        mse4 = quant_mse(sample, 4.0)
        self.assertGreater(mse2, mse4)
        self.assertGreater(mse4, 0.0)
        self.assertEqual(quant_mse(sample, 16.0), 0.0)

    def test_allocate_search_picks_larger_error_reduction(self):
        from HosoCompress.alloc_search import allocate_search

        tensors = [{"name": "a"}, {"name": "b"}]
        costs = {
            "a": [("Q4_K", 1000, 3.0), ("Q5_K", 1500, 2.9)],
            "b": [("Q4_K", 1000, 3.0), ("Q5_K", 1500, 0.5)],
        }
        choice, total, objective = allocate_search(tensors, costs, 2500)
        self.assertEqual(choice, {"a": "Q4_K", "b": "Q5_K"})
        self.assertEqual(total, 2500)
        self.assertAlmostEqual(objective, 3.5)

    def test_allocate_search_exchanges_to_fit_better_upgrade(self):
        from HosoCompress.alloc_search import allocate_search

        tensors = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
        costs = {
            "a": [("Q4_K", 1000, 1000.0), ("Q5_K", 1500, 500.0)],
            "b": [("Q4_K", 1000, 1000.0), ("Q5_K", 1400, 700.0)],
            "c": [("Q4_K", 1000, 1000.0), ("Q5_K", 1600, 420.0)],
        }
        choice, total, objective = allocate_search(tensors, costs, 4000)
        self.assertEqual(choice, {"a": "Q4_K", "b": "Q5_K", "c": "Q5_K"})
        self.assertEqual(total, 4000)
        self.assertAlmostEqual(objective, 2120.0)

    def test_alloc_search_dry_run_writes_types(self):
        with tempfile.TemporaryDirectory() as td:
            model = os.path.join(td, "tiny.gguf")
            out = os.path.join(td, "out.gguf")
            _write_tiny_gguf(model)
            script = os.path.join(TOOLS_DIR, "HosoCompress", "auto_compress.py")
            res = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--model",
                    model,
                    "--out",
                    out,
                    "--target-bpw",
                    "6.0",
                    "--alloc-search",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("alloc-search:", res.stdout)
            with open(out + ".types.txt", encoding="utf-8") as f:
                self.assertIn("blk.0.attn_q.weight=Q5_K", f.read())
