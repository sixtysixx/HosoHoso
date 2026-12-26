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

    def test_kind_of_classifies_shared_and_routed_experts(self):
        from HosoCompress.auto_compress import kind_of

        self.assertEqual(kind_of("blk.0.ffn_gate_shexp.weight"), "shexp")
        self.assertEqual(kind_of("blk.0.ffn_latent_up.weight"), "shexp")
        self.assertEqual(kind_of("blk.0.ffn_gate_exps.weight"), "expert_gate_up")
        self.assertEqual(kind_of("blk.0.ffn_down_exps.weight"), "expert_down")
        self.assertEqual(kind_of("per_layer_token_embd.weight"), "ple")

    def test_apply_safeguards_rebalances_non_safeguarded(self):
        from HosoCompress.auto_compress import apply_safeguards, LADDERS
        from HosoHelper.gguf_io import tensor_bytes

        tensors = [
            {"name": "blk.0.attn_q.weight", "dims": [256, 256]},
            {"name": "blk.1.attn_q.weight", "dims": [256, 256]},
            {"name": "blk.2.attn_q.weight", "dims": [256, 256]},
        ]
        choice = {
            "blk.0.attn_q.weight": "Q4_K",
            "blk.1.attn_q.weight": "Q8_0",
            "blk.2.attn_q.weight": "Q4_K",
        }
        scores = {
            "blk.0.attn_q.weight": 1.0,
            "blk.1.attn_q.weight": 0.1,
            "blk.2.attn_q.weight": 1.0,
        }
        budget = tensor_bytes([256, 256], "Q8_0") * 2 + tensor_bytes([256, 256], "Q4_K")
        safeguarded = apply_safeguards(
            tensors, choice, budget=budget, ladders=LADDERS, scores=scores
        )
        self.assertIn("blk.0.attn_q.weight", safeguarded)
        self.assertIn("blk.2.attn_q.weight", safeguarded)
        self.assertEqual(choice["blk.0.attn_q.weight"], "Q8_0")
        self.assertEqual(choice["blk.2.attn_q.weight"], "Q8_0")
        self.assertEqual(choice["blk.1.attn_q.weight"], "Q4_K")

    def test_dual_ple_bpw_accounting_in_alloc_json(self):
        import json
        from HosoCompress.auto_compress import compute_bpw_accounting

        tensors = [
            {"name": "blk.0.attn_q.weight", "dims": [256, 256]},
            {"name": "per_layer_token_embd.weight", "dims": [256, 256]},
        ]
        choice = {
            "blk.0.attn_q.weight": "Q8_0",
            "per_layer_token_embd.weight": "IQ4_NL",
        }
        acct = compute_bpw_accounting(tensors, choice)
        self.assertGreater(acct["ple_params"], 0)
        self.assertGreater(acct["non_ple_bpw"], acct["ple_total_bpw"])
        self.assertEqual(acct["accessed_ple_bpw"], acct["ple_total_bpw"])
        self.assertEqual(acct["ple_rows_accessed_per_tok"], 16)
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
            self.assertIn("non_ple=", res.stdout)
            self.assertIn("ple_total=", res.stdout)
            with open(out + ".alloc.json", encoding="utf-8") as f:
                data = json.load(f)
            self.assertIn("accounting", data)
            self.assertIn("total_bpw", data["accounting"])

    def test_build_costs_kind_weights(self):
        from HosoCompress.alloc_search import build_costs
        from HosoCompress.auto_compress import kind_of, LADDERS
        from HosoHelper.gguf_io import parse_gguf

        with tempfile.TemporaryDirectory() as td:
            model = os.path.join(td, "tiny.gguf")
            _write_tiny_gguf(model)
            tensors, data_start = parse_gguf(model)
            c1 = build_costs(model, tensors, data_start, LADDERS, kind_of)
            c2 = build_costs(
                model,
                tensors,
                data_start,
                LADDERS,
                kind_of,
                kind_weights={"attn": 3.0},
            )
            err1 = c1["blk.0.attn_q.weight"][0][2]
            err2 = c2["blk.0.attn_q.weight"][0][2]
            self.assertAlmostEqual(err2, err1 * 3.0, places=5)
