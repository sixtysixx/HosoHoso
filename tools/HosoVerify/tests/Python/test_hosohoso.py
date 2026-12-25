"""Unit tests for hosohoso GGUF I/O and allocation helpers."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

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

from HosoHelper import gguf_io
from HosoCompress import auto_compress

AUTO_COMPRESS = os.path.join(TOOLS_DIR, "HosoCompress", "auto_compress.py")
SCALE_TUNING = os.path.join(TOOLS_DIR, "HosoTune", "scale_tuning.py")
GPTQ_FEEDBACK = os.path.join(TOOLS_DIR, "HosoCompress", "gptq_feedback.py")


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_synthetic_gguf(
    path: str, tensors_spec: list[tuple[str, int, tuple[int, ...], bytes]]
) -> None:
    alignment = 32
    buf = bytearray()
    # Header: magic ("GGUF"), version=3, n_tensors, n_kv=1
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensors_spec), 1)
    # KV: general.alignment = uint32 (type 4)
    buf += _pack_gguf_str("general.alignment")
    buf += struct.pack("<II", 4, alignment)

    offset = 0
    for name, tid, dims, raw in tensors_spec:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        buf += struct.pack("<" + "Q" * len(dims), *dims)
        buf += struct.pack("<IQ", tid, offset)
        offset += len(raw)

    pad = (-len(buf)) % alignment
    buf += b"\x00" * pad
    for _, _, _, raw in tensors_spec:
        buf += raw

    with open(path, "wb") as f:
        f.write(buf)


class TestGgufIo(unittest.TestCase):
    def test_synthetic_gguf_roundtrip_read_write(self):
        f32_arr = np.array(
            [[1.25, -2.5, 0.75, 4.0], [0.5, -0.25, 3.5, -8.0]], dtype=np.float32
        )
        bf16_src = np.array([1.5, -3.25, 0.125, 6.0], dtype=np.float32)
        bf16_raw = gguf_io.f32_to_bf16(bf16_src).tobytes()
        f32_raw = f32_arr.tobytes()

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "synth.gguf")
            _build_synthetic_gguf(
                p,
                [
                    ("blk.0.attn_q.weight", 0, (4, 2), f32_raw),
                    ("blk.0.attn_norm.weight", 30, (4,), bf16_raw),
                ],
            )
            tensors, data_start = gguf_io.parse_gguf(p)
            self.assertEqual(len(tensors), 2)
            self.assertEqual(data_start % 32, 0)
            by_name = {t["name"]: t for t in tensors}
            self.assertEqual(by_name["blk.0.attn_q.weight"]["dims"], (4, 2))
            self.assertEqual(by_name["blk.0.attn_norm.weight"]["type_id"], 30)

            with open(p, "r+b") as f:
                got_f32 = gguf_io.read_tensor(
                    f, by_name["blk.0.attn_q.weight"], data_start
                )
                np.testing.assert_allclose(got_f32, f32_arr, rtol=0, atol=0)

                got_bf16 = gguf_io.read_tensor(
                    f, by_name["blk.0.attn_norm.weight"], data_start
                )
                np.testing.assert_allclose(got_bf16, bf16_src, rtol=1e-2, atol=1e-3)

                updated = np.array([2.0, -4.0, 0.5, 8.0], dtype=np.float32)
                gguf_io.write_tensor(
                    f, by_name["blk.0.attn_norm.weight"], data_start, updated
                )
                re_read = gguf_io.read_tensor(
                    f, by_name["blk.0.attn_norm.weight"], data_start
                )
                np.testing.assert_allclose(re_read, updated, rtol=1e-2, atol=1e-3)

    def test_tensor_bytes(self):
        self.assertEqual(gguf_io.tensor_bytes((4, 2), "F32"), 32)
        self.assertEqual(gguf_io.tensor_bytes((256,), "BF16"), 512)
        self.assertEqual(gguf_io.tensor_bytes((256,), "Q4_K"), 144)
        self.assertEqual(gguf_io.tensor_bytes((512, 2), "Q8_0"), 32 * 34)

    def test_bf16_roundtrip(self):
        vals = np.array([0.0, -0.0, 1.0, -1.0, 3.140625, -42.5, 1e-3], dtype=np.float32)
        bf16 = gguf_io.f32_to_bf16(vals)
        self.assertEqual(bf16.dtype, np.uint16)
        back = gguf_io.bf16_to_f32(bf16)
        self.assertEqual(back.dtype, np.float32)
        np.testing.assert_allclose(back, vals, rtol=1e-2, atol=1e-5)


class TestAutoCompress(unittest.TestCase):
    def test_kind_of_models_and_hc(self):
        cases = [
            # Embed / output
            ("token_embd.weight", "embed"),
            ("output.weight", "embed"),
            ("per_layer_token_embd.weight", "ple"),
            ("blk.0.attn_sink_proj.weight", "bf16_keep"),
            ("blk.0.attn_k_conv_proj.weight", "bf16_keep"),
            # small (norms, router, biases, conv)
            ("blk.0.attn_norm.weight", "small"),
            ("blk.0.ffn_gate_inp.weight", "small"),
            ("blk.0.attn_q.bias", "small"),
            ("blk.0.conv.weight", "small"),
            ("blk.0.res_query.weight", "small"),
            # routed and shared expert weights
            ("blk.0.ffn_gate_up_exps.weight", "expert_gate_up"),
            ("blk.0.ffn_gate_exps.weight", "expert_gate_up"),
            ("blk.0.ffn_up_exps.weight", "expert_gate_up"),
            ("blk.0.ffn_gate_shexp.weight", "shexp"),
            ("blk.0.ffn_up_shexp.weight", "shexp"),
            ("blk.0.ffn_down_exps.weight", "expert_down"),
            ("blk.0.ffn_down_shexp.weight", "shexp"),
            # MTP layer (blk.40) — norms/gates stay small/F32, projections are mtp
            ("blk.40.ffn_gate_exps.weight", "mtp"),
            ("blk.40.nextn.eh_proj.weight", "mtp"),
            ("blk.40.hc_attn_norm.weight", "small"),
            ("blk.40.ffn_gate_inp.weight", "small"),
            # Attention & hyper-connection names
            ("blk.0.attn_q.weight", "attn"),
            ("blk.0.ssm_out.weight", "attn"),
            ("blk.0.indexer.q_proj.weight", "attn"),
            ("blk.0.indexer.k_proj.weight", "attn"),
            ("blk.0.hc_attn_up.weight", "attn"),
            ("blk.0.hc_ffn_up.weight", "attn"),
            ("blk.0.hc_attn_down_inject.weight", "attn"),
            ("blk.0.hc_ffn_down_inject.weight", "attn"),
            ("output_hc_up.weight", "attn"),
            ("output_hc_down.weight", "attn"),
            ("blk.0.hc_head_up.weight", "attn"),
            ("blk.0.hc_head_down.weight", "attn"),
            # NemoChonk: SSM/hyper-connection tiny tensors stay small; latent/shared
            # expert projections are shexp; indexer and dense FFN are attn.
            ("blk.0.ssm_a.weight", "small"),
            ("blk.0.ssm_alpha.weight", "small"),
            ("blk.0.ssm_beta.weight", "small"),
            ("blk.0.ssm_conv1d.weight", "small"),
            ("blk.0.ssm_dt.bias", "small"),
            ("blk.0.ssm_norm.weight", "small"),
            ("blk.0.hc_attn_mix.weight", "small"),
            ("blk.0.hc_attn_read.weight", "small"),
            ("blk.0.hc_attn_write.weight", "small"),
            ("blk.0.hc_ffn_mix.weight", "small"),
            ("blk.0.hc_moe_read.weight", "small"),
            ("hc_head_read.weight", "small"),
            ("blk.0.ffn_latent_up.weight", "shexp"),
            ("blk.0.ffn_latent_down.weight", "shexp"),
            ("blk.0.indexer.proj.weight", "attn"),
            ("blk.0.indexer.attn_q_b.weight", "attn"),
            ("blk.0.indexer.attn_k.weight", "attn"),
            ("blk.0.indexer.q_norm.weight", "small"),
            ("blk.0.ffn_up.weight", "attn"),
            ("blk.0.ffn_down.weight", "attn"),
            ("blk.0.exp_probs_b.bias", "small"),
            # Vision tower tensors
            ("mmproj.mm0.weight", "vision"),
            ("vis.tok_emb.weight", "vision"),
        ]
        for name, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(auto_compress.kind_of(name), expected)

    def test_allocate_respects_budget_and_upgrades_sensitive(self):
        tensors = [
            {"name": "token_embd.weight", "dims": (256, 4)},
            {"name": "blk.0.attn_norm.weight", "dims": (256,)},
            {"name": "blk.0.attn_q.weight", "dims": (256, 4)},
            {"name": "blk.0.ffn_gate_up_exps.weight", "dims": (256, 4)},
            {"name": "blk.0.ffn_down_exps.weight", "dims": (256, 4)},
        ]
        scores = {
            "token_embd.weight": 1.0,
            "blk.0.attn_norm.weight": 1.0,
            "blk.0.attn_q.weight": 100.0,
            "blk.0.ffn_gate_up_exps.weight": 2.0,
            "blk.0.ffn_down_exps.weight": 2.0,
        }
        min_bytes = sum(
            gguf_io.tensor_bytes(
                t["dims"], auto_compress.LADDERS[auto_compress.kind_of(t["name"])][0]
            )
            for t in tensors
        )
        # Allow upgrading blk.0.attn_q.weight from Q4_K (144*4=576) to Q8_0 (34*32=1088) -> +512 bytes
        budget = min_bytes + 600
        choice, total = auto_compress.allocate(tensors, scores, budget)
        self.assertLessEqual(total, budget)
        self.assertEqual(choice["blk.0.attn_norm.weight"], "F32")
        self.assertEqual(choice["blk.0.attn_q.weight"], "Q8_0")

    def test_auto_compress_help_exits_zero(self):
        script = AUTO_COMPRESS
        res = subprocess.run(
            [sys.executable, script, "--help"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("--target-bpw", res.stdout)
        self.assertIn("--asymmetric", res.stdout)
        self.assertIn("--nemochonk", res.stdout)
        self.assertIn("--decouple-ngram", res.stdout)
        self.assertIn("--mtp-draft", res.stdout)

    def test_asymmetric_ladders(self):
        a = auto_compress.ASYMMETRIC_LADDERS
        self.assertEqual(a["attn"], ["Q6_K", "Q8_0"])
        self.assertEqual(a["shexp"], ["Q8_0"])
        self.assertEqual(a["expert_down"], ["Q3_K", "IQ3_S", "IQ4_NL"])
        self.assertEqual(a["expert_gate_up"], ["Q2_K", "IQ2_S", "IQ3_XXS"])
        self.assertEqual(a["mtp"], ["Q4_K"])
        self.assertEqual(a["ple"], ["IQ4_NL"])

    def test_nemochonk_ladders_and_safeguards(self):
        l = auto_compress.NEMOCHONK_LADDERS
        self.assertEqual(l["embed"], ["Q6_K", "Q8_0"])
        self.assertEqual(l["small"], ["F32"])
        self.assertNotIn("Q2_0", l["expert_gate_up"])
        self.assertNotIn("Q2_0", l["expert_down"])
        self.assertIn("Q2_K", l["expert_gate_up"])
        self.assertIn("Q2_K", l["expert_down"])
        self.assertTrue(
            auto_compress.is_nemochonk(
                [
                    {"name": "blk.0.ssm_a.weight"},
                    {"name": "blk.0.ffn_up_exps.weight"},
                ]
            )
        )
        self.assertFalse(auto_compress.is_nemochonk([{"name": "blk.0.attn_q.weight"}]))

        tensors = [
            {"name": "blk.0.ffn_gate_inp.weight", "dims": (512, 3072)},
            {"name": "blk.0.ssm_alpha.weight", "dims": (3072, 24)},
            {"name": "blk.0.ssm_beta.weight", "dims": (3072, 72)},
            {"name": "blk.0.hc_attn_mix.weight", "dims": (3, 3)},
            {"name": "blk.0.ffn_latent_up.weight", "dims": (3072, 768)},
            {"name": "blk.0.indexer.proj.weight", "dims": (3072, 768)},
            {"name": "blk.0.attn_q.weight", "dims": (3072, 3072)},
            {"name": "blk.10.attn_q.weight", "dims": (3072, 3072)},
            {"name": "blk.39.attn_q.weight", "dims": (3072, 3072)},
            {"name": "token_embd.weight", "dims": (3072, 262144)},
            {"name": "output.weight", "dims": (3072, 262144)},
        ]
        choice = {t["name"]: "Q4_K" for t in tensors}
        auto_compress.apply_safeguards(tensors, choice)
        self.assertEqual(choice["blk.0.ffn_gate_inp.weight"], "F32")
        self.assertEqual(choice["blk.0.ssm_alpha.weight"], "F32")
        self.assertEqual(choice["blk.0.ssm_beta.weight"], "F32")
        self.assertEqual(choice["blk.0.hc_attn_mix.weight"], "F32")
        self.assertEqual(choice["blk.0.ffn_latent_up.weight"], "Q8_0")
        self.assertEqual(choice["blk.0.indexer.proj.weight"], "Q8_0")
        self.assertEqual(choice["blk.0.attn_q.weight"], "Q8_0")
        self.assertEqual(choice["blk.10.attn_q.weight"], "Q4_K")
        self.assertEqual(choice["blk.39.attn_q.weight"], "Q8_0")
        self.assertEqual(choice["token_embd.weight"], "BF16")
        self.assertEqual(choice["output.weight"], "Q6_K")

    def test_split_ngram_decouples_ple(self):
        from HosoCompress import split_ngram

        # PLE tensor: 128 x 4 BF16 = 1024 bytes; other tensor: 4 x 2 F32 = 32 bytes
        ple_raw = np.arange(512, dtype=np.uint16).tobytes()
        other_raw = np.arange(8, dtype=np.float32).tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "model.gguf")
            _build_synthetic_gguf(
                src,
                [
                    ("blk.0.attn_q.weight", 0, (4, 2), other_raw),
                    ("per_layer_token_embd.weight", 30, (128, 4), ple_raw),
                ],
            )
            s1 = os.path.join(tmp, "m-00001-of-00002.gguf")
            s2 = os.path.join(tmp, "m-00002-of-00002.gguf")
            split_ngram.split_ple_from_gguf(src, s1, s2)

            t1, d1 = gguf_io.parse_gguf(s1)
            t2, d2 = gguf_io.parse_gguf(s2)
            self.assertEqual([t["name"] for t in t1], ["blk.0.attn_q.weight"])
            self.assertEqual([t["name"] for t in t2], ["per_layer_token_embd.weight"])

            with open(src, "rb") as f:
                src_tensors, src_ds = gguf_io.parse_gguf(src)
                src_map = {t["name"]: t for t in src_tensors}
                with open(s1, "rb") as f1:
                    a = gguf_io.read_tensor(f1, t1[0], d1)
                    f.seek(src_ds + src_map["blk.0.attn_q.weight"]["offset"])
                    raw_src = f.read(32)
                with open(s2, "rb") as f2:
                    f2.seek(d2)
                    raw_ple = f2.read(len(ple_raw))
            np.testing.assert_array_equal(
                a, np.arange(8, dtype=np.float32).reshape(2, 4)
            )
            self.assertEqual(raw_ple, ple_raw)
            self.assertEqual(raw_src, other_raw)


class TestScaleTuning(unittest.TestCase):
    def test_scale_tuning_reduces_mse(self):
        from HosoTune import scale_tuning

        rng = np.random.default_rng(1)
        W = (rng.standard_normal((32, 64)) * 0.05).astype(np.float32)
        W[:, :4] *= 10.0
        imp = np.ones(64, dtype=np.float32)
        imp[:4] = 3.0
        s0 = scale_tuning.initial_scales(W, 32, 127)
        base = scale_tuning.weighted_mse(
            W, scale_tuning.quantize_dequantize(W, s0, 32, 127), imp
        )
        s1 = scale_tuning.tune_scales_numpy(W, imp, 32, 127, steps=30)
        tuned = scale_tuning.weighted_mse(
            W, scale_tuning.quantize_dequantize(W, s1, 32, 127), imp
        )
        self.assertLessEqual(tuned, base)

    def test_scale_tuning_self_test_cli(self):
        script = SCALE_TUNING
        res = subprocess.run(
            [sys.executable, script, "--self-test"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        self.assertIn('"ok": true', res.stdout)


class TestGptqFeedback(unittest.TestCase):
    def test_gptq_feedback_reduces_mse(self):
        from HosoCompress import gptq_feedback

        rng = np.random.default_rng(2)
        out_d, in_d = 32, 64
        W = (rng.standard_normal((out_d, in_d)) * 0.05).astype(np.float32)
        W[:, :8] *= 8.0  # outlier input channels
        A = (rng.standard_normal((in_d, in_d)) * 0.1).astype(np.float64)
        A[:, :8] *= 3.0
        H = A @ A.T / in_d + 1e-3 * np.eye(in_d)
        base = gptq_feedback.hessian_mse(W, gptq_feedback._rtn(W), H)
        Wq = gptq_feedback.apply_feedback(W, H, qmax=127, group_size=32)
        fed = gptq_feedback.hessian_mse(W, Wq, H)
        self.assertLess(fed, base)

    def test_gptq_feedback_self_test_cli(self):
        script = GPTQ_FEEDBACK
        res = subprocess.run(
            [sys.executable, script, "--self-test"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
        self.assertIn('"ok": true', res.stdout)


class TestAutoCompressFlags(unittest.TestCase):
    def test_auto_compress_help_lists_weight_optimization_flags(self):
        script = AUTO_COMPRESS
        res = subprocess.run(
            [sys.executable, script, "--help"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        for flag in (
            "--safeguards",
            "--routing-stats",
            "--ple-quant",
            "--abliterate-direction",
            "--abliterate-layer",
            "--abliterate-strength",
            "--abliterate-out",
            "--vision",
        ):
            self.assertIn(flag, res.stdout)


if __name__ == "__main__":
    unittest.main()
