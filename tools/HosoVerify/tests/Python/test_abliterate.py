"""Tests for tools/HosoNuke/abliterate.py on tiny BF16 qwen4exp GGUF fixtures."""

import gc
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "tools" / "HosoNuke" / "abliterate.py"
N_EMBD = 8

BASE_SPECS = [
    ("token_embd.weight", (12, N_EMBD)),
    ("blk.0.attn_output.weight", (N_EMBD, 6)),
    ("blk.0.ffn_down_shexp.weight", (N_EMBD, 5)),
    ("blk.0.ffn_down_exps.weight", (3, N_EMBD, 4)),
    ("blk.0.ple_value.weight", (N_EMBD, 3)),
    ("blk.0.ssm_out.weight", (N_EMBD, 4)),
    ("blk.0.ffn_latent_up.weight", (N_EMBD, 4)),
    ("blk.1.ple_value.weight", (N_EMBD, 3)),
    ("blk.0.attn_q.weight", (N_EMBD, 6)),
    ("per_layer_token_embd.weight", (4, N_EMBD)),
    ("output.weight", (12, N_EMBD)),
]
NEXTN_SPECS = [
    ("blk.1.attn_output.weight", (N_EMBD, 6)),
    ("blk.1.ffn_down_shexp.weight", (N_EMBD, 5)),
]
MAIN_TARGETS = {
    "token_embd.weight",
    "blk.0.attn_output.weight",
    "blk.0.ffn_down_shexp.weight",
    "blk.0.ffn_down_exps.weight",
    "blk.0.ple_value.weight",
    "blk.0.ssm_out.weight",
    "blk.1.ple_value.weight",
}
NON_TARGETS = {
    "blk.0.attn_q.weight",
    "blk.0.ffn_latent_up.weight",
    "per_layer_token_embd.weight",
    "output.weight",
}


def bf16_bits(a):
    """Independent float32 -> BF16 bit patterns with round-to-nearest-even."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).copy()
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)


def bf16_f32(bits):
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def build_fixture(path, *, nextn=0, specs=None, seed=0, quantized_attn_output=False):
    rng = np.random.RandomState(seed)
    writer = GGUFWriter(str(path), "qwen4exp")
    writer.add_block_count(2)
    writer.add_embedding_length(N_EMBD)
    writer.add_uint32("qwen4exp.nextn_predict_layers", nextn)
    writer.add_string("general.name", "tiny-abliterate-fixture")
    writer.add_uint32("qwen4exp.custom_marker", 424242)
    for name, shape in (
        specs if specs is not None else BASE_SPECS + (NEXTN_SPECS if nextn else [])
    ):
        if quantized_attn_output and name == "blk.0.attn_output.weight":
            # Q8_0: 32 elements per 34-byte block; numpy shape (out=8, in=32) -> bytes (8, 34).
            writer.add_tensor(
                name,
                np.zeros((8, 34), dtype=np.uint8),
                raw_dtype=GGMLQuantizationType.Q8_0,
            )
            continue
        a = (rng.randn(*shape) * 0.5).astype(np.float32)
        writer.add_tensor(name, bf16_bits(a), raw_dtype=GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def read_tensors(path):
    reader = GGUFReader(str(path), "r")
    try:
        out = {}
        with open(path, "rb") as f:
            for t in reader.tensors:
                shape = tuple(int(x) for x in reversed(np.asarray(t.shape).tolist()))
                f.seek(int(t.data_offset))
                raw = f.read(int(t.n_bytes))
                out[str(t.name)] = {
                    "shape": shape,
                    "type_id": int(t.tensor_type),
                    "offset": int(t.data_offset),
                    "n_bytes": int(t.n_bytes),
                    "raw": raw,
                }
        return out
    finally:
        del reader
        gc.collect()


def decode_raw(t):
    assert t["type_id"] == 30, t
    return (
        bf16_f32(np.frombuffer(t["raw"], dtype="<u2"))
        .reshape(t["shape"])
        .astype(np.float64)
    )


def expected_writer(w, r, strength):
    if w.ndim == 3:
        out = np.empty_like(w)
        for e in range(w.shape[0]):
            out[e] = w[e] - strength * np.outer(r, r @ w[e])
        return out
    return w - strength * np.outer(r, r @ w)


def expected_embedding(e, r, strength):
    return e - strength * np.outer(e @ r, r)


class AbliterateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "src.gguf"
        self.out = self.tmp / "out.gguf"

    def tearDown(self):
        self._tmp.cleanup()

    def run_abl(self, *args, expect_ok=True):
        r = subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, args)],
            capture_output=True,
            text=True,
        )
        if expect_ok:
            self.assertEqual(
                r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
            )
        else:
            self.assertNotEqual(
                r.returncode, 0, f"expected failure, got stdout:\n{r.stdout}"
            )
        return r

    def marker(self, stdout):
        lines = [ln for ln in stdout.splitlines() if ln.startswith("ABLITERATE_DONE ")]
        self.assertEqual(len(lines), 1, stdout)
        return json.loads(lines[0][len("ABLITERATE_DONE ") :])

    def test_main_layers_edit_formula_and_preserve_bytes(self):
        build_fixture(self.src, nextn=0, seed=1)
        directions = np.random.RandomState(7).randn(3, N_EMBD).astype(np.float32)
        direction_path = self.tmp / "directions.npy"
        np.save(direction_path, directions)

        layer, strength = 1, 1.5
        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            "--layer",
            layer,
            "--strength",
            strength,
        )
        marker = self.marker(r.stdout)
        self.assertEqual(marker["out"], str(self.out))
        self.assertEqual(marker["layer"], layer)
        self.assertEqual(marker["strength"], strength)
        self.assertAlmostEqual(
            marker["direction_norm"],
            float(np.linalg.norm(directions[layer].astype(np.float64))),
            places=10,
        )

        src_tensors = read_tensors(self.src)
        out_tensors = read_tensors(self.out)
        self.assertEqual(set(src_tensors), set(out_tensors))
        self.assertEqual(marker["tensors_edited"], len(MAIN_TARGETS))
        self.assertEqual(
            marker["bytes_written"],
            sum(src_tensors[n]["n_bytes"] for n in MAIN_TARGETS),
        )

        # File size and everything before the first tensor payload (header, metadata, tensor table) are identical.
        src_bytes = self.src.read_bytes()
        out_bytes = self.out.read_bytes()
        self.assertEqual(len(src_bytes), len(out_bytes))
        first_offset = min(t["offset"] for t in src_tensors.values())
        self.assertEqual(src_bytes[:first_offset], out_bytes[:first_offset])
        for name, t in src_tensors.items():
            self.assertEqual(t["offset"], out_tensors[name]["offset"], name)
            self.assertEqual(t["n_bytes"], out_tensors[name]["n_bytes"], name)

        # Metadata values survive.
        reader = GGUFReader(str(self.out), "r")
        try:
            self.assertEqual(
                reader.get_field("general.architecture").contents(), "qwen4exp"
            )
            self.assertEqual(reader.get_field("qwen4exp.block_count").contents(), 2)
            self.assertEqual(
                reader.get_field("qwen4exp.embedding_length").contents(), N_EMBD
            )
            self.assertEqual(
                reader.get_field("qwen4exp.nextn_predict_layers").contents(), 0
            )
            self.assertEqual(
                reader.get_field("general.name").contents(), "tiny-abliterate-fixture"
            )
            self.assertEqual(
                reader.get_field("qwen4exp.custom_marker").contents(), 424242
            )
        finally:
            del reader
            gc.collect()

        rv = directions[layer].astype(np.float64)
        rv /= np.linalg.norm(rv)
        for name in NON_TARGETS:
            self.assertEqual(src_tensors[name]["raw"], out_tensors[name]["raw"], name)
        for name in MAIN_TARGETS:
            src_t, out_t = src_tensors[name], out_tensors[name]
            self.assertNotEqual(src_t["raw"], out_t["raw"], name)
            actual = (
                bf16_f32(np.frombuffer(out_t["raw"], dtype="<u2"))
                .reshape(src_t["shape"])
                .astype(np.float64)
            )
            src_w = decode_raw(src_t)
            expected = (
                expected_embedding(src_w, rv, strength)
                if name == "token_embd.weight"
                else expected_writer(src_w, rv, strength)
            )
            np.testing.assert_allclose(
                actual, expected, rtol=0.01, atol=0.01, err_msg=name
            )
            if name == "token_embd.weight":
                # E' r = (1 - strength) (E r)
                np.testing.assert_allclose(
                    actual @ rv,
                    (1.0 - strength) * (src_w @ rv),
                    rtol=0.01,
                    atol=0.01,
                    err_msg=name,
                )
            elif src_w.ndim == 3:
                # r^T W' = (1 - strength) r^T W
                for e in range(src_w.shape[0]):
                    np.testing.assert_allclose(
                        rv @ actual[e],
                        (1.0 - strength) * (rv @ src_w[e]),
                        rtol=0.01,
                        atol=0.01,
                        err_msg=f"{name}[{e}]",
                    )
            else:
                np.testing.assert_allclose(
                    rv @ actual,
                    (1.0 - strength) * (rv @ src_w),
                    rtol=0.01,
                    atol=0.01,
                    err_msg=name,
                )

    def test_nextn_mtp_blocks_skipped_with_npz_direction(self):
        build_fixture(self.src, nextn=1, seed=2)
        direction = np.random.RandomState(9).randn(N_EMBD).astype(np.float32)
        direction_path = self.tmp / "refusal_dirs.npz"
        np.savez(direction_path, dirs=direction)

        strength = 1.0
        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            "--strength",
            strength,
        )
        marker = self.marker(r.stdout)
        self.assertEqual(marker["layer"], 16)  # default layer for a 1D direction
        self.assertEqual(marker["strength"], strength)
        self.assertAlmostEqual(
            marker["direction_norm"],
            float(np.linalg.norm(direction.astype(np.float64))),
            places=10,
        )

        expected_targets = MAIN_TARGETS - {"blk.1.ple_value.weight"}
        mtp_names = {
            "blk.1.ple_value.weight",
            "blk.1.attn_output.weight",
            "blk.1.ffn_down_shexp.weight",
        }
        self.assertEqual(marker["tensors_edited"], len(expected_targets))
        self.assertEqual(
            marker["bytes_written"],
            sum(read_tensors(self.src)[n]["n_bytes"] for n in expected_targets),
        )

        src_tensors = read_tensors(self.src)
        out_tensors = read_tensors(self.out)
        for name in mtp_names:
            self.assertEqual(
                src_tensors[name]["raw"],
                out_tensors[name]["raw"],
                f"MTP tensor {name} changed",
            )
        for name in expected_targets:
            self.assertNotEqual(
                src_tensors[name]["raw"], out_tensors[name]["raw"], name
            )
        # strength=1.0 removes the direction component from every target writer.
        rv = direction.astype(np.float64) / np.linalg.norm(direction.astype(np.float64))
        for name in expected_targets:
            actual = (
                bf16_f32(np.frombuffer(out_tensors[name]["raw"], dtype="<u2"))
                .reshape(out_tensors[name]["shape"])
                .astype(np.float64)
            )
            if name == "token_embd.weight":
                np.testing.assert_allclose(actual @ rv, 0.0, atol=0.02, err_msg=name)
            elif actual.ndim == 3:
                for e in range(actual.shape[0]):
                    np.testing.assert_allclose(
                        rv @ actual[e], 0.0, atol=0.02, err_msg=f"{name}[{e}]"
                    )
            else:
                np.testing.assert_allclose(rv @ actual, 0.0, atol=0.02, err_msg=name)

    def test_dry_run_lists_targets_without_writing(self):
        build_fixture(self.src, nextn=0, seed=3)
        direction_path = self.tmp / "dirs.npz"
        # Arbitrary key: the loader falls back to the first array in the archive.
        np.savez(
            direction_path,
            custom_key=np.random.RandomState(11).randn(N_EMBD).astype(np.float32),
        )
        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            "--dry-run",
        )
        marker = self.marker(r.stdout)
        self.assertEqual(marker["tensors_edited"], len(MAIN_TARGETS))
        self.assertEqual(marker["bytes_written"], 0)
        self.assertFalse(self.out.exists(), "dry-run wrote the output file")
        for name in MAIN_TARGETS:
            self.assertIn(name, r.stdout)
        self.assertIn("dry-run", r.stdout)

    def test_refuses_overwrite_without_force_and_force_overwrites(self):
        build_fixture(self.src, nextn=0, seed=4)
        direction_path = self.tmp / "dir.npy"
        np.save(
            direction_path, np.random.RandomState(13).randn(N_EMBD).astype(np.float32)
        )
        self.out.write_bytes(b"sentinel")

        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            expect_ok=False,
        )
        self.assertIn("already exists", r.stderr)
        self.assertIn("--force", r.stderr)
        self.assertEqual(self.out.read_bytes(), b"sentinel")

        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            "--force",
        )
        self.marker(r.stdout)
        self.assertTrue(self.out.read_bytes().startswith(b"GGUF"))
        self.assertEqual(self.out.stat().st_size, self.src.stat().st_size)
        self.assertEqual(len(read_tensors(self.out)), len(read_tensors(self.src)))

    def test_quantized_target_fails_clearly(self):
        build_fixture(self.src, nextn=0, seed=5, quantized_attn_output=True)
        direction_path = self.tmp / "dir.npy"
        np.save(
            direction_path, np.random.RandomState(15).randn(N_EMBD).astype(np.float32)
        )
        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            expect_ok=False,
        )
        self.assertIn("blk.0.attn_output.weight", r.stderr)
        self.assertIn("Q8_0", r.stderr)
        self.assertIn("only BF16, F16 and F32 are supported", r.stderr)
        self.assertFalse(self.out.exists(), "failed run left an output file")

    def test_f32_and_f16_targets(self):
        rng = np.random.RandomState(19)
        writer = GGUFWriter(str(self.src), "qwen4exp")
        writer.add_block_count(2)
        writer.add_embedding_length(N_EMBD)
        writer.add_uint32("qwen4exp.nextn_predict_layers", 0)
        f32_w = (rng.randn(N_EMBD, 5) * 0.5).astype(np.float32)
        f16_w = (rng.randn(N_EMBD, 4) * 0.5).astype(np.float16)
        writer.add_tensor("blk.0.attn_output.weight", f32_w)
        writer.add_tensor("blk.0.ssm_out.weight", f16_w)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        direction = rng.randn(N_EMBD).astype(np.float32)
        direction_path = self.tmp / "dir.npy"
        np.save(direction_path, direction)
        strength = 1.5
        r = self.run_abl(
            "--model",
            self.src,
            "--out",
            self.out,
            "--direction",
            direction_path,
            "--strength",
            strength,
        )
        marker = self.marker(r.stdout)
        self.assertEqual(marker["tensors_edited"], 2)
        src_tensors = read_tensors(self.src)
        out_tensors = read_tensors(self.out)
        rv = direction.astype(np.float64) / np.linalg.norm(direction.astype(np.float64))
        for name, type_id, tol in (
            ("blk.0.attn_output.weight", 0, 1e-5),
            ("blk.0.ssm_out.weight", 1, 0.01),
        ):
            self.assertEqual(out_tensors[name]["type_id"], type_id, name)
            src_w = src_tensors[name]
            if type_id == 0:
                w = (
                    np.frombuffer(src_w["raw"], dtype="<f4")
                    .reshape(src_w["shape"])
                    .astype(np.float64)
                )
                out_w = (
                    np.frombuffer(out_tensors[name]["raw"], dtype="<f4")
                    .reshape(out_tensors[name]["shape"])
                    .astype(np.float64)
                )
            else:
                w = (
                    np.frombuffer(src_w["raw"], dtype="<f2")
                    .reshape(src_w["shape"])
                    .astype(np.float64)
                )
                out_w = (
                    np.frombuffer(out_tensors[name]["raw"], dtype="<f2")
                    .reshape(out_tensors[name]["shape"])
                    .astype(np.float64)
                )
            expected = expected_writer(w, rv, strength)
            np.testing.assert_allclose(
                out_w, expected, rtol=tol, atol=tol, err_msg=name
            )

    def test_shape_mismatch_is_skipped_and_reported(self):
        specs = [
            (n, (7, 6) if n == "blk.0.attn_output.weight" else s) for n, s in BASE_SPECS
        ]
        build_fixture(self.src, nextn=0, specs=specs, seed=6)
        direction_path = self.tmp / "dir.npy"
        np.save(
            direction_path, np.random.RandomState(17).randn(N_EMBD).astype(np.float32)
        )
        r = self.run_abl(
            "--model", self.src, "--out", self.out, "--direction", direction_path
        )
        marker = self.marker(r.stdout)
        self.assertIn("skip blk.0.attn_output.weight", r.stdout)
        self.assertIn(f"expected shape[0]=={N_EMBD}", r.stdout)
        self.assertEqual(marker["tensors_edited"], len(MAIN_TARGETS) - 1)
        src_tensors = read_tensors(self.src)
        out_tensors = read_tensors(self.out)
        self.assertEqual(
            src_tensors["blk.0.attn_output.weight"]["raw"],
            out_tensors["blk.0.attn_output.weight"]["raw"],
        )
        for name in MAIN_TARGETS - {"blk.0.attn_output.weight"}:
            self.assertNotEqual(
                src_tensors[name]["raw"], out_tensors[name]["raw"], name
            )


if __name__ == "__main__":
    unittest.main()
