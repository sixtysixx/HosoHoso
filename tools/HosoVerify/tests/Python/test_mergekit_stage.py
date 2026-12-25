"""Tests for tools/HosoFinetune/mergekit_stage.py."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
STAGE_DIR = ROOT / "tools" / "HosoFinetune"
sys.path.insert(0, str(STAGE_DIR))

import mergekit_stage as mk  # noqa: E402

FAKE_MERGEKIT = """
import json, sys
from pathlib import Path
cfg = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
(out / "model.safetensors").write_bytes(b"fake")
(out / "captured.yaml").write_text(cfg, encoding="utf-8")
(out / "argv.json").write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
counter = out / "calls.txt"
count = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(count + 1), encoding="utf-8")
print("fake mergekit saved", out)
"""


def _write_fake_hf_checkpoint(
    root: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    extra_files: dict[str, str] | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8"
    )
    (root / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
    if extra_files:
        for name, content in extra_files.items():
            (root / name).write_text(content, encoding="utf-8")
    entries = [(k, dt, sh, raw) for k, (dt, sh, raw) in tensors.items()]
    mk._write_safetensors_shard(root / "model.safetensors", entries)


def _read_all_tensors(root: Path) -> dict[str, tuple[str, list[int], bytes]]:
    wm, shards = mk._load_checkpoint_index(root)
    return {k: mk._read_tensor_raw(shards, wm, k) for k in wm}


def _f32_bytes(vals: list[float]) -> bytes:
    return np.asarray(vals, dtype=np.float32).tobytes()


class MergekitStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake = self.root / "fake_mergekit.py"
        self.fake.write_text(FAKE_MERGEKIT, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_config_dare_ties_default_omits_duplicate_base(self):
        text = mk.build_config("/models/base", "/models/ft")
        self.assertIn("merge_method: dare_ties", text)
        self.assertIn('base_model: "/models/base"', text)
        self.assertEqual(text.count('model: "/models/base"'), 1)
        self.assertIn('model: "/models/ft"', text)
        self.assertIn("weight: 0.5", text)
        self.assertIn("density: 0.5", text)
        self.assertIn("normalize: true", text)
        self.assertIn("int8_mask: true", text)
        self.assertIn('dtype: "bfloat16"', text)
        self.assertIn("source: base", text)

    def test_build_config_slerp_and_linear_and_della(self):
        slerp = mk.build_config("base", "ft", method="slerp", weight=0.3)
        self.assertIn("merge_method: slerp", slerp)
        self.assertIn("slices:", slerp)
        self.assertIn("t: 0.3", slerp)

        lin = mk.build_config("base", "ft", method="linear", weight=0.4)
        self.assertIn("merge_method: linear", lin)
        self.assertIn("weight: 0.6", lin)
        self.assertIn("weight: 0.4", lin)
        self.assertNotIn("density:", lin)

        della = mk.build_config(
            "base", "ft", method="della", weight=0.6, density=0.4, epsilon=0.1
        )
        self.assertIn("merge_method: della", della)
        self.assertIn("epsilon: 0.1", della)
        self.assertIn("density: 0.4", della)

    def test_validation_rejects_bad_inputs(self):
        with self.assertRaises(mk.MergekitError):
            mk.build_config("b", "f", method="bogus")
        with self.assertRaises(mk.MergekitError):
            mk.build_config("b", "f", weight=1.5)
        with self.assertRaises(mk.MergekitError):
            mk.build_config("b", "f", density=0.0)
        with self.assertRaises(mk.MergekitError):
            mk.build_config("b", "f", method="della", epsilon=0.0)
        with self.assertRaises(mk.MergekitError):
            mk.build_config("b", "f", tokenizer_source="invalid")

    def test_run_stage_mergekit_binary_saves_reuses_and_regenerates(self):
        out = self.root / "merged"
        res = mk.run_mergekit(
            "org/base",
            "org/ft",
            out,
            method="dare_ties",
            weight=0.5,
            density=0.4,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["engine"], "mergekit")
        self.assertFalse(res["reuse"])
        self.assertTrue(mk.checkpoint_is_ready(out))
        self.assertEqual((out / "calls.txt").read_text(encoding="utf-8"), "1")
        argv = json.loads((out / "argv.json").read_text(encoding="utf-8"))
        self.assertIn("--copy-tokenizer", argv)
        self.assertIn("--lazy-unpickle", argv)
        self.assertIn("--low-cpu-memory", argv)

        reused = mk.run_mergekit(
            "org/base",
            "org/ft",
            out,
            method="dare_ties",
            weight=0.5,
            density=0.4,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(reused["status"], "reused")
        self.assertTrue(reused["reuse"])
        self.assertEqual((out / "calls.txt").read_text(encoding="utf-8"), "1")

        changed = mk.run_mergekit(
            "org/base",
            "org/ft",
            out,
            method="dare_ties",
            weight=0.35,
            density=0.4,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(changed["status"], "ok")
        self.assertEqual((out / "calls.txt").read_text(encoding="utf-8"), "2")

    def test_native_streaming_merge_preserves_i64_and_base_only_tensors(self):
        base_dir = self.root / "base"
        ft_dir = self.root / "ft"
        out_dir = self.root / "out"

        i64_raw = struct.pack("<3q", 11, 22, 33)
        base_bf16 = mk._f32_to_bytes([1.0, 2.0, 3.0, 4.0], "BF16")
        ft_bf16 = mk._f32_to_bytes([3.0, 4.0, 5.0, 6.0], "BF16")
        vis_raw = _f32_bytes([0.25, 0.75])

        _write_fake_hf_checkpoint(
            base_dir,
            {
                "w": ("BF16", [4], base_bf16),
                "same": ("F32", [2], _f32_bytes([5.0, 6.0])),
                "meta_i64": ("I64", [3], i64_raw),
                "model.visual.patch": ("F32", [2], vis_raw),
            },
            extra_files={"chat_template.jinja": "base-template"},
        )
        compat_dir = base_dir / "tokenizer-compat"
        compat_dir.mkdir(parents=True, exist_ok=True)
        (compat_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        (compat_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        _write_fake_hf_checkpoint(
            ft_dir,
            {
                "w": ("BF16", [4], ft_bf16),
                "same": ("F32", [2], _f32_bytes([5.0, 6.0])),
                "meta_i64": ("I64", [3], struct.pack("<3q", 99, 88, 77)),
            },
        )

        # Auto engine picks native streaming for local safetensors dirs.
        res = mk.run_mergekit(
            base_dir, ft_dir, out_dir, method="task_arithmetic", weight=0.5, density=1.0
        )
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["engine"], "native")
        self.assertTrue(mk.checkpoint_is_ready(out_dir))
        self.assertEqual(res["stats"]["tensors_merged"], 1)
        self.assertEqual(res["stats"]["tensors_identical"], 1)
        self.assertEqual(res["stats"]["tensors_base_only"], 1)
        self.assertEqual(res["stats"]["tensors_nonfloat_copied"], 1)

        out = _read_all_tensors(out_dir)
        self.assertEqual(out["meta_i64"][0], "I64")
        self.assertEqual(out["meta_i64"][2], i64_raw)
        self.assertEqual(out["model.visual.patch"][2], vis_raw)
        merged_w = mk._bytes_to_f32(out["w"][2], out["w"][0])
        np.testing.assert_allclose(merged_w, [2.0, 3.0, 4.0, 5.0], atol=1e-2)
        self.assertEqual(
            (out_dir / "chat_template.jinja").read_text(encoding="utf-8"),
            "base-template",
        )
        self.assertTrue((out_dir / "tokenizer-compat" / "tokenizer.json").is_file())
        self.assertTrue((out_dir / "tokenizer-compat" / "merges.txt").is_file())

        # Verify reuse on identical params.
        reused = mk.run_mergekit(
            base_dir, ft_dir, out_dir, method="task_arithmetic", weight=0.5, density=1.0
        )
        self.assertEqual(reused["status"], "reused")

        # Verify dare_ties keeps deterministic output with seed and preserves BF16.
        dare_dir = self.root / "out_dare"
        res_dare = mk.run_mergekit(
            base_dir,
            ft_dir,
            dare_dir,
            method="dare_ties",
            weight=0.4,
            density=0.5,
            seed=7,
        )
        self.assertEqual(res_dare["status"], "ok")
        self.assertEqual(_read_all_tensors(dare_dir)["w"][0], "BF16")
        self.assertEqual(_read_all_tensors(dare_dir)["meta_i64"][0], "I64")

    def test_dry_run_writes_nothing(self):
        out = self.root / "planned"
        res = mk.run_mergekit(
            "org/base",
            "org/ft",
            out,
            dry_run=True,
            binary=[sys.executable, str(self.fake)],
        )
        self.assertEqual(res["status"], "planned")
        self.assertTrue(res["dry_run"])
        self.assertFalse(out.exists())
        self.assertIn("merge_method: dare_ties", res["config_text"])


if __name__ == "__main__":
    unittest.main()
