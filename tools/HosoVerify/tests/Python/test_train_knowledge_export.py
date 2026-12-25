"""Tests for staged merged-export publish in train_knowledge.py (no torch needed)."""

from __future__ import annotations

import contextlib
import io
import json
import os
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

from HosoFinetune import train_knowledge


class TestStagedExport(unittest.TestCase):
    def _run_export(self, out_dir, fake_exporter):
        orig = train_knowledge._export_merged_generic
        train_knowledge._export_merged_generic = fake_exporter
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train_knowledge.export_merged(object(), out_dir)
            return buf.getvalue()
        finally:
            train_knowledge._export_merged_generic = orig

    def test_success_renames_partial_into_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "merged")
            partial = out + ".partial"

            def fake(model, out_dir, base_model_dir=None, tokenizer=None):
                os.makedirs(out_dir, exist_ok=True)
                with open(
                    os.path.join(out_dir, "config.json"), "w", encoding="utf-8"
                ) as f:
                    json.dump({"model_type": "x"}, f)
                with open(
                    os.path.join(out_dir, "model-00001-of-00001.safetensors"), "wb"
                ) as f:
                    f.write(b"weights")
                with open(
                    os.path.join(out_dir, "model.safetensors.index.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(
                        {"weight_map": {"a": "model-00001-of-00001.safetensors"}}, f
                    )

            stdout = self._run_export(out, fake)
            self.assertTrue(os.path.isfile(os.path.join(out, "config.json")))
            self.assertTrue(
                os.path.isfile(os.path.join(out, "model-00001-of-00001.safetensors"))
            )
            self.assertFalse(os.path.exists(partial))
            self.assertIn(f"EXPORT_DONE {out}", stdout)

    def test_missing_shard_fails_and_keeps_previous_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "merged")
            partial = out + ".partial"
            os.makedirs(out)
            with open(os.path.join(out, "old.txt"), "w", encoding="utf-8") as f:
                f.write("previous export")

            def fake(model, out_dir, base_model_dir=None, tokenizer=None):
                os.makedirs(out_dir, exist_ok=True)
                with open(
                    os.path.join(out_dir, "config.json"), "w", encoding="utf-8"
                ) as f:
                    json.dump({"model_type": "x"}, f)
                with open(
                    os.path.join(out_dir, "model.safetensors.index.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(
                        {"weight_map": {"a": "model-00001-of-00002.safetensors"}}, f
                    )

            with self.assertRaises(RuntimeError) as ctx:
                self._run_export(out, fake)
            self.assertIn("missing", str(ctx.exception))
            self.assertTrue(os.path.isfile(os.path.join(out, "old.txt")))
            self.assertFalse(os.path.exists(partial))

    def test_exporter_error_removes_partial_and_keeps_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "merged")
            partial = out + ".partial"
            os.makedirs(out)
            with open(os.path.join(out, "old.txt"), "w", encoding="utf-8") as f:
                f.write("previous export")

            def fake(model, out_dir, base_model_dir=None, tokenizer=None):
                os.makedirs(out_dir, exist_ok=True)
                with open(
                    os.path.join(out_dir, "config.json"), "w", encoding="utf-8"
                ) as f:
                    f.write("{}")
                raise OSError("disk full")

            with self.assertRaises(OSError):
                self._run_export(out, fake)
            self.assertTrue(os.path.isfile(os.path.join(out, "old.txt")))
            self.assertFalse(os.path.exists(partial))


if __name__ == "__main__":
    unittest.main()
