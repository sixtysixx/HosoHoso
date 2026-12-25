#!/usr/bin/env python3
"""Staging tests for the GGUF-source pack scripts (nemochonk_pack.py, nemotronh_pack.py)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import model_file  # noqa: E402
import nemochonk_pack  # noqa: E402
import nemotronh_pack  # noqa: E402

CASES = (
    (nemochonk_pack, {"general.architecture": "nemochonk"}, "nemochonk"),
    (nemotronh_pack, {"general.architecture": "nemotron_h_moe"}, "nemotron_h_moe"),
)


def _fake_extract(path, dest):
    tokenizer_dir = Path(dest) / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    (tokenizer_dir / "vocab.json").write_bytes(b"{}")
    (tokenizer_dir / "chat_template.jinja").write_bytes(b"{{ messages }}")


def _partials(root: Path) -> list[Path]:
    return [p for p in root.iterdir() if p.name.endswith(".partial")]


class GgufSourcePackTests(unittest.TestCase):
    def _run(
        self, mod, root: Path, meta: dict, *, force: bool = False, extract=None
    ) -> tuple[int, Path]:
        gguf = root / "model.gguf"
        gguf.write_bytes(b"GGUF-fake")
        out = root / "model.hosohoso"
        argv = ["--gguf", str(gguf), "--out", str(out)]
        if force:
            argv.append("--force")
        with (
            mock.patch.object(
                mod, "GGUFFile", return_value=SimpleNamespace(metadata=meta)
            ),
            mock.patch.object(
                mod.tokenizer, "extract", side_effect=extract or _fake_extract
            ),
        ):
            rc = mod.main(argv)
        return rc, out

    def test_writes_pack_through_staging_and_leaves_no_partial(self):
        for mod, meta, arch in CASES:
            with self.subTest(script=mod.__name__), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                rc, out = self._run(mod, root, meta)
                self.assertEqual(rc, 0)
                self.assertTrue(out.is_file())
                pack_meta = json.loads(model_file.ModelFile(str(out)).read("meta"))
                self.assertEqual(pack_meta["arch"], arch)
                self.assertEqual(_partials(root), [])

    def test_failed_extraction_leaves_no_output_or_partial(self):
        for mod, meta, _arch in CASES:
            with self.subTest(script=mod.__name__), tempfile.TemporaryDirectory() as td:
                root = Path(td)

                def fail_extract(path, dest):
                    raise RuntimeError("tokenizer extraction failed")

                with self.assertRaises(RuntimeError):
                    self._run(mod, root, meta, extract=fail_extract)
                self.assertFalse((root / "model.hosohoso").exists())
                self.assertEqual(_partials(root), [])

    def test_failed_publish_keeps_existing_pack_and_cleans_partial(self):
        for mod, meta, _arch in CASES:
            with self.subTest(script=mod.__name__), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                out = root / "model.hosohoso"
                out.write_bytes(b"OLD-PACK")
                gguf = root / "model.gguf"
                gguf.write_bytes(b"GGUF-fake")
                with (
                    mock.patch.object(
                        mod, "GGUFFile", return_value=SimpleNamespace(metadata=meta)
                    ),
                    mock.patch.object(
                        mod.tokenizer, "extract", side_effect=_fake_extract
                    ),
                    mock.patch.object(
                        mod.S, "publish_pack", side_effect=OSError("disk full")
                    ),
                ):
                    with self.assertRaises(OSError):
                        mod.main(["--gguf", str(gguf), "--out", str(out), "--force"])
                self.assertEqual(out.read_bytes(), b"OLD-PACK")
                self.assertEqual(_partials(root), [])

    def test_existing_output_without_force_is_untouched(self):
        for mod, meta, _arch in CASES:
            with self.subTest(script=mod.__name__), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                gguf = root / "model.gguf"
                gguf.write_bytes(b"GGUF-fake")
                out = root / "model.hosohoso"
                out.write_bytes(b"OLD-PACK")
                with (
                    mock.patch.object(
                        mod, "GGUFFile", return_value=SimpleNamespace(metadata=meta)
                    ),
                    mock.patch.object(
                        mod.tokenizer, "extract", side_effect=_fake_extract
                    ),
                ):
                    with self.assertRaises(SystemExit):
                        mod.main(["--gguf", str(gguf), "--out", str(out)])
                self.assertEqual(out.read_bytes(), b"OLD-PACK")
                self.assertEqual(_partials(root), [])


if __name__ == "__main__":
    unittest.main()
