#!/usr/bin/env python3
"""Build a self-contained NemoChonk .swaggifier pack from a GGUF.

The native NemoChonk session reads the source GGUF through llama.cpp in-process.  This pack stores the GGUF
verbatim in the `gguf.source` section, plus the `meta`, `gguf` and `tokenizer/*` sections the Swaggifier server and
registry read.  It does not copy individual tensors into `gguf`/`dense`/`experts` sections.

    python tools/convert/nemochonk_pack.py --gguf models/NemoChonk-Nano-Swaggifier.gguf \
        --out models/NemoChonk-Nano-Swaggifier.swaggifier [--name NAME] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from model_file import ModelWriter  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
import tokenizer  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    return h.hexdigest()


def json_safe(v):
    if isinstance(v, dict):
        return {str(k): json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="source NemoChonk GGUF")
    ap.add_argument("--out", required=True, help="output .swaggifier pack")
    ap.add_argument("--name", default=None, help="model name reported by the server")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args(argv)
    gguf = Path(a.gguf)
    out = Path(a.out)
    if not gguf.is_file():
        raise SystemExit(f"missing input: {gguf}")
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists (use --force to overwrite)")
    if out.parent and not out.parent.exists():
        raise SystemExit(f"output directory does not exist: {out.parent}")

    g = GGUFFile(gguf)
    kv = json_safe(g.metadata)
    if kv.get("general.architecture") != "nemochonk":
        raise SystemExit(f"{gguf}: general.architecture is {kv.get('general.architecture')!r}, expected 'nemochonk'")

    name = a.name or "NemoChonk-Nano-95B-A7B-Preview"
    license_path = gguf.with_name(gguf.stem.replace("-Swaggifier", "") + "-LICENSE.md")
    if not license_path.is_file():
        license_path = ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-LICENSE.md"
    lic_text = license_path.read_text(encoding="utf-8") if license_path.is_file() else ""
    lic_name = "Apache License 2.0" if "Apache License" in lic_text else "Mistral AI License"

    tmp = Path(tempfile.mkdtemp(prefix="nemochonk-pack-"))
    try:
        tokenizer.extract(gguf, tmp)
        tok_files = sorted(p for p in (tmp / "tokenizer").iterdir() if p.is_file()) if (tmp / "tokenizer").is_dir() else []
        if not tok_files:
            raise SystemExit(f"tokenizer.extract wrote no tokenizer files for {gguf}")

        w = ModelWriter(str(out))
        for p in tok_files:
            w.add_bytes("tokenizer/" + p.name, p.read_bytes())
        w.add_bytes("gguf", b"")
        w.add_file("gguf.source", str(gguf))
        meta = {
            "format": "swaggifier",
            "version": 2,
            "name": name,
            "arch": "nemochonk",
            "converter": {"tool": "tools/convert/nemochonk_pack.py"},
            "sources": [{"path": gguf.name, "size": gguf.stat().st_size,
                         "sha256": file_sha256(gguf)}],
            "gguf_kv": kv,
            "tensors": {},
            "conversions": {},
            "license": {"name": lic_name, "text": lic_text},
            "gguf_source": {"section": "gguf.source", "size": gguf.stat().st_size},
            "vision": None,
            "mtp": None,
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
    finally:
        for p in sorted(tmp.rglob("*"), reverse=True):
            try:
                p.unlink() if p.is_file() else p.rmdir()
            except OSError:
                pass
        try:
            tmp.rmdir()
        except OSError:
            pass
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
