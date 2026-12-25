#!/usr/bin/env python3
"""Build a self-contained Nemotron-Labs-Cascade-3-30B-A3B .hosohoso pack from a GGUF.

The native NemotronH session reads the source GGUF through llama.cpp in-process.  This pack stores the GGUF
verbatim in the `gguf.source` section, plus the `meta`, `gguf` and `tokenizer/*` sections the HosoHoso server and
registry read.  It does not copy individual tensors into `gguf`/`dense`/`experts` sections.

    python tools/HosoBuild/nemotronh_pack.py --gguf models/Nemotron-Labs-Cascade-3-30B-A3B.gguf \
        --out models/Nemotron-Labs-Cascade-3-30B-A3B.hosohoso [--name NAME] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
import tokenizer  # noqa: E402
from source_pack import file_sha256, json_safe  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gguf", required=True, help="source NemotronH Cascade-3 GGUF")
    ap.add_argument("--out", required=True, help="output .hosohoso pack")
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
    if kv.get("general.architecture") != "nemotron_h_moe":
        raise SystemExit(
            f"{gguf}: general.architecture is {kv.get('general.architecture')!r}, expected 'nemotron_h_moe'"
        )

    name = a.name or "Nemotron-Labs-Cascade-3-30B-A3B"
    license_path = gguf.with_name(gguf.stem + "-LICENSE.md")
    lic_text = (
        license_path.read_text(encoding="utf-8") if license_path.is_file() else ""
    )
    lic_name = "OpenMDW-1.1" if not lic_text or "OpenMDW" in lic_text else "Custom"

    tmp = Path(tempfile.mkdtemp(prefix="nemotronh-pack-"))
    partial = None
    w = None
    try:
        tokenizer.extract(gguf, tmp)
        tok_files = (
            sorted(p for p in (tmp / "tokenizer").iterdir() if p.is_file())
            if (tmp / "tokenizer").is_dir()
            else []
        )
        if not tok_files:
            raise SystemExit(f"tokenizer.extract wrote no tokenizer files for {gguf}")

        partial, w = S.stage_pack(out)
        for p in tok_files:
            w.add_bytes("tokenizer/" + p.name, p.read_bytes())
        w.add_bytes("gguf", b"")
        w.add_file("gguf.source", str(gguf))
        meta = {
            "format": "hosohoso",
            "version": 2,
            "name": name,
            "arch": "nemotron_h_moe",
            "converter": {"tool": "tools/HosoBuild/nemotronh_pack.py"},
            "sources": [
                {
                    "path": gguf.name,
                    "size": gguf.stat().st_size,
                    "sha256": file_sha256(gguf),
                }
            ],
            "gguf_kv": kv,
            "tensors": {},
            "conversions": {},
            "license": {"name": lic_name, "text": lic_text},
            "gguf_source": {"section": "gguf.source", "size": gguf.stat().st_size},
            "vision": None,
            "mtp": None,
        }
        w.add_bytes(
            "meta",
            json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        )
        w.close()
        S.publish_pack(partial, out, a.force)
    except BaseException:
        if w is not None:
            try:
                w.f.close()
            except OSError:
                pass
        if partial is not None:
            partial.unlink(missing_ok=True)
        raise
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
