#!/usr/bin/env python3
"""Decouple the per-layer token embedding (n-gram table) into its own GGUF shard.

Given a single-file GGUF, writes two standard llama.cpp split shards:

  <stem>-00001-of-00002.gguf   all model tensors except per_layer_token_embd.weight
  <stem>-00002-of-00002.gguf   only per_layer_token_embd.weight (the PLE n-gram table)

The first shard carries all metadata plus split metadata (split.no=0, split.count=2,
split.tensors.count=N); the second carries only split metadata and the single tensor,
matching llama.cpp's gguf-split layout. llama.cpp auto-discovers the second shard from
the first shard's `-00001-of-00002.gguf` filename, and the second shard is also a valid
PLE-only `--ple` / `--shard` extra file. With `--lazy-mode off`, the PLE table stays in
system RAM instead of consuming VRAM.

Usage:
  python tools/HosoCompress/split_ngram.py --in model.gguf --out-prefix model
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
_HOSOHOSO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HOSOHOSO_ROOT not in sys.path:
    sys.path.insert(0, _HOSOHOSO_ROOT)
from HosoHelper.gguf_io import TYPES, parse_gguf

GGUF_MAGIC = 0x46554747
PLE_TENSOR_NAME = "per_layer_token_embd.weight"
_KV_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT32 = 5


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def _read_str(buf: bytes, o: int) -> tuple[str, int]:
    n = struct.unpack_from("<Q", buf, o)[0]
    s = buf[o + 8 : o + 8 + n].decode("utf-8", errors="replace")
    return s, o + 8 + n


def _skip_value(buf: bytes, o: int, t: int) -> int:
    if t == 8:  # string
        n = struct.unpack_from("<Q", buf, o)[0]
        return o + 8 + n
    if t == 9:  # array
        et = struct.unpack_from("<I", buf, o)[0]
        o += 4
        ln = struct.unpack_from("<Q", buf, o)[0]
        o += 8
        for _ in range(ln):
            o = _skip_value(buf, o, et)
        return o
    if t not in _KV_FIXED:
        raise ValueError(f"unknown GGUF KV value type {t}")
    return o + _KV_FIXED[t]


def _kv_u16(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return (
        struct.pack("<Q", len(kb)) + kb + struct.pack("<IH", _GGUF_TYPE_UINT16, value)
    )


def _kv_i32(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<Ii", _GGUF_TYPE_INT32, value)


def _tensor_nbytes(info: dict) -> int:
    tid = info["type_id"]
    if tid not in TYPES:
        raise ValueError(f"unsupported ggml type id {tid} for tensor {info['name']}")
    _, be, bb = TYPES[tid]
    n = 1
    for d in info["dims"]:
        n *= d
    if be > 1:
        if n % be != 0:
            raise ValueError(
                f"tensor {info['name']} elements {n} not divisible by block {be}"
            )
        return (n // be) * bb
    return n * bb


def _parse_layout(path: str):
    tensors, data_start = parse_gguf(path)
    with open(path, "rb") as f:
        buf = f.read(data_start)
    magic, ver, nt, nkv = struct.unpack_from("<IIQQ", buf, 0)
    if magic != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")

    o = 24
    kvs = []
    alignment = 32
    split_count = 1
    for _ in range(nkv):
        start = o
        key, o = _read_str(buf, o)
        vt = struct.unpack_from("<I", buf, o)[0]
        o += 4
        val_start = o
        if key == "general.alignment":
            alignment = struct.unpack_from("<I", buf, o)[0]
        elif key == "split.count":
            split_count = struct.unpack_from("<H", buf, o)[0]
        o = _skip_value(buf, o, vt)
        kvs.append((key, buf[start:o], vt, val_start))

    tinfos = []
    for _ in range(nt):
        name, o = _read_str(buf, o)
        nd = struct.unpack_from("<I", buf, o)[0]
        o += 4
        dims = struct.unpack_from("<" + "Q" * nd, buf, o)
        o += 8 * nd
        ty = struct.unpack_from("<I", buf, o)[0]
        o += 4
        toff = struct.unpack_from("<Q", buf, o)[0]
        o += 8
        info = {"name": name, "dims": dims, "type_id": ty, "offset": toff}
        info["nbytes"] = _tensor_nbytes(info)
        tinfos.append(info)

    if split_count > 1:
        raise ValueError(
            f"{path}: input already declares split.count={split_count}; merge shards before splitting"
        )
    return {
        "version": ver,
        "alignment": alignment,
        "kvs": kvs,
        "tensors": tinfos,
        "data_start": data_start,
    }


def _write_shard(
    out_path: str,
    src_path: str,
    src_data_start: int,
    version: int,
    kvs: list[bytes],
    tensors: list[dict],
    alignment: int,
) -> None:
    offsets = []
    cur = 0
    for info in tensors:
        offsets.append(cur)
        cur += _align_up(info["nbytes"], alignment)

    header = bytearray()
    header += struct.pack("<IIQQ", GGUF_MAGIC, version, len(tensors), len(kvs))
    for kv in kvs:
        header += kv
    for info, off in zip(tensors, offsets):
        nb = info["name"].encode("utf-8")
        header += struct.pack("<Q", len(nb)) + nb
        header += struct.pack("<I", len(info["dims"]))
        header += struct.pack("<" + "Q" * len(info["dims"]), *info["dims"])
        header += struct.pack("<IQ", info["type_id"], off)
    header += b"\x00" * (_align_up(len(header), alignment) - len(header))

    with open(src_path, "rb") as src, open(out_path, "wb") as out:
        out.write(header)
        for info in tensors:
            src.seek(src_data_start + info["offset"])
            remaining = info["nbytes"]
            while remaining > 0:
                chunk = src.read(min(remaining, 64 * 1024 * 1024))
                if not chunk:
                    raise IOError(f"unexpected EOF while copying {info['name']}")
                out.write(chunk)
                remaining -= len(chunk)
            pad = _align_up(info["nbytes"], alignment) - info["nbytes"]
            if pad:
                out.write(b"\x00" * pad)


def split_ple_from_gguf(
    src_path: str, shard1_path: str, shard2_path: str
) -> tuple[str, str]:
    """Split `src_path` into model shard (without PLE) and PLE-only shard.

    Returns (shard1_path, shard2_path).
    """
    layout = _parse_layout(src_path)
    tensors = layout["tensors"]
    ple = [t for t in tensors if t["name"] == PLE_TENSOR_NAME]
    if len(ple) != 1:
        raise ValueError(
            f"{src_path}: expected exactly one {PLE_TENSOR_NAME} tensor, found {len(ple)}"
        )
    rest = [t for t in tensors if t["name"] != PLE_TENSOR_NAME]
    total_tensors = len(tensors)

    base_kvs = [
        raw
        for (key, raw, _, _) in layout["kvs"]
        if key not in ("split.no", "split.count", "split.tensors.count")
    ]
    split_kv = [
        _kv_u16("split.no", 0),
        _kv_u16("split.count", 2),
        _kv_i32("split.tensors.count", total_tensors),
    ]
    _write_shard(
        shard1_path,
        src_path,
        layout["data_start"],
        layout["version"],
        base_kvs + split_kv,
        rest,
        layout["alignment"],
    )

    split_kv2 = [
        _kv_u16("split.no", 1),
        _kv_u16("split.count", 2),
        _kv_i32("split.tensors.count", total_tensors),
    ]
    _write_shard(
        shard2_path,
        src_path,
        layout["data_start"],
        layout["version"],
        split_kv2,
        ple,
        layout["alignment"],
    )
    return shard1_path, shard2_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--in", dest="inp", required=True, help="input single-file GGUF")
    ap.add_argument(
        "--out-prefix",
        default=None,
        help="output prefix; writes <prefix>-00001-of-00002.gguf and -00002-of-00002.gguf",
    )
    ap.add_argument(
        "--shard1",
        default=None,
        help="explicit main shard path (overrides --out-prefix)",
    )
    ap.add_argument(
        "--shard2",
        default=None,
        help="explicit PLE shard path (overrides --out-prefix)",
    )
    args = ap.parse_args()

    if args.shard1 and args.shard2:
        s1, s2 = args.shard1, args.shard2
    else:
        prefix = args.out_prefix or (
            args.inp[:-5] if args.inp.lower().endswith(".gguf") else args.inp
        )
        s1 = args.shard1 or f"{prefix}-00001-of-00002.gguf"
        s2 = args.shard2 or f"{prefix}-00002-of-00002.gguf"

    split_ple_from_gguf(args.inp, s1, s2)
    print(f"wrote {s1} ({os.path.getsize(s1) / 1e9:.2f} GB)")
    print(f"wrote {s2} ({os.path.getsize(s2) / 1e9:.2f} GB)")
    print(f"launch: llama-server -m {s1} --lazy-mode off -ngl 99 -fa on")


if __name__ == "__main__":
    main()
