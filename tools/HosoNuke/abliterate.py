#!/usr/bin/env python3
"""HosoNuke: remove a refusal direction from a GGUF model's residual writers.

Reads a direction (.npy or .npz), normalizes the selected layer's row to unit
norm, and projects it out of the residual-writing weight matrices in place in
a copy of the source GGUF. The GGUF header, metadata and all non-target tensor
bytes are preserved exactly.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys

import numpy as np
import gguf

F32 = 0
F16 = 1
BF16 = 30

TYPE_NAMES = {F32: "F32", F16: "F16", BF16: "BF16"}
ELEM_BYTES = {F32: 4, F16: 2, BF16: 2}

# Residual writers: W is stored (out=n_embd, in) in GGUF row order, so the
# refusal direction projects out of the output rows.
WRITER_SUFFIXES = (
    "attn_output.weight",
    "ffn_down_shexp.weight",
    "ssm_out.weight",
    "ffn_down_exps.weight",
    "ple_value.weight",
)
EMBED_NAME = "token_embd.weight"
SKIP_NAMES = frozenset({"per_layer_token_embd.weight", "output.weight"})
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
EMBED_CHUNK_ROWS = 8192


def type_name(type_id: int) -> str:
    if type_id in TYPE_NAMES:
        return TYPE_NAMES[type_id]
    try:
        return gguf.GGMLQuantizationType(type_id).name
    except Exception:
        return f"type_{type_id}"


def decode_tensor(raw: bytes, type_id: int) -> np.ndarray:
    """Decode BF16/F16/F32 bytes to float32 without going through gguf.quants."""
    if type_id == BF16:
        u = np.frombuffer(raw, dtype="<u2")
        return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if type_id == F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if type_id == F32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    raise ValueError(
        f"unsupported tensor type {type_name(type_id)} ({type_id}); only BF16, F16 and F32 are supported"
    )


def encode_tensor(arr: np.ndarray, type_id: int) -> bytes:
    """Encode float32 values to little-endian BF16/F16/F32 bytes (RNE)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if type_id == BF16:
        u = a.view(np.uint32).astype(np.uint32, copy=True)
        lsb = (u >> np.uint32(16)) & np.uint32(1)
        u = u + np.uint32(0x7FFF) + lsb
        return (u >> np.uint32(16)).astype("<u2").tobytes()
    if type_id == F16:
        return a.astype("<f2").tobytes()
    if type_id == F32:
        return a.astype("<f4", copy=False).tobytes()
    raise ValueError(
        f"unsupported tensor type {type_name(type_id)} ({type_id}); only BF16, F16 and F32 are supported"
    )


def load_direction_array(path: str) -> np.ndarray:
    """Load the raw refusal direction array (float64) from a .npy/.npz file."""
    if not os.path.isfile(path):
        raise ValueError(f"direction file not found: {path}")
    try:
        if path.lower().endswith(".npz"):
            with np.load(path, allow_pickle=False) as archive:
                arr = None
                for key in ("directions", "dirs", "refusal_dirs"):
                    if key in archive.files:
                        arr = archive[key]
                        break
                if arr is None:
                    if not archive.files:
                        raise ValueError("archive contains no arrays")
                    arr = archive[archive.files[0]]
                arr = np.asarray(arr, dtype=np.float64)
        else:
            arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"failed to load direction file {path}: {exc}") from exc
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"direction array must be 1D (n_embd,) or 2D (n_layers, n_embd), got shape {arr.shape}"
        )
    return arr


def validate_direction_vec(
    vec: np.ndarray, label: str = "direction vector"
) -> tuple[np.ndarray, float]:
    """Validate a 1D direction vector and return (vec, norm)."""
    if vec.size == 0:
        raise ValueError(f"{label} is empty")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label} contains NaN or Inf")
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{label} has invalid norm ({norm})")
    return vec, norm


def load_direction(path: str, layer: int) -> tuple[np.ndarray, float]:
    """Load the refusal direction for `layer`, returning (float64 vector, raw norm)."""
    arr = load_direction_array(path)
    if arr.ndim == 1:
        vec = arr
    else:
        if layer < 0 or layer >= arr.shape[0]:
            raise ValueError(
                f"layer {layer} out of range for direction file with {arr.shape[0]} layers (shape {arr.shape})"
            )
        vec = arr[layer]
    return validate_direction_vec(vec)


def read_gguf_info(path: str, arch_override: str | None) -> dict:
    """Parse GGUF metadata and tensor table with gguf-py, then release the mmap."""
    reader = None
    try:
        reader = gguf.GGUFReader(path, "r")
    except Exception as exc:
        raise ValueError(f"failed to read GGUF {path}: {exc}") from exc

    try:

        def field(key: str):
            f = reader.get_field(key)
            if f is None:
                return None
            try:
                v = f.contents()
            except Exception:
                return None
            if isinstance(v, np.generic):
                return v.item()
            return v

        def as_int(key: str):
            v = field(key)
            if v is None:
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        meta_arch = field("general.architecture")
        arch = arch_override or (str(meta_arch) if meta_arch is not None else None)
        block_count = nextn = embedding_length = None
        if arch:
            block_count = as_int(f"{arch}.block_count")
            nextn = as_int(f"{arch}.nextn_predict_layers")
            embedding_length = as_int(f"{arch}.embedding_length")
        if arch is None:
            prefixes = sorted(
                {
                    k[: -len(".block_count")]
                    for k in reader.fields
                    if k.endswith(".block_count")
                }
            )
            if len(prefixes) == 1:
                arch = prefixes[0]
                block_count = as_int(f"{arch}.block_count")
                nextn = as_int(f"{arch}.nextn_predict_layers")
                embedding_length = as_int(f"{arch}.embedding_length")

        tensors = []
        for t in reader.tensors:
            # gguf-py exposes raw GGUF dims (ne[0] first); reverse to numpy (out, in) order.
            raw_shape = [int(x) for x in np.asarray(t.shape).tolist()]
            tensors.append(
                {
                    "name": str(t.name),
                    "type_id": int(t.tensor_type),
                    "shape": tuple(reversed(raw_shape)),
                    "n_bytes": int(t.n_bytes),
                    "data_offset": int(t.data_offset),
                }
            )

        return {
            "arch": arch,
            "block_count": block_count,
            "nextn": max(0, int(nextn)) if nextn is not None else 0,
            "embedding_length": embedding_length,
            "tensors": tensors,
        }
    finally:
        reader = None
        gc.collect()


def classify_tensor(name: str, n_main: int | None) -> str:
    if name in SKIP_NAMES:
        return "skip_other"
    if name == EMBED_NAME:
        return "embedding"
    m = BLK_RE.match(name)
    if m:
        block = int(m.group(1))
        if n_main is not None and block >= n_main:
            return "skip_nextn"
        if m.group(2) in WRITER_SUFFIXES:
            return "writer"
        return "other"
    if name in WRITER_SUFFIXES:
        return "writer"
    return "other"


def select_targets(tensors: list[dict], n_embd: int, n_main: int | None):
    targets = []
    skipped = []
    nextn_skipped = 0
    excluded = 0
    for t in tensors:
        name = t["name"]
        kind = classify_tensor(name, n_main)
        if kind == "other":
            continue
        if kind == "skip_other":
            excluded += 1
            continue
        if kind == "skip_nextn":
            nextn_skipped += 1
            continue

        shape = t["shape"]
        if kind == "writer":
            if len(shape) == 2:
                ok = shape[0] == n_embd
                reason = f"shape {shape} does not match 2D writer (expected shape[0]=={n_embd})"
            elif len(shape) == 3:
                ok = shape[1] == n_embd
                reason = f"shape {shape} does not match 3D expert (expected shape[1]=={n_embd})"
            else:
                ok = False
                reason = f"shape {shape} is not a 2D or 3D writer"
        else:
            ok = len(shape) == 2 and shape[1] == n_embd
            reason = (
                f"shape {shape} does not match embedding (expected shape[1]=={n_embd})"
            )
        if not ok:
            skipped.append((name, reason))
            continue

        tid = t["type_id"]
        if tid not in ELEM_BYTES:
            raise ValueError(
                f"tensor {name} has quantized/unsupported type {type_name(tid)} ({tid}); "
                "only BF16, F16 and F32 are supported"
            )
        expected_bytes = math.prod(shape) * ELEM_BYTES[tid]
        if expected_bytes != t["n_bytes"]:
            raise ValueError(
                f"tensor {name} has {t['n_bytes']} bytes but shape {shape} as {type_name(tid)} "
                f"needs {expected_bytes}"
            )
        targets.append((t, kind))
    return targets, skipped, nextn_skipped, excluded


def project_writer(
    w: np.ndarray, r: np.ndarray, strength: float, preserve_norm: bool = False
) -> np.ndarray:
    """W' = W - strength * r (r^T W) for W of shape (n_embd, in)."""
    w64 = w.astype(np.float64)
    if preserve_norm:
        orig_norms = np.linalg.norm(w64, axis=1, keepdims=True)
    w64 -= strength * np.outer(r, r @ w64)
    if preserve_norm:
        new_norms = np.linalg.norm(w64, axis=1, keepdims=True)
        safe_new = np.where(new_norms > 0.0, new_norms, 1.0)
        scale = np.where(new_norms > 0.0, orig_norms / safe_new, 1.0)
        w64 *= scale
    return w64.astype(np.float32)


def project_embedding(chunk: np.ndarray, r: np.ndarray, strength: float) -> np.ndarray:
    """E' = E - strength * (E r) r^T for E of shape (rows, n_embd)."""
    e64 = chunk.astype(np.float64)
    e64 -= strength * np.outer(e64 @ r, r)
    return e64.astype(np.float32)


COPY_CHUNK = 16 * 1024 * 1024


def copy_range(fin, fout, start: int, length: int) -> None:
    """Copy [start, start + length) from the source to the current output position."""
    if length <= 0:
        return
    fin.seek(start)
    left = length
    while left > 0:
        chunk = fin.read(min(left, COPY_CHUNK))
        if not chunk:
            raise ValueError(
                f"short read at offset {start + length - left} (wanted {length} bytes)"
            )
        fout.write(chunk)
        left -= len(chunk)


def edit_tensor(
    fin,
    fout,
    t: dict,
    kind: str,
    r: np.ndarray,
    strength: float,
    preserve_norm: bool = False,
) -> int:
    """Read one target tensor from the source, write its patched bytes to the output; returns bytes written."""
    name = t["name"]
    shape = t["shape"]
    tid = t["type_id"]
    off = t["data_offset"]
    elem_bytes = ELEM_BYTES[tid]
    written = 0

    if kind == "embedding":
        rows, cols = shape
        row_bytes = cols * elem_bytes
        for start in range(0, rows, EMBED_CHUNK_ROWS):
            n = min(EMBED_CHUNK_ROWS, rows - start)
            pos = off + start * row_bytes
            size = n * row_bytes
            fin.seek(pos)
            raw = fin.read(size)
            if len(raw) != size:
                raise ValueError(
                    f"short read for {name} at offset {pos} (wanted {size} bytes, got {len(raw)})"
                )
            chunk = decode_tensor(raw, tid).reshape(n, cols)
            enc = encode_tensor(project_embedding(chunk, r, strength), tid)
            fout.write(enc)
            written += len(enc)
        return written

    if len(shape) == 3:
        n_exp, out_dim, in_dim = shape
        if n_exp <= 0 or t["n_bytes"] % n_exp:
            raise ValueError(
                f"tensor {name} shape {shape} cannot be split into {n_exp} experts over {t['n_bytes']} bytes"
            )
        expert_bytes = t["n_bytes"] // n_exp
        for e in range(n_exp):
            pos = off + e * expert_bytes
            fin.seek(pos)
            raw = fin.read(expert_bytes)
            if len(raw) != expert_bytes:
                raise ValueError(f"short read for {name} expert {e} at offset {pos}")
            w = decode_tensor(raw, tid).reshape(out_dim, in_dim)
            enc = encode_tensor(project_writer(w, r, strength, preserve_norm), tid)
            fout.write(enc)
            written += len(enc)
        return written

    out_dim, in_dim = shape
    fin.seek(off)
    raw = fin.read(t["n_bytes"])
    if len(raw) != t["n_bytes"]:
        raise ValueError(
            f"short read for {name} at offset {off} (wanted {t['n_bytes']} bytes, got {len(raw)})"
        )
    w = decode_tensor(raw, tid).reshape(out_dim, in_dim)
    enc = encode_tensor(project_writer(w, r, strength, preserve_norm), tid)
    fout.write(enc)
    return len(enc)


def run(args) -> int:
    if args.layer < 0:
        raise ValueError("--layer must be >= 0")
    if not math.isfinite(args.strength):
        raise ValueError("--strength must be finite")
    if not os.path.isfile(args.model):
        raise ValueError(f"model not found: {args.model}")

    dir_arr = load_direction_array(args.direction)
    per_layer = bool(getattr(args, "per_layer", False))
    preserve_norm = bool(getattr(args, "preserve_norm", False))
    info = read_gguf_info(args.model, args.arch)
    block_count = info["block_count"]
    nextn = info["nextn"]
    n_main = None if block_count is None else max(0, block_count - nextn)
    layer_dirs: dict[int, np.ndarray] | None = None
    if per_layer and dir_arr.ndim == 2:
        if n_main is not None and dir_arr.shape[0] < n_main:
            raise ValueError(
                f"--per-layer requires direction array with at least {n_main} rows, got {dir_arr.shape[0]}"
            )
        layer_dirs = {}
        n_use = n_main if n_main is not None else dir_arr.shape[0]
        for b in range(n_use):
            vb, nb = validate_direction_vec(dir_arr[b], f"direction row {b}")
            layer_dirs[b] = (vb / nb).astype(np.float64)
        vec, norm = validate_direction_vec(
            dir_arr[min(args.layer, dir_arr.shape[0] - 1)]
        )
    else:
        if per_layer and dir_arr.ndim != 2:
            print(
                "warning: --per-layer ignored for 1D direction array",
                file=sys.stderr,
                flush=True,
            )
        if dir_arr.ndim == 1:
            vec = dir_arr
        else:
            if args.layer < 0 or args.layer >= dir_arr.shape[0]:
                raise ValueError(
                    f"layer {args.layer} out of range for direction file with {dir_arr.shape[0]} layers (shape {dir_arr.shape})"
                )
            vec = dir_arr[args.layer]
        vec, norm = validate_direction_vec(vec)
    n_embd_dir = int(vec.shape[0])
    r = (vec / norm).astype(np.float64)

    if info["embedding_length"] is not None and info["embedding_length"] != n_embd_dir:
        raise ValueError(
            f"direction length {n_embd_dir} does not match model embedding_length "
            f"{info['embedding_length']} ({info['arch']})"
        )
    n_embd = n_embd_dir

    targets, skipped, nextn_skipped, excluded = select_targets(
        info["tensors"], n_embd, n_main
    )
    total_bytes = sum(t["n_bytes"] for t, _ in targets)

    print(f"model: {args.model}", flush=True)
    print(f"out: {args.out}" + (" (dry-run)" if args.dry_run else ""), flush=True)
    print(
        f"direction: {args.direction} layer={args.layer} norm={norm:.6g} strength={args.strength:g}",
        flush=True,
    )
    print(
        f"arch={info['arch']} block_count={block_count} nextn_predict_layers={nextn} "
        f"main_layers={n_main} embedding_length={n_embd}",
        flush=True,
    )
    print(
        f"targets: {len(targets)} tensors ({total_bytes} bytes); skipped {nextn_skipped} nextn/MTP tensors, "
        f"{excluded} excluded tensors, {len(skipped)} shape mismatches",
        flush=True,
    )
    for t, _ in targets:
        print(
            f"  {'would edit' if args.dry_run else 'target'} {t['name']} shape={list(t['shape'])} "
            f"type={type_name(t['type_id'])} bytes={t['n_bytes']}",
            flush=True,
        )
    for name, reason in skipped:
        print(f"  skip {name}: {reason}", flush=True)

    if args.dry_run:
        print(
            f"dry-run: would edit {len(targets)} tensors, {total_bytes} bytes; nothing written",
            flush=True,
        )
        marker = {
            "out": args.out,
            "layer": args.layer,
            "strength": args.strength,
            "direction_norm": norm,
            "tensors_edited": len(targets),
            "bytes_written": 0,
        }
        print("ABLITERATE_DONE " + json.dumps(marker), flush=True)
        return 0

    if not targets:
        raise ValueError(
            "no editable target tensors found (check --arch and the model's tensor names)"
        )
    if os.path.normcase(os.path.abspath(args.model)) == os.path.normcase(
        os.path.abspath(args.out)
    ):
        raise ValueError("--out must differ from --model")
    if os.path.exists(args.out) and not args.force:
        raise ValueError(
            f"output already exists: {args.out} (use --force to overwrite)"
        )

    targets.sort(key=lambda item: item[0]["data_offset"])
    total_size = os.path.getsize(args.model)
    for i in range(1, len(targets)):
        prev = targets[i - 1][0]
        if prev["data_offset"] + prev["n_bytes"] > targets[i][0]["data_offset"]:
            raise ValueError(
                f"target tensors {prev['name']} and {targets[i][0]['name']} overlap"
            )

    print(f"writing {args.model} -> {args.out} in one pass", flush=True)
    bytes_written = 0
    edited = 0
    try:
        with open(args.model, "rb") as fin, open(args.out, "wb") as fout:
            pos = 0
            for idx, (t, kind) in enumerate(targets, 1):
                off = t["data_offset"]
                copy_range(fin, fout, pos, off - pos)
                print(
                    f"editing [{idx}/{len(targets)}] {t['name']} shape={list(t['shape'])} type={type_name(t['type_id'])}",
                    flush=True,
                )
                r_use = r
                if layer_dirs is not None:
                    m_blk = BLK_RE.match(t["name"])
                    if m_blk and int(m_blk.group(1)) in layer_dirs:
                        r_use = layer_dirs[int(m_blk.group(1))]
                bytes_written += edit_tensor(
                    fin, fout, t, kind, r_use, args.strength, preserve_norm
                )
                edited += 1
                pos = off + t["n_bytes"]
            copy_range(fin, fout, pos, total_size - pos)
            fout.flush()
    except BaseException:
        try:
            os.remove(args.out)
        except OSError:
            pass
        raise

    print(
        f"edited {edited} tensors, wrote {bytes_written} bytes to {args.out}",
        flush=True,
    )
    marker = {
        "out": args.out,
        "layer": args.layer,
        "strength": args.strength,
        "direction_norm": norm,
        "tensors_edited": edited,
        "bytes_written": bytes_written,
    }
    print("ABLITERATE_DONE " + json.dumps(marker), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="HosoNuke: remove a refusal direction from a GGUF model's residual writers"
    )
    ap.add_argument(
        "--model", required=True, help="source GGUF (BF16/F16/F32 target tensors)"
    )
    ap.add_argument("--out", required=True, help="output GGUF path")
    ap.add_argument("--direction", required=True, help="direction .npy/.npz file")
    ap.add_argument(
        "--layer",
        type=int,
        default=16,
        help="residual layer for the refusal direction (default 16)",
    )
    ap.add_argument(
        "--strength",
        type=float,
        default=1.5,
        help="abliteration strength multiplier (default 1.5)",
    )
    ap.add_argument(
        "--arch",
        default=None,
        help="architecture metadata key (default: general.architecture)",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="list targets and counts without writing"
    )
    ap.add_argument(
        "--force", action="store_true", help="overwrite an existing --out file"
    )
    ap.add_argument(
        "--preserve-norm",
        action="store_true",
        help="rescale each output row of projected writers back to its original L2 norm",
    )
    ap.add_argument(
        "--per-layer",
        action="store_true",
        help="apply arr[block] per layer when direction file is 2D with >= n_main rows",
    )
    args = ap.parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
