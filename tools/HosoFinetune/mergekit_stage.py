#!/usr/bin/env python3
"""Optional MergeKit stage: DARE-TIES / TIES / SLERP / linear merge of base + fine-tune.

MergeKit (https://github.com/arcee-ai/mergekit) merges Hugging Face safetensors
checkpoints before GGUF conversion, abliteration, and quantization. For a
single fine-tune derived from a base model, `dare_ties` (the default) combines
task-vector sparsification with sign consensus to recover base reasoning while
retaining fine-tune gains.

For local safetensors checkpoints, the default streaming backend (`--engine
native`) merges tensor-by-tensor straight from disk with peak RAM bounded to a
single tensor, preserves exact dtypes (including integer PLE metadata tensors),
and copies base-only weights (such as vision towers missing from a text-only FT
export). Use `--engine mergekit` to invoke `mergekit-yaml` directly.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

MERGEKIT_URL = "https://github.com/arcee-ai/mergekit"
DEFAULT_METHOD = "dare_ties"
DEFAULT_WEIGHT = 0.5
DEFAULT_DENSITY = 0.5
DEFAULT_DTYPE = "bfloat16"
DEFAULT_ENGINE = "auto"
SUPPORTED_METHODS = (
    "dare_ties",
    "dare_linear",
    "ties",
    "della",
    "della_linear",
    "slerp",
    "linear",
    "task_arithmetic",
)
DENSITY_METHODS = {"dare_ties", "dare_linear", "ties", "della", "della_linear"}
SUPPORTED_ENGINES = ("auto", "native", "mergekit")
FLOAT_SAFETENSORS_DTYPES = {"F32", "F16", "BF16", "F64"}
COPY_IGNORE_NAMES = {
    "model.safetensors",
    "model.safetensors.index.json",
    "mergekit-params.json",
}
_SAFETENSORS_HEADER_ALIGN = 8


class MergekitError(RuntimeError):
    pass


def checkpoint_is_ready(save_dir: Path) -> bool:
    """Return True when save_dir holds a complete-looking HF checkpoint."""
    save_dir = Path(save_dir)
    if not (save_dir / "config.json").is_file():
        return False
    index_path = save_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        shards = sorted(set((index.get("weight_map") or {}).values()))
        return bool(shards) and all((save_dir / shard).is_file() for shard in shards)
    return any(save_dir.glob("*.safetensors"))


def resolve_mergekit_command(binary=None) -> list[str]:
    """Return the argv prefix to invoke mergekit-yaml."""
    if binary:
        return [str(binary)] if isinstance(binary, str) else [str(x) for x in binary]
    found = shutil.which("mergekit-yaml")
    if found:
        return [found]
    if importlib.util.find_spec("mergekit") is not None:
        return [sys.executable, "-m", "mergekit.scripts.run_yaml"]
    raise MergekitError(
        "MergeKit is not installed. Install it with `pip install -U mergekit` "
        "(or `uv pip install mergekit`), or pass --mergekit-bin. "
        f"See {MERGEKIT_URL}"
    )


def _yaml_scalar(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _validate_args(
    *,
    method: str,
    weight: float,
    density: float,
    dtype: str,
    epsilon: float | None,
) -> None:
    if method not in SUPPORTED_METHODS:
        raise MergekitError(
            f"method must be one of {SUPPORTED_METHODS}, got {method!r}"
        )
    if not (0.0 <= weight <= 1.0):
        raise MergekitError(f"--weight must be between 0.0 and 1.0, got {weight}")
    if method in DENSITY_METHODS and not (0.0 < density <= 1.0):
        raise MergekitError(f"--density must be in (0.0, 1.0], got {density}")
    if epsilon is not None and not (0.0 < epsilon <= 1.0):
        raise MergekitError(f"--epsilon must be in (0.0, 1.0], got {epsilon}")
    if not dtype or not str(dtype).strip():
        raise MergekitError("--dtype must not be empty")


def _parse_shard_size_bytes(spec: str | int) -> int:
    if isinstance(spec, int):
        return max(1, spec)
    raw = str(spec).strip().upper()
    if not raw:
        return 5 * 1000 * 1000 * 1000
    multipliers = {
        "K": 1000,
        "KB": 1000,
        "M": 1000**2,
        "MB": 1000**2,
        "G": 1000**3,
        "GB": 1000**3,
        "B": 1000**3,
    }
    for suffix in ("KB", "MB", "GB", "K", "M", "G", "B"):
        if raw.endswith(suffix):
            num = raw[: -len(suffix)].strip()
            return max(1, int(float(num) * multipliers[suffix]))
    return max(1, int(raw))


def build_config(
    base_model: str,
    ft_model: str,
    *,
    method: str = DEFAULT_METHOD,
    weight: float = DEFAULT_WEIGHT,
    density: float = DEFAULT_DENSITY,
    dtype: str = DEFAULT_DTYPE,
    normalize: bool = True,
    int8_mask: bool = True,
    epsilon: float | None = None,
    tokenizer_source: str = "base",
) -> str:
    """Build a MergeKit YAML configuration for merging base_model and ft_model."""
    _validate_args(
        method=method,
        weight=weight,
        density=density,
        dtype=dtype,
        epsilon=epsilon,
    )
    if tokenizer_source not in ("base", "union", "ft"):
        raise MergekitError(
            f"tokenizer_source must be 'base', 'union', or 'ft', got {tokenizer_source!r}"
        )

    lines: list[str] = []
    if method == "slerp":
        lines.extend(
            [
                "slices:",
                "  - sources:",
                f"      - model: {_yaml_scalar(base_model)}",
                "      - model: " + _yaml_scalar(ft_model),
                "merge_method: slerp",
                f"base_model: {_yaml_scalar(base_model)}",
                "parameters:",
                f"  t: {weight:.6g}",
            ]
        )
    elif method == "linear":
        lines.extend(
            [
                "models:",
                f"  - model: {_yaml_scalar(base_model)}",
                "    parameters:",
                f"      weight: {1.0 - weight:.6g}",
                f"  - model: {_yaml_scalar(ft_model)}",
                "    parameters:",
                f"      weight: {weight:.6g}",
                "merge_method: linear",
            ]
        )
    else:
        lines.extend(
            [
                "models:",
                f"  - model: {_yaml_scalar(ft_model)}",
                "    parameters:",
                f"      weight: {weight:.6g}",
            ]
        )
        if method in DENSITY_METHODS:
            lines.append(f"      density: {density:.6g}")
        if method in ("della", "della_linear") and epsilon is not None:
            lines.append(f"      epsilon: {epsilon:.6g}")
        lines.extend(
            [
                f"merge_method: {method}",
                f"base_model: {_yaml_scalar(base_model)}",
                "parameters:",
            ]
        )
        if method in ("dare_ties", "ties", "della", "task_arithmetic"):
            lines.append(f"  normalize: {'true' if normalize else 'false'}")
        if method in ("dare_ties", "ties", "della"):
            lines.append(f"  int8_mask: {'true' if int8_mask else 'false'}")
        elif not normalize:
            lines.append("  normalize: false")
        if lines[-1] == "parameters:":
            lines.pop()

    lines.append(f"dtype: {_yaml_scalar(dtype)}")
    if tokenizer_source in ("base", "union"):
        lines.extend(
            [
                "tokenizer:",
                f"  source: {tokenizer_source}",
            ]
        )
    elif tokenizer_source == "ft":
        lines.extend(
            [
                "tokenizer:",
                f"  source: {_yaml_scalar(ft_model)}",
            ]
        )
    return "\n".join(lines) + "\n"


def _load_checkpoint_index(
    model_dir: Path,
) -> tuple[dict[str, str], dict[str, tuple[Path, int, dict]]]:
    """Return (weight_map, shard_info) for a local safetensors directory."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(data.get("weight_map") or {})
        shards = sorted(set(weight_map.values()))
    else:
        single = model_dir / "model.safetensors"
        if not single.is_file():
            found = sorted(p.name for p in model_dir.glob("*.safetensors"))
            if not found:
                raise MergekitError(f"no safetensors files found in {model_dir}")
            shards = found
        else:
            shards = ["model.safetensors"]
        weight_map = {}

    shard_info: dict[str, tuple[Path, int, dict]] = {}
    for shard in shards:
        path = model_dir / shard
        if not path.is_file():
            raise MergekitError(f"missing safetensors shard: {path}")
        with path.open("rb") as fh:
            hdr_len_bytes = fh.read(8)
            if len(hdr_len_bytes) != 8:
                raise MergekitError(f"truncated safetensors header in {path}")
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        shard_info[shard] = (path, 8 + hdr_len, hdr)
        if not index_path.is_file():
            for key in hdr:
                if key != "__metadata__":
                    weight_map[key] = shard
    return weight_map, shard_info


def _read_tensor_raw(
    shard_info: dict[str, tuple[Path, int, dict]],
    weight_map: dict[str, str],
    key: str,
) -> tuple[str, list[int], bytes]:
    shard = weight_map[key]
    path, data_start, hdr = shard_info[shard]
    meta = hdr[key]
    start, end = meta["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_start + start)
        raw = fh.read(end - start)
    if len(raw) != (end - start):
        raise MergekitError(f"short read for tensor {key!r} from {path}")
    return meta["dtype"], list(meta["shape"]), raw


def _write_safetensors_shard(
    path: Path, tensors: list[tuple[str, str, list[int], bytes]]
) -> int:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, dtype, shape, raw in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % _SAFETENSORS_HEADER_ALIGN
    if pad:
        hdr_bytes += b" " * pad
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for _, _, _, raw in tensors:
            fh.write(raw)
    tmp_path.replace(path)
    return offset


def _bytes_to_f32(raw: bytes, dtype: str):
    import numpy as np

    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype=np.float64).astype(np.float32)
    raise MergekitError(f"unsupported float safetensors dtype: {dtype!r}")


def _f32_to_bytes(arr, dtype: str) -> bytes:
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    if dtype == "BF16":
        # Round-to-nearest-even matching PyTorch float32 -> bfloat16 conversion.
        u32 = arr.view(np.uint32)
        lsb = (u32 >> 16) & 1
        rounded = u32 + (0x7FFF + lsb)
        return (rounded >> 16).astype(np.uint16).tobytes()
    if dtype == "F16":
        return arr.astype(np.float16).tobytes()
    if dtype == "F32":
        return arr.tobytes()
    if dtype == "F64":
        return arr.astype(np.float64).tobytes()
    raise MergekitError(f"unsupported float safetensors dtype: {dtype!r}")


def _tensor_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _sparsify_delta_np(
    delta,
    *,
    method: str,
    density: float,
    epsilon: float | None,
    seed: int,
):
    import numpy as np

    if density >= 1.0 or delta.size == 0:
        return delta
    if method == "task_arithmetic":
        return delta
    if method in ("dare_ties", "dare_linear"):
        rng = np.random.default_rng(seed)
        mask = rng.random(delta.shape, dtype=np.float32) < density
        return delta * mask
    if method == "ties":
        k = max(1, int(density * delta.size))
        if k >= delta.size:
            return delta
        abs_d = np.abs(delta)
        thresh = np.partition(abs_d, abs_d.size - k)[abs_d.size - k]
        # Keep elements strictly above threshold, then fill ties up to k.
        mask = abs_d > thresh
        need = k - int(mask.sum())
        if need > 0:
            eq_idx = np.flatnonzero(abs_d == thresh)[:need]
            mask[eq_idx] = True
        return np.where(mask, delta, np.float32(0.0))
    if method in ("della", "della_linear"):
        eps = 0.15 if epsilon is None else float(epsilon)
        if density + eps >= 1.0 or density - eps <= 0.0:
            raise MergekitError(
                "epsilon must satisfy 0 < density - epsilon and density + epsilon < 1"
            )
        abs_d = np.abs(delta)
        order = np.argsort(abs_d, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float32)
        ranks[order] = np.arange(delta.size, dtype=np.float32)
        denom = max(1.0, float(delta.size - 1))
        probs = (density - eps) + (ranks / denom) * (2.0 * eps)
        rng = np.random.default_rng(seed)
        mask = rng.random(delta.shape, dtype=np.float32) < probs
        return delta * mask
    raise MergekitError(f"unsupported sparsification method: {method!r}")


def _merge_tensor_chunk_np(
    base_arr,
    ft_arr,
    *,
    method: str,
    weight: float,
    density: float,
    epsilon: float | None,
    seed: int,
):
    import numpy as np

    if weight <= 0.0:
        return base_arr
    if weight >= 1.0 and method in ("linear", "slerp"):
        return ft_arr

    if method == "linear":
        return ((1.0 - weight) * base_arr + weight * ft_arr).astype(
            np.float32, copy=False
        )

    if method == "slerp":
        n0 = float(np.linalg.norm(base_arr))
        n1 = float(np.linalg.norm(ft_arr))
        if n0 < 1e-8 or n1 < 1e-8:
            return ((1.0 - weight) * base_arr + weight * ft_arr).astype(
                np.float32, copy=False
            )
        dot = float(np.clip(np.dot(base_arr / n0, ft_arr / n1), -1.0, 1.0))
        if abs(dot) > 0.9995:
            return ((1.0 - weight) * base_arr + weight * ft_arr).astype(
                np.float32, copy=False
            )
        theta_0 = math.acos(dot)
        sin_t0 = math.sin(theta_0)
        theta_t = theta_0 * weight
        s0 = math.sin(theta_0 - theta_t) / sin_t0
        s1 = math.sin(theta_t) / sin_t0
        unit = s0 * (base_arr / n0) + s1 * (ft_arr / n1)
        return (unit * ((1.0 - weight) * n0 + weight * n1)).astype(
            np.float32, copy=False
        )

    # Single-FT delta merge against base_model: delta = ft - base.
    # For both normalized and unnormalized single-model merges, MergeKit scales
    # the sparsified delta by weight (or 1.0 when normalize=true on consensus).
    # We apply `weight` consistently so --merge-weight smoothly interpolates
    # between base (0.0) and sparsified FT (1.0).
    delta = ft_arr - base_arr
    delta = _sparsify_delta_np(
        delta, method=method, density=density, epsilon=epsilon, seed=seed
    )
    return (base_arr + np.float32(weight) * delta).astype(np.float32, copy=False)


def _copy_metadata_files(
    base_dir: Path,
    ft_dir: Path,
    out_dir: Path,
    *,
    tokenizer_source: str,
    copy_tokenizer: bool,
) -> None:
    tok_prefixes = (
        "tokenizer",
        "vocab",
        "merges",
        "special_tokens",
        "added_tokens",
        "chat_template",
        "preprocessor",
        "video_preprocessor",
    )
    for src in base_dir.iterdir():
        if src.is_dir():
            if copy_tokenizer and src.name == "tokenizer-compat":
                shutil.copytree(src, out_dir / src.name, dirs_exist_ok=True)
            continue
        if not src.is_file():
            continue
        if src.name in COPY_IGNORE_NAMES or src.name.endswith(".safetensors"):
            continue
        if not copy_tokenizer and src.name.lower().startswith(tok_prefixes):
            continue
        shutil.copy2(src, out_dir / src.name)
    if copy_tokenizer and tokenizer_source == "ft":
        for src in ft_dir.iterdir():
            if src.is_dir():
                if src.name == "tokenizer-compat":
                    shutil.copytree(src, out_dir / src.name, dirs_exist_ok=True)
                continue
            if not src.is_file():
                continue
            if src.name.lower().startswith(tok_prefixes):
                shutil.copy2(src, out_dir / src.name)


def _run_native_merge(
    base_dir: Path,
    ft_dir: Path,
    out_dir: Path,
    *,
    method: str,
    weight: float,
    density: float,
    epsilon: float | None,
    tokenizer_source: str,
    copy_tokenizer: bool,
    out_shard_size: str,
    seed: int = 0,
    log_fh=None,
) -> dict:
    """Stream-merge two local safetensors checkpoints tensor by tensor with bounded RAM."""

    def _log(msg: str) -> None:
        print(msg, flush=True)
        if log_fh is not None:
            log_fh.write(msg + "\n")
            log_fh.flush()

    max_shard_bytes = _parse_shard_size_bytes(out_shard_size)
    base_wm, base_shards = _load_checkpoint_index(base_dir)
    ft_wm, ft_shards = _load_checkpoint_index(ft_dir)

    all_keys = sorted(base_wm.keys())
    extra_ft_keys = sorted(k for k in ft_wm if k not in base_wm)
    if extra_ft_keys:
        raise MergekitError(
            f"fine-tune contains {len(extra_ft_keys)} tensors missing from base (first: {extra_ft_keys[0]})"
        )

    # Clear stale partial shards before writing a fresh checkpoint.
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.safetensors"):
        stale.unlink()
    stale_idx = out_dir / "model.safetensors.index.json"
    if stale_idx.exists():
        stale_idx.unlink()

    current_shard: list[tuple[str, str, list[int], bytes]] = []
    current_bytes = 0
    shard_files: list[str] = []
    out_weight_map: dict[str, str] = {}
    total_bytes = 0
    merged_count = 0
    copied_identical = 0
    copied_base_only = 0
    copied_nonfloat = 0

    def _flush() -> None:
        nonlocal current_shard, current_bytes, total_bytes
        if not current_shard:
            return
        idx = len(shard_files) + 1
        tmp_name = f"model-{idx}.safetensors"
        tmp_path = out_dir / tmp_name
        written = _write_safetensors_shard(tmp_path, current_shard)
        shard_files.append(tmp_name)
        for name, _, _, _ in current_shard:
            out_weight_map[name] = tmp_name
        total_bytes += written
        current_shard = []
        current_bytes = 0

    total_keys = len(all_keys)
    chunk_elems = 32 * 1024 * 1024  # 32M elements (~128 MiB float32 working slice)
    started = time.monotonic()

    for i, key in enumerate(all_keys, 1):
        b_dtype, b_shape, b_raw = _read_tensor_raw(base_shards, base_wm, key)
        if key not in ft_wm:
            out_raw = b_raw
            copied_base_only += 1
        else:
            f_dtype, f_shape, f_raw = _read_tensor_raw(ft_shards, ft_wm, key)
            if f_shape != b_shape:
                raise MergekitError(
                    f"shape mismatch for {key!r}: base={b_shape} ft={f_shape}"
                )
            if b_raw == f_raw and b_dtype == f_dtype:
                out_raw = b_raw
                copied_identical += 1
            elif (
                b_dtype not in FLOAT_SAFETENSORS_DTYPES
                or f_dtype not in FLOAT_SAFETENSORS_DTYPES
            ):
                out_raw = b_raw
                copied_nonfloat += 1
            else:
                if method == "slerp":
                    b_arr = _bytes_to_f32(b_raw, b_dtype)
                    f_arr = _bytes_to_f32(f_raw, f_dtype)
                    merged = _merge_tensor_chunk_np(
                        b_arr,
                        f_arr,
                        method=method,
                        weight=weight,
                        density=density,
                        epsilon=epsilon,
                        seed=_tensor_seed(seed, key),
                    )
                    out_raw = _f32_to_bytes(merged, b_dtype)
                    del b_arr, f_arr, merged
                else:
                    # Process large MoE/embedding tensors in bounded float32 chunks.
                    elem_bytes_b = (
                        len(b_raw) // max(1, math.prod(b_shape))
                        if b_shape
                        else len(b_raw)
                    )
                    elem_bytes_f = (
                        len(f_raw) // max(1, math.prod(f_shape))
                        if f_shape
                        else len(f_raw)
                    )
                    n_elems = math.prod(b_shape) if b_shape else 1
                    if n_elems <= chunk_elems or elem_bytes_b == 0 or elem_bytes_f == 0:
                        b_arr = _bytes_to_f32(b_raw, b_dtype)
                        f_arr = _bytes_to_f32(f_raw, f_dtype)
                        merged = _merge_tensor_chunk_np(
                            b_arr,
                            f_arr,
                            method=method,
                            weight=weight,
                            density=density,
                            epsilon=epsilon,
                            seed=_tensor_seed(seed, key),
                        )
                        out_raw = _f32_to_bytes(merged, b_dtype)
                        del b_arr, f_arr, merged
                    else:
                        chunks = bytearray()
                        t_seed = _tensor_seed(seed, key)
                        for c_idx, pos in enumerate(range(0, n_elems, chunk_elems)):
                            end_pos = min(n_elems, pos + chunk_elems)
                            b_slice = b_raw[pos * elem_bytes_b : end_pos * elem_bytes_b]
                            f_slice = f_raw[pos * elem_bytes_f : end_pos * elem_bytes_f]
                            b_arr = _bytes_to_f32(b_slice, b_dtype)
                            f_arr = _bytes_to_f32(f_slice, f_dtype)
                            merged = _merge_tensor_chunk_np(
                                b_arr,
                                f_arr,
                                method=method,
                                weight=weight,
                                density=density,
                                epsilon=epsilon,
                                seed=t_seed + c_idx,
                            )
                            chunks.extend(_f32_to_bytes(merged, b_dtype))
                            del b_arr, f_arr, merged
                        out_raw = bytes(chunks)
                merged_count += 1
            del f_raw
        del b_raw

        if current_shard and current_bytes + len(out_raw) > max_shard_bytes:
            _flush()
        current_shard.append((key, b_dtype, b_shape, out_raw))
        current_bytes += len(out_raw)
        if i % 100 == 0 or i == total_keys:
            elapsed = time.monotonic() - started
            _log(
                f"merge [{i}/{total_keys}] merged={merged_count} "
                f"identical={copied_identical} base_only={copied_base_only} "
                f"shards={len(shard_files)} elapsed={elapsed:.1f}s"
            )

    _flush()

    total_shards = len(shard_files)
    name_remap: dict[str, str] = {}
    if total_shards == 1:
        name_remap[shard_files[0]] = "model.safetensors"
    else:
        for idx, old_name in enumerate(shard_files, 1):
            name_remap[old_name] = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
    for old_name, new_name in name_remap.items():
        (out_dir / old_name).replace(out_dir / new_name)
    if total_shards > 1:
        remapped = {k: name_remap[v] for k, v in out_weight_map.items()}
        index_payload = {
            "metadata": {
                "total_size": total_bytes,
                "merge_engine": "native-streaming",
                "merge_method": method,
            },
            "weight_map": remapped,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2),
            encoding="utf-8",
        )

    _copy_metadata_files(
        base_dir,
        ft_dir,
        out_dir,
        tokenizer_source=tokenizer_source,
        copy_tokenizer=copy_tokenizer,
    )
    return {
        "tensors_total": total_keys,
        "tensors_merged": merged_count,
        "tensors_identical": copied_identical,
        "tensors_base_only": copied_base_only,
        "tensors_nonfloat_copied": copied_nonfloat,
        "shards": total_shards,
        "total_bytes": total_bytes,
    }


def _select_engine(engine: str, base_model: str, ft_model: str, binary) -> str:
    if engine not in SUPPORTED_ENGINES:
        raise MergekitError(
            f"--engine must be one of {SUPPORTED_ENGINES}, got {engine!r}"
        )
    if binary is not None and engine == "auto":
        return "mergekit"
    if engine == "auto":
        b_path = Path(base_model)
        f_path = Path(ft_model)
        if (
            b_path.is_dir()
            and f_path.is_dir()
            and checkpoint_is_ready(b_path)
            and checkpoint_is_ready(f_path)
        ):
            return "native"
        return "mergekit"
    return engine


def run_mergekit(
    base_model: str,
    ft_model: str,
    out_dir: Path | str,
    *,
    method: str = DEFAULT_METHOD,
    weight: float = DEFAULT_WEIGHT,
    density: float = DEFAULT_DENSITY,
    dtype: str = DEFAULT_DTYPE,
    normalize: bool = True,
    int8_mask: bool = True,
    epsilon: float | None = None,
    tokenizer_source: str = "base",
    force: bool = False,
    dry_run: bool = False,
    binary=None,
    engine: str = DEFAULT_ENGINE,
    config_path: Path | str | None = None,
    copy_tokenizer: bool = True,
    lazy_unpickle: bool = True,
    low_cpu_memory: bool = True,
    out_shard_size: str = "5B",
    allow_crimes: bool = False,
    extra_args: list[str] | None = None,
    timeout: float | None = None,
    seed: int = 0,
) -> dict:
    """Write a MergeKit YAML config and execute either native streaming merge or mergekit-yaml."""
    out_dir = Path(out_dir).resolve()
    base_val = (
        str(Path(base_model).resolve())
        if Path(base_model).exists()
        else str(base_model)
    )
    ft_val = str(Path(ft_model).resolve()) if Path(ft_model).exists() else str(ft_model)
    config_file = (
        Path(config_path).resolve()
        if config_path
        else out_dir.parent / f"{out_dir.name}.mergekit.yaml"
    )
    params_file = out_dir / "mergekit-params.json"
    log_path = out_dir.parent / f"{out_dir.name}.mergekit.log"

    chosen_engine = _select_engine(engine, base_val, ft_val, binary)
    config_text = build_config(
        base_val,
        ft_val,
        method=method,
        weight=weight,
        density=density,
        dtype=dtype,
        normalize=normalize,
        int8_mask=int8_mask,
        epsilon=epsilon,
        tokenizer_source=tokenizer_source,
    )
    want_params = {
        "engine": chosen_engine,
        "base_model": base_val,
        "ft_model": ft_val,
        "method": method,
        "weight": float(weight),
        "density": float(density),
        "dtype": dtype,
        "normalize": bool(normalize),
        "int8_mask": bool(int8_mask),
        "epsilon": epsilon,
        "tokenizer_source": tokenizer_source,
        "copy_tokenizer": bool(copy_tokenizer),
        "lazy_unpickle": bool(lazy_unpickle),
        "low_cpu_memory": bool(low_cpu_memory),
        "out_shard_size": str(out_shard_size),
        "allow_crimes": bool(allow_crimes),
        "seed": int(seed),
    }

    cli_flags: list[str] = []
    if copy_tokenizer:
        cli_flags.append("--copy-tokenizer")
    if lazy_unpickle:
        cli_flags.append("--lazy-unpickle")
    if low_cpu_memory:
        cli_flags.append("--low-cpu-memory")
    if out_shard_size:
        cli_flags.extend(["--out-shard-size", str(out_shard_size)])
    if allow_crimes:
        cli_flags.append("--allow-crimes")
    if extra_args:
        cli_flags.extend(str(a) for a in extra_args)

    result: dict = {
        "stage": "mergekit",
        "source_url": MERGEKIT_URL,
        "engine": chosen_engine,
        "base_model": base_val,
        "ft_model": ft_val,
        "out_dir": str(out_dir),
        "config": str(config_file),
        "log": str(log_path),
        "method": method,
        "weight": float(weight),
        "density": float(density),
        "dtype": dtype,
        "reuse": False,
        "dry_run": bool(dry_run),
        "status": "planned",
        "returncode": None,
    }

    if not force and checkpoint_is_ready(out_dir) and params_file.is_file():
        try:
            cur_params = json.loads(params_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cur_params = None
        if cur_params == want_params:
            print(f"reusing existing MergeKit checkpoint: {out_dir}", flush=True)
            result.update({"reuse": True, "status": "reused", "returncode": 0})
            return result

    if chosen_engine == "native":
        result["command"] = [
            "native-streaming",
            f"--base={base_val}",
            f"--ft={ft_val}",
            f"--out={out_dir}",
            f"--method={method}",
            f"--weight={weight}",
            f"--density={density}",
        ]
        if dry_run:
            print(f"dry-run: would write {config_file}", flush=True)
            print(f"dry-run: {' '.join(result['command'])}", flush=True)
            result["config_text"] = config_text
            return result

        config_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.write_text(config_text, encoding="utf-8")
        started = time.monotonic()
        with log_path.open("a", encoding="utf-8", errors="replace") as log_fh:
            log_fh.write(
                f"\n=== mergekit stage (native-streaming) {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
            )
            log_fh.write(f"base: {base_val}\nft: {ft_val}\nout: {out_dir}\n")
            log_fh.write(
                f"method={method} weight={weight} density={density} seed={seed}\n"
            )
            log_fh.flush()
            stats = _run_native_merge(
                Path(base_val),
                Path(ft_val),
                out_dir,
                method=method,
                weight=weight,
                density=density,
                epsilon=epsilon,
                tokenizer_source=tokenizer_source,
                copy_tokenizer=copy_tokenizer,
                out_shard_size=out_shard_size,
                seed=seed,
                log_fh=log_fh,
            )
        result["duration_s"] = round(time.monotonic() - started, 3)
        result["returncode"] = 0
        result["stats"] = stats
        params_file.write_text(
            json.dumps(want_params, indent=2, sort_keys=True), encoding="utf-8"
        )
        result["status"] = "ok"
        print(
            f"MergeKit checkpoint saved: {out_dir} "
            f"(engine=native, method={method}, weight={weight}, density={density}, "
            f"merged={stats['tensors_merged']}, identical={stats['tensors_identical']}, "
            f"base_only={stats['tensors_base_only']})",
            flush=True,
        )
        return result

    command = resolve_mergekit_command(binary)
    full_cmd = [*command, str(config_file), str(out_dir), *cli_flags]
    result["command"] = full_cmd

    if dry_run:
        print(f"dry-run: would write {config_file}", flush=True)
        print(f"dry-run: {' '.join(full_cmd)}", flush=True)
        result["config_text"] = config_text
        return result

    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(config_text, encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    with log_path.open("a", encoding="utf-8", errors="replace") as log_fh:
        log_fh.write(f"\n=== mergekit stage {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_fh.write(f"command: {' '.join(full_cmd)}\n")
        log_fh.flush()
        try:
            proc = subprocess.run(
                full_cmd,
                cwd=str(out_dir.parent),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            result.update(
                {
                    "status": "timeout",
                    "returncode": None,
                    "duration_s": round(time.monotonic() - started, 3),
                    "error": f"timeout after {timeout}s",
                }
            )
            raise MergekitError(
                f"MergeKit timed out after {timeout}s; see {log_path}"
            ) from None
        except OSError as exc:
            result.update({"status": "error", "returncode": None, "error": str(exc)})
            raise MergekitError(
                f"cannot run MergeKit ({' '.join(command)}): {exc}"
            ) from exc

    duration = round(time.monotonic() - started, 3)
    result["duration_s"] = duration
    result["returncode"] = rc
    if rc != 0:
        tail = ""
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[
                -1500:
            ].strip()
        except OSError:
            pass
        result["status"] = "error"
        result["error"] = f"exit {rc}"
        raise MergekitError(f"MergeKit failed (rc={rc}); see {log_path}: {tail}")
    if not checkpoint_is_ready(out_dir):
        result["status"] = "error"
        result["error"] = "no saved Hugging Face checkpoint found"
        raise MergekitError(
            f"MergeKit finished but no saved Hugging Face checkpoint was found in {out_dir}"
        )

    params_file.write_text(
        json.dumps(want_params, indent=2, sort_keys=True), encoding="utf-8"
    )
    result.update({"status": "ok"})
    print(
        f"MergeKit checkpoint saved: {out_dir} (method={method}, weight={weight}, density={density})",
        flush=True,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Merge a base Hugging Face checkpoint with a fine-tuned checkpoint via "
            "MergeKit (default: dare_ties) to recover base reasoning while keeping FT gains."
        )
    )
    parser.add_argument(
        "--base",
        required=True,
        help="Base Hugging Face model ID or local checkpoint dir",
    )
    parser.add_argument(
        "--ft", required=True, help="Fine-tuned Hugging Face checkpoint dir"
    )
    parser.add_argument(
        "--out-dir", required=True, help="Output directory for the merged HF checkpoint"
    )
    parser.add_argument("--method", default=DEFAULT_METHOD, choices=SUPPORTED_METHODS)
    parser.add_argument(
        "--engine",
        default=DEFAULT_ENGINE,
        choices=SUPPORTED_ENGINES,
        help="auto (native streaming for local safetensors), native, or mergekit",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=DEFAULT_WEIGHT,
        help="Fine-tune blend weight in [0, 1] (base gets 1 - weight; default: 0.5)",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=DEFAULT_DENSITY,
        help="Task-vector density for DARE/TIES/DELLA methods in (0, 1] (default: 0.5)",
    )
    parser.add_argument(
        "--epsilon", type=float, default=None, help="Optional DELLA epsilon in (0, 1]"
    )
    parser.add_argument(
        "--dtype", default=DEFAULT_DTYPE, help="Output dtype (default: bfloat16)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic RNG seed for DARE/DELLA masks",
    )
    parser.add_argument(
        "--no-normalize", action="store_true", help="Disable task-vector normalization"
    )
    parser.add_argument(
        "--no-int8-mask",
        action="store_true",
        help="Disable int8_mask for TIES/DARE-TIES/DELLA",
    )
    parser.add_argument(
        "--tokenizer-source", default="base", choices=("base", "union", "ft")
    )
    parser.add_argument("--no-copy-tokenizer", action="store_true")
    parser.add_argument("--no-lazy-unpickle", action="store_true")
    parser.add_argument("--no-low-cpu-memory", action="store_true")
    parser.add_argument("--out-shard-size", default="5B")
    parser.add_argument("--allow-crimes", action="store_true")
    parser.add_argument("--config", default=None, help="Optional YAML output path")
    parser.add_argument(
        "--mergekit-bin", default=None, help="Explicit mergekit-yaml executable path"
    )
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument(
        "--force", action="store_true", help="Re-run even if matching output exists"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config path and command without running",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print structured JSON result"
    )
    args = parser.parse_args(argv)

    try:
        res = run_mergekit(
            args.base,
            args.ft,
            args.out_dir,
            method=args.method,
            weight=args.weight,
            density=args.density,
            dtype=args.dtype,
            normalize=not args.no_normalize,
            int8_mask=not args.no_int8_mask,
            epsilon=args.epsilon,
            tokenizer_source=args.tokenizer_source,
            force=args.force,
            dry_run=args.dry_run,
            binary=args.mergekit_bin,
            engine=args.engine,
            config_path=args.config,
            copy_tokenizer=not args.no_copy_tokenizer,
            lazy_unpickle=not args.no_lazy_unpickle,
            low_cpu_memory=not args.no_low_cpu_memory,
            out_shard_size=args.out_shard_size,
            allow_crimes=args.allow_crimes,
            timeout=args.timeout,
            seed=args.seed,
        )
    except MergekitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
