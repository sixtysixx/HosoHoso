"""qwen35moe-compatible tensor naming and hosoforge layout metadata.

Mapping table (documented in README.md):

  dense source                    hosoforge MoE GGUF (qwen35moe layout)
  -----------------------------   -------------------------------------------------
  blk.L.ffn_gate.weight           blk.L.ffn_gate_shexp.weight      (shared)
                                  blk.L.ffn_gate_exps.weight       (routed, fused)
                                  blk.L.ffn_gate_exps.E.weight     (mixed-dtype fallback)
  blk.L.ffn_up.weight             blk.L.ffn_up_shexp.weight / ffn_up_exps...
  blk.L.ffn_down.weight           blk.L.ffn_down_shexp.weight / ffn_down_exps...
  (new)                           blk.L.ffn_gate_inp.weight        (router [n_embd, E])

The shared expert is an ungated SwiGLU FFN so that the all-active sum equals the dense
FFN exactly.  Mixed per-expert precision is represented by per-expert tensors only
for layers whose routed experts do not share one dtype; uniform layers keep the
standard fused 3-D expert tensors.
"""

from __future__ import annotations

import json
import typing as t

import numpy as np

from .gguf_io import GGUFError, GGUFReader, TYPE_IDS, tensor_nbytes

OUTPUT_ARCH = "qwen35moe"
LAYOUT_KEY = "hosoforge.layout"
FORMAT_KEY = "hosoforge.format"
FORMAT_VERSION = "hosoforge-moe-v1"


def shared_names(layer: int) -> tuple[str, str, str]:
    b = f"blk.{layer}."
    return (
        b + "ffn_gate_shexp.weight",
        b + "ffn_up_shexp.weight",
        b + "ffn_down_shexp.weight",
    )


def expert_fused_names(layer: int) -> tuple[str, str, str]:
    b = f"blk.{layer}."
    return (
        b + "ffn_gate_exps.weight",
        b + "ffn_up_exps.weight",
        b + "ffn_down_exps.weight",
    )


def expert_single_name(layer: int, role: str, expert: int) -> str:
    return f"blk.{layer}.ffn_{role}_exps.{expert}.weight"


def router_name(layer: int) -> str:
    return f"blk.{layer}.ffn_gate_inp.weight"


def shared_shapes(
    n_embd: int, shared_width: int
) -> tuple[list[int], list[int], list[int]]:
    return [n_embd, shared_width], [n_embd, shared_width], [shared_width, n_embd]


def expert_fused_shapes(
    n_embd: int, padded_width: int, n_experts: int
) -> tuple[list[int], list[int], list[int]]:
    return (
        [n_embd, padded_width, n_experts],
        [n_embd, padded_width, n_experts],
        [padded_width, n_embd, n_experts],
    )


def expert_single_shapes(
    n_embd: int, padded_width: int
) -> tuple[list[int], list[int], list[int]]:
    return [n_embd, padded_width], [n_embd, padded_width], [padded_width, n_embd]


def read_layout(reader: GGUFReader) -> dict[str, t.Any]:
    raw = reader.metadata.get(LAYOUT_KEY)
    if not isinstance(raw, str):
        raise GGUFError(
            f"{reader.path}: not a hosoforge MoE GGUF (missing {LAYOUT_KEY})"
        )
    try:
        layout = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GGUFError(f"{reader.path}: invalid {LAYOUT_KEY}: {exc}") from None
    required = (
        "n_layers",
        "n_experts",
        "n_embd",
        "n_ff",
        "shared_widths",
        "routed_counts",
        "padded_widths",
        "top_k",
    )
    for key in required:
        if key not in layout:
            raise GGUFError(f"{reader.path}: layout metadata missing {key!r}")
    if (
        len(layout["shared_widths"]) != layout["n_layers"]
        or len(layout["padded_widths"]) != layout["n_layers"]
    ):
        raise GGUFError(
            f"{reader.path}: layout metadata layer lists do not match n_layers"
        )
    if (
        len(layout["routed_counts"]) != layout["n_layers"]
        or len(layout["top_k"]) != layout["n_layers"]
    ):
        raise GGUFError(
            f"{reader.path}: layout metadata routed_counts/top_k do not match n_layers"
        )
    return layout


def layer_expert_count(layout: dict[str, t.Any], layer: int) -> int:
    return int(layout["n_experts"])


def has_fused_experts(reader: GGUFReader, layer: int) -> bool:
    g, u, d = expert_fused_names(layer)
    return g in reader and u in reader and d in reader


def has_per_expert(reader: GGUFReader, layer: int, layout: dict[str, t.Any]) -> bool:
    e_count = int(layout["n_experts"])
    return all(
        expert_single_name(layer, r, e) in reader
        for e in range(e_count)
        for r in ("gate", "up", "down")
    )


def read_router(reader: GGUFReader, layer: int, layout: dict[str, t.Any]) -> np.ndarray:
    name = router_name(layer)
    ti = reader.tensor(name)
    expected = [int(layout["n_embd"]), int(layout["n_experts"])]
    if list(ti.shape) != expected:
        raise GGUFError(f"{name}: shape {list(ti.shape)}, expected {expected}")
    return (
        reader.dequantize(name)
        .reshape(int(layout["n_experts"]), int(layout["n_embd"]))
        .astype(np.float32)
    )


def read_shared(
    reader: GGUFReader, layer: int, layout: dict[str, t.Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_embd = int(layout["n_embd"])
    width = int(layout["shared_widths"][layer])
    gn, un, dn = shared_names(layer)
    shapes = shared_shapes(n_embd, width)
    for name, shape in zip((gn, un, dn), shapes):
        ti = reader.tensor(name)
        if list(ti.shape) != shape:
            raise GGUFError(f"{name}: shape {list(ti.shape)}, expected {shape}")
    wg = reader.dequantize(gn).reshape(width, n_embd).astype(np.float32)
    wu = reader.dequantize(un).reshape(width, n_embd).astype(np.float32)
    wd = reader.dequantize(dn).reshape(n_embd, width).astype(np.float32)
    return wg, wu, wd


def read_experts(
    reader: GGUFReader, layer: int, layout: dict[str, t.Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return routed expert matrices (gate, up, down) as float32 arrays.

    Shapes: gate/up (E, padded_width, n_embd); down (E, n_embd, padded_width).
    """
    n_embd = int(layout["n_embd"])
    e_count = int(layout["n_experts"])
    width = int(layout["padded_widths"][layer])
    if has_fused_experts(reader, layer):
        gn, un, dn = expert_fused_names(layer)
        shapes = expert_fused_shapes(n_embd, width, e_count)
        for name, shape in zip((gn, un, dn), shapes):
            ti = reader.tensor(name)
            if list(ti.shape) != shape:
                raise GGUFError(f"{name}: shape {list(ti.shape)}, expected {shape}")
        wg = reader.dequantize(gn).reshape(e_count, width, n_embd).astype(np.float32)
        wu = reader.dequantize(un).reshape(e_count, width, n_embd).astype(np.float32)
        wd = reader.dequantize(dn).reshape(e_count, n_embd, width).astype(np.float32)
        return wg, wu, wd
    if has_per_expert(reader, layer, layout):
        shapes = expert_single_shapes(n_embd, width)
        wg = np.empty((e_count, width, n_embd), dtype=np.float32)
        wu = np.empty_like(wg)
        wd = np.empty((e_count, n_embd, width), dtype=np.float32)
        for e in range(e_count):
            for role, shape, dst in (
                ("gate", shapes[0], wg),
                ("up", shapes[1], wu),
                ("down", shapes[2], wd),
            ):
                name = expert_single_name(layer, role, e)
                ti = reader.tensor(name)
                if list(ti.shape) != shape:
                    raise GGUFError(f"{name}: shape {list(ti.shape)}, expected {shape}")
                arr = reader.dequantize(name).reshape(
                    (width, n_embd) if role != "down" else (n_embd, width)
                )
                dst[e] = arr.astype(np.float32)
        return wg, wu, wd
    raise GGUFError(
        f"layer {layer}: missing routed expert tensors (expected fused or per-expert names)"
    )


def expert_dtypes(
    reader: GGUFReader, layer: int, layout: dict[str, t.Any]
) -> list[str]:
    e_count = int(layout["n_experts"])
    if has_fused_experts(reader, layer):
        g, _, _ = expert_fused_names(layer)
        return [reader.tensor(g).type_name] * e_count
    if has_per_expert(reader, layer, layout):
        return [
            reader.tensor(expert_single_name(layer, "gate", e)).type_name
            for e in range(e_count)
        ]
    raise GGUFError(f"layer {layer}: missing routed expert tensors")


def shared_dtype(reader: GGUFReader, layer: int) -> str:
    return reader.tensor(shared_names(layer)[0]).type_name


def encoded_bytes(shape: t.Sequence[int], dtype: str) -> int:
    return tensor_nbytes(shape, dtype)


def validate_moe_tensors(reader: GGUFReader, layout: dict[str, t.Any]) -> list[str]:
    """Validate all MoE tensor names, shapes and block alignment; returns errors."""
    errors: list[str] = []
    n_layers = int(layout["n_layers"])
    n_embd = int(layout["n_embd"])
    e_count = int(layout["n_experts"])
    for l in range(n_layers):
        width = int(layout["shared_widths"][l])
        try:
            gn, un, dn = shared_names(l)
            for name, shape in zip((gn, un, dn), shared_shapes(n_embd, width)):
                if name not in reader:
                    errors.append(f"layer {l}: missing {name}")
                else:
                    ti = reader.tensor(name)
                    if list(ti.shape) != shape:
                        errors.append(
                            f"{name}: shape {list(ti.shape)}, expected {shape}"
                        )
                    try:
                        tensor_nbytes(list(ti.shape), ti.type_name)
                    except Exception as exc:
                        errors.append(f"{name}: {exc}")
            rname = router_name(l)
            if rname not in reader:
                errors.append(f"layer {l}: missing {rname}")
            else:
                ti = reader.tensor(rname)
                if list(ti.shape) != [n_embd, e_count]:
                    errors.append(
                        f"{rname}: shape {list(ti.shape)}, expected {[n_embd, e_count]}"
                    )
            if has_fused_experts(reader, l):
                pad_w = int(layout["padded_widths"][l])
                for name, shape in zip(
                    expert_fused_names(l), expert_fused_shapes(n_embd, pad_w, e_count)
                ):
                    ti = reader.tensor(name)
                    if list(ti.shape) != shape:
                        errors.append(
                            f"{name}: shape {list(ti.shape)}, expected {shape}"
                        )
                    try:
                        tensor_nbytes(list(ti.shape), ti.type_name)
                    except Exception as exc:
                        errors.append(f"{name}: {exc}")
            elif has_per_expert(reader, l, layout):
                pad_w = int(layout["padded_widths"][l])
                for e in range(e_count):
                    for role, shape in zip(
                        ("gate", "up", "down"), expert_single_shapes(n_embd, pad_w)
                    ):
                        name = expert_single_name(l, role, e)
                        if name not in reader:
                            errors.append(f"layer {l}: missing {name}")
                        else:
                            ti = reader.tensor(name)
                            if list(ti.shape) != shape:
                                errors.append(
                                    f"{name}: shape {list(ti.shape)}, expected {shape}"
                                )
            else:
                errors.append(f"layer {l}: missing routed expert tensors")
        except Exception as exc:  # noqa: BLE001 - report every structural failure
            errors.append(f"layer {l}: {exc}")
    return errors


def assert_qwen35moe_meta(reader: GGUFReader, layout: dict[str, t.Any]) -> list[str]:
    """Check the qwen35moe-compatible metadata keys; returns errors."""
    errors: list[str] = []
    meta = reader.metadata
    if meta.get("general.architecture") != OUTPUT_ARCH:
        errors.append(
            f"general.architecture is {meta.get('general.architecture')!r}, expected {OUTPUT_ARCH!r}"
        )
    required = {
        f"{OUTPUT_ARCH}.block_count": int(layout["n_layers"]),
        f"{OUTPUT_ARCH}.embedding_length": int(layout["n_embd"]),
        f"{OUTPUT_ARCH}.expert_count": int(layout["n_experts"]),
        f"{OUTPUT_ARCH}.expert_feed_forward_length": int(max(layout["padded_widths"]))
        if layout["padded_widths"]
        else 0,
        f"{OUTPUT_ARCH}.expert_shared_feed_forward_length": int(
            max(layout["shared_widths"])
        )
        if layout["shared_widths"]
        else 0,
    }
    for key, expected in required.items():
        if key not in meta:
            errors.append(f"metadata missing {key}")
        else:
            try:
                if int(meta[key]) != int(expected):
                    errors.append(f"{key} is {meta[key]}, expected {expected}")
            except Exception:
                errors.append(f"{key} has non-integer value {meta[key]!r}")
    for key in (f"{OUTPUT_ARCH}.expert_used_count",):
        if key not in meta:
            errors.append(f"metadata missing {key}")
    if meta.get(FORMAT_KEY) != FORMAT_VERSION:
        errors.append(
            f"{FORMAT_KEY} is {meta.get(FORMAT_KEY)!r}, expected {FORMAT_VERSION!r}"
        )
    for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.model"):
        if key not in meta:
            errors.append(f"metadata missing {key}")
    return errors


def dtype_tensor_shape(role: str, idx: int) -> str:
    return TYPE_IDS.get(role, str(idx))
