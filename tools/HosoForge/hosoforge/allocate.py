"""Shared-aware byte-budget bit allocation and quantization rewrite."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import tempfile
import typing as t

import numpy as np

from .gguf_io import GGUFReader, GGUFWriter, encode_tensor, tensor_nbytes
from .memory import MemoryTracker
from .schema import (
    LAYOUT_KEY,
    expert_fused_names,
    expert_fused_shapes,
    expert_single_name,
    expert_single_shapes,
    read_experts,
    read_layout,
    read_shared,
    shared_names,
    shared_shapes,
)

DTYPES = ("F32", "BF16", "F16", "Q8_0", "Q4_0", "Q2_0")
TIER_ORDER = ["Q2_0", "Q4_0", "Q8_0", "F16", "BF16", "F32"]
SHARED_DTYPES = ("Q8_0", "BF16", "F16", "F32")


class AllocationError(ValueError):
    """Allocation parameters or budget are invalid."""


class BudgetError(AllocationError):
    """The requested byte budget cannot hold the model at the minimum precision."""


def _geom(dtype: str) -> tuple[int, int]:
    return {
        "F32": (1, 4),
        "BF16": (1, 2),
        "F16": (1, 2),
        "Q8_0": (32, 34),
        "Q4_0": (32, 18),
        "Q2_0": (64, 18),
    }[dtype]


def allowed_tiers(layout: dict[str, t.Any]) -> list[str]:
    n_embd = int(layout["n_embd"])
    # Routed experts only: gate/up rows use n_embd blocks, down rows use padded_width blocks.
    widths = [int(x) for x in layout["padded_widths"]]
    out: list[str] = []
    for dt in TIER_ORDER:
        block, _ = _geom(dt)
        if block == 1:
            out.append(dt)
        elif block == 32:
            if n_embd % 32 == 0 and all(w % 32 == 0 for w in widths):
                out.append(dt)
        elif block == 64:
            if n_embd % 64 == 0 and all(w % 64 == 0 for w in widths):
                out.append(dt)
    return out


def shared_bytes(layout: dict[str, t.Any], layer: int, dtype: str) -> int:
    n_embd = int(layout["n_embd"])
    width = int(layout["shared_widths"][layer])
    gs, us, ds = shared_shapes(n_embd, width)
    return (
        tensor_nbytes(gs, dtype) + tensor_nbytes(us, dtype) + tensor_nbytes(ds, dtype)
    )


def expert_bytes(layout: dict[str, t.Any], layer: int, dtype: str) -> int:
    n_embd = int(layout["n_embd"])
    width = int(layout["padded_widths"][layer])
    gs, us, ds = expert_single_shapes(n_embd, width)
    return (
        tensor_nbytes(gs, dtype) + tensor_nbytes(us, dtype) + tensor_nbytes(ds, dtype)
    )


def _moe_weight_names(layout: dict[str, t.Any]) -> set[str]:
    names: set[str] = set()
    for l in range(int(layout["n_layers"])):
        names.update(shared_names(l))
        names.update(expert_fused_names(l))
        for e in range(int(layout["n_experts"])):
            for role in ("gate", "up", "down"):
                names.add(expert_single_name(l, role, e))
    return names


def _normalize_scores(layout: dict[str, t.Any]) -> list[list[float]]:
    n_layers = int(layout["n_layers"])
    e_count = int(layout["n_experts"])
    raw = layout.get("expert_scores")
    if isinstance(raw, list) and len(raw) == n_layers:
        out: list[list[float]] = []
        for layer_scores in raw:
            vals = [float(v) for v in layer_scores]
            if len(vals) != e_count:
                vals = (vals + [1.0] * e_count)[:e_count]
            out.append(vals)
        return out
    return [[1.0] * e_count for _ in range(n_layers)]


@dataclasses.dataclass
class AllocationChoice:
    shared_dtype: str
    expert_dtypes: list[list[str]]
    per_layer_shared_bytes: list[int]
    per_layer_expert_bytes: list[list[int]]
    top_dtype: str
    allowed: list[str]


class _PayloadCache:
    """Builds and caches one layer's encoded tensor payloads at a time."""

    def __init__(
        self,
        reader: GGUFReader,
        layout: dict[str, t.Any],
        shared_dtype: str,
        expert_dtypes: list[list[str]],
        tracker: MemoryTracker | None = None,
    ):
        self.reader = reader
        self.layout = layout
        self.shared_dtype = shared_dtype
        self.expert_dtypes = expert_dtypes
        self.tracker = tracker
        self._layer = -1
        self._payloads: dict[str, bytes] = {}
        self._remaining: set[str] | None = None

    def get(self, name: str, layer: int) -> bytes:
        if layer != self._layer:
            self._layer = layer
            self._remaining = set()
            self._payloads = self._build(layer)
        data = self._payloads.pop(name)
        if not self._payloads:
            self._payloads = {}
            self._layer = -1
        return data

    def _build(self, layer: int) -> dict[str, bytes]:
        layout = self.layout
        n_embd = int(layout["n_embd"])
        width = int(layout["shared_widths"][layer])
        pad = int(layout["padded_widths"][layer])
        e_count = int(layout["n_experts"])
        tracker = self.tracker
        ctx = (
            tracker.layer_ffn(layer, 3 * n_embd * (width + pad * e_count) * 4)
            if tracker
            else _null()
        )
        with ctx:
            wg, wu, wd = read_shared(self.reader, layer, layout)
            payloads: dict[str, bytes] = {}
            gn, un, dn = shared_names(layer)
            payloads[gn] = encode_tensor(wg, self.shared_dtype)
            payloads[un] = encode_tensor(wu, self.shared_dtype)
            payloads[dn] = encode_tensor(wd, self.shared_dtype)
            eg, eu, ed = read_experts(self.reader, layer, layout)
            dts = self.expert_dtypes[layer]
            if len(set(dts)) == 1:
                dt = dts[0]
                fgn, fun, fdn = expert_fused_names(layer)
                payloads[fgn] = encode_tensor(eg, dt)
                payloads[fun] = encode_tensor(eu, dt)
                payloads[fdn] = encode_tensor(ed, dt)
            else:
                for e in range(e_count):
                    dt = dts[e]
                    payloads[expert_single_name(layer, "gate", e)] = encode_tensor(
                        eg[e], dt
                    )
                    payloads[expert_single_name(layer, "up", e)] = encode_tensor(
                        eu[e], dt
                    )
                    payloads[expert_single_name(layer, "down", e)] = encode_tensor(
                        ed[e], dt
                    )
            if tracker is not None:
                tracker.sample()
            return payloads


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _copy_metadata(reader: GGUFReader, writer: GGUFWriter) -> None:
    writer.copy_metadata(reader.metadata, reader.meta_types)
    if "general.alignment" in reader.metadata:
        writer.set_meta("general.alignment", int(reader.alignment), "u32")


def _build_writer(
    reader: GGUFReader,
    layout: dict[str, t.Any],
    choice: AllocationChoice,
    *,
    producers: bool = False,
    tracker: MemoryTracker | None = None,
) -> tuple[GGUFWriter, _PayloadCache | None]:
    writer = GGUFWriter(alignment=reader.alignment)
    _copy_metadata(reader, writer)
    routed_types = sorted(
        {dt for l in range(int(layout["n_layers"])) for dt in choice.expert_dtypes[l]}
    )
    final_out_dtype = (
        routed_types[0]
        if len(routed_types) == 1
        else ("mixed" if routed_types else "none")
    )
    final_layout = {
        **layout,
        "output_dtype": final_out_dtype,
        "shared_dtype": choice.shared_dtype,
        "router_dtype": "F32",
    }
    writer.set_meta(
        LAYOUT_KEY, json.dumps(final_layout, separators=(",", ":")), "string"
    )
    writer.set_meta("hosoforge.output_dtype", final_out_dtype, "string")
    writer.set_meta("hosoforge.shared_dtype", choice.shared_dtype, "string")
    writer.set_meta("hosoforge.router_dtype", "F32", "string")
    skip = _moe_weight_names(layout)
    for ti in reader.tensor_infos:
        if ti.name in skip:
            continue
        writer.add_raw_tensor(
            ti.name, ti.shape, ti.type_name, reader.path, reader.data_start + ti.offset
        )
    cache = (
        _PayloadCache(
            reader, layout, choice.shared_dtype, choice.expert_dtypes, tracker
        )
        if producers
        else None
    )
    n_embd = int(layout["n_embd"])
    e_count = int(layout["n_experts"])

    def add_generated(name: str, shape: list[int], dtype: str, layer: int) -> None:
        if producers:
            assert cache is not None
            writer.add_tensor(
                name, shape, dtype, lambda n=name, l=layer: cache.get(n, l)
            )
        else:
            writer.add_tensor(name, shape, dtype)

    for l in range(int(layout["n_layers"])):
        width = int(layout["shared_widths"][l])
        pad = int(layout["padded_widths"][l])
        gn, un, dn = shared_names(l)
        for name, shape in zip((gn, un, dn), shared_shapes(n_embd, width)):
            add_generated(name, shape, choice.shared_dtype, l)
        dts = choice.expert_dtypes[l]
        if len(set(dts)) == 1:
            dt = dts[0]
            for name, shape in zip(
                expert_fused_names(l), expert_fused_shapes(n_embd, pad, e_count)
            ):
                add_generated(name, shape, dt, l)
        else:
            for e in range(e_count):
                dt = dts[e]
                for role, shape in zip(
                    ("gate", "up", "down"), expert_single_shapes(n_embd, pad)
                ):
                    add_generated(expert_single_name(l, role, e), shape, dt, l)
    return writer, cache


def _select_choice(
    reader: GGUFReader,
    layout: dict[str, t.Any],
    *,
    budget_bytes: int | None,
    shared_dtype: str = "Q8_0",
    max_dtype: str = "BF16",
) -> tuple[AllocationChoice, dict[str, t.Any]]:
    if shared_dtype not in SHARED_DTYPES:
        raise AllocationError(
            f"shared-dtype {shared_dtype!r} must be one of {', '.join(SHARED_DTYPES)}"
        )
    if max_dtype not in DTYPES:
        raise AllocationError(
            f"max-dtype {max_dtype!r} must be one of {', '.join(DTYPES)}"
        )
    if shared_dtype == "Q8_0":
        # shared rows must be whole 32-value blocks for gate/up and down
        n_embd = int(layout["n_embd"])
        for w in layout["shared_widths"]:
            if n_embd % 32 or int(w) % 32:
                raise AllocationError(
                    f"shared-dtype Q8_0 needs 32-aligned widths; got n_embd {n_embd} and shared widths {layout['shared_widths']}; "
                    "use --shared-dtype BF16/F16/F32"
                )
    allowed = allowed_tiers(layout)
    if max_dtype not in allowed:
        raise AllocationError(
            f"max-dtype {max_dtype!r} is not block-aligned for this model; allowed: {', '.join(allowed)}"
        )
    tiers = [x for x in allowed if TIER_ORDER.index(x) <= TIER_ORDER.index(max_dtype)]
    if not tiers:
        raise AllocationError(
            "no supported precision tier is block-aligned for this layout"
        )
    n_layers = int(layout["n_layers"])
    e_count = int(layout["n_experts"])
    scores = _normalize_scores(layout)
    shared_sizes = [shared_bytes(layout, l, shared_dtype) for l in range(n_layers)]
    top = tiers[-1]
    dts: list[list[str]] = [[top] * e_count for _ in range(n_layers)]
    exp_sizes = [
        [expert_bytes(layout, l, top) for _ in range(e_count)] for l in range(n_layers)
    ]

    def make_choice(dtypes: list[list[str]]) -> AllocationChoice:
        return AllocationChoice(
            shared_dtype=shared_dtype,
            expert_dtypes=[list(x) for x in dtypes],
            per_layer_shared_bytes=list(shared_sizes),
            per_layer_expert_bytes=[
                [expert_bytes(layout, l, dtypes[l][e]) for e in range(e_count)]
                for l in range(n_layers)
            ],
            top_dtype=top,
            allowed=allowed,
        )

    # Exact overhead (header + raw non-expert tensors) from a skeleton writer at the top tier.
    skeleton_choice = make_choice(dts)
    writer, _ = _build_writer(reader, layout, skeleton_choice, producers=False)
    top_total = writer.estimate_size()
    generated = sum(shared_sizes) + sum(sum(row) for row in exp_sizes)
    fixed_overhead = top_total - generated

    def data_total(dtypes: list[list[str]]) -> int:
        total = fixed_overhead + sum(shared_sizes)
        for l in range(n_layers):
            for e in range(e_count):
                total += expert_bytes(layout, l, dtypes[l][e])
        return total

    def next_lower(l: int, dt: str) -> str | None:
        cur = expert_bytes(layout, l, dt)
        idx = tiers.index(dt)
        for cand in reversed(tiers[:idx]):
            if expert_bytes(layout, l, cand) < cur:
                return cand
        return None

    if budget_bytes is not None:
        if budget_bytes <= 0:
            raise AllocationError(f"budget-bytes must be positive, got {budget_bytes}")
        # Greedy downgrade: least valuable expert per byte saved goes down one tier.
        guard = 0
        while data_total(dts) > budget_bytes:
            guard += 1
            if guard > (len(tiers) + 1) * n_layers * e_count + 1000:
                raise AllocationError("allocation downgrade did not converge")
            best: tuple[float, int, int] | None = None
            for l in range(n_layers):
                for e in range(e_count):
                    cur_dt = dts[l][e]
                    lower_dt = next_lower(l, cur_dt)
                    if lower_dt is None:
                        continue
                    cur = expert_bytes(layout, l, cur_dt)
                    lower = expert_bytes(layout, l, lower_dt)
                    saving = max(1, cur - lower)
                    ratio = scores[l][e] / saving
                    key = (ratio, l, e)
                    if best is None or key < best:
                        best = key
            if best is None:
                min_total = (
                    fixed_overhead
                    + sum(shared_sizes)
                    + sum(
                        expert_bytes(layout, l, tiers[0])
                        for l in range(n_layers)
                        for _ in range(e_count)
                    )
                )
                raise BudgetError(
                    f"budget {budget_bytes} bytes cannot fit the model; minimum is about {min_total} bytes "
                    f"(shared {shared_dtype}, routed {tiers[0]})"
                )
            _, l, e = best
            lower_dt = next_lower(l, dts[l][e])
            assert lower_dt is not None
            dts[l][e] = lower_dt
        # Make the exact writer size fit too (header size can change when tensors move from fused to per-expert).
        guard = 0
        while True:
            guard += 1
            if guard > n_layers * e_count * len(tiers) + 100:
                raise BudgetError(
                    f"budget {budget_bytes} bytes cannot fit the exact output file"
                )
            choice = make_choice(dts)
            w, _ = _build_writer(reader, layout, choice, producers=False)
            if w.estimate_size() <= budget_bytes:
                break
            best = None
            for l in range(n_layers):
                for e in range(e_count):
                    cur_dt = dts[l][e]
                    lower_dt = next_lower(l, cur_dt)
                    if lower_dt is None:
                        continue
                    cur = expert_bytes(layout, l, cur_dt)
                    lower = expert_bytes(layout, l, lower_dt)
                    ratio = scores[l][e] / max(1, cur - lower)
                    key = (ratio, l, e)
                    if best is None or key < best:
                        best = key
            if best is None:
                raise BudgetError(
                    f"budget {budget_bytes} bytes cannot fit the exact output file"
                )
            _, l, e = best
            lower_dt = next_lower(l, dts[l][e])
            assert lower_dt is not None
            dts[l][e] = lower_dt
    return make_choice(dts), {
        "fixed_overhead_bytes": fixed_overhead,
        "scores": scores,
        "tiers": tiers,
    }


def _ffn_all(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, x: np.ndarray
) -> np.ndarray:
    g = x @ gate.T
    u = x @ up.T
    act = (g / (1.0 + np.exp(-g))) * u
    return act @ down.T


def _sum_moe_ffn(
    shared: tuple[np.ndarray, np.ndarray, np.ndarray],
    experts: tuple[np.ndarray, np.ndarray, np.ndarray],
    x: np.ndarray,
) -> np.ndarray:
    wg, wu, wd = shared
    out = _ffn_all(
        wg.astype(np.float64), wu.astype(np.float64), wd.astype(np.float64), x
    )
    eg, eu, ed = experts
    for e in range(eg.shape[0]):
        out = out + _ffn_all(
            eg[e].astype(np.float64),
            eu[e].astype(np.float64),
            ed[e].astype(np.float64),
            x,
        )
    return out


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def quant_drift_report(
    candidate_path: str | pathlib.Path,
    reference_path: str | pathlib.Path,
    layout: dict[str, t.Any],
    *,
    seed: int = 0,
    samples: int = 4,
) -> dict[str, t.Any]:
    """Compare quantized MoE (all experts active) against a reference MoE file on fixed x."""
    cand = GGUFReader(candidate_path)
    ref = GGUFReader(reference_path)
    try:
        n_embd = int(layout["n_embd"])
        n_layers = int(layout["n_layers"])
        layers_report: list[dict[str, t.Any]] = []
        se_total = 0.0
        max_total = 0.0
        count_total = 0
        dot_total = 0.0
        norm_ref_total = 0.0
        norm_cand_total = 0.0
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xD21F]))
        for l in range(n_layers):
            x = rng.standard_normal((samples, n_embd)).astype(np.float64)
            ref_shared = read_shared(ref, l, layout)
            ref_exp = read_experts(ref, l, layout)
            q_shared = read_shared(cand, l, layout)
            q_exp = read_experts(cand, l, layout)
            out_ref = _sum_moe_ffn(ref_shared, ref_exp, x)
            out_q = _sum_moe_ffn(q_shared, q_exp, x)
            diff = out_q - out_ref
            se = float(np.sum(diff * diff))
            count = int(diff.size)
            mx = float(np.max(np.abs(diff))) if diff.size else 0.0
            dot = float(np.sum(out_q * out_ref))
            nr = float(np.sum(out_ref * out_ref))
            nq = float(np.sum(out_q * out_q))
            layers_report.append(
                {
                    "layer": l,
                    "mse": se / max(count, 1),
                    "max_abs_err": mx,
                    "cosine_similarity": _cosine(out_q, out_ref),
                }
            )
            se_total += se
            count_total += count
            max_total = max(max_total, mx)
            dot_total += dot
            norm_ref_total += nr
            norm_cand_total += nq
        denom = float(np.sqrt(norm_ref_total) * np.sqrt(norm_cand_total))
        agg_cos = 1.0 if denom == 0.0 else dot_total / denom
        return {
            "samples_per_layer": int(samples),
            "seed": int(seed),
            "reference": str(reference_path),
            "candidate": str(candidate_path),
            "mse": se_total / max(count_total, 1),
            "max_abs_err": max_total,
            "cosine_similarity": agg_cos,
            "layers": layers_report,
        }
    finally:
        cand.close()
        ref.close()


def allocate_file(
    path: str | pathlib.Path,
    *,
    budget_bytes: int | None = None,
    shared_dtype: str = "Q8_0",
    max_dtype: str = "BF16",
    strict_proof: bool = False,
    max_quant_mse: float = 1e-2,
    allocation_out: str | pathlib.Path | None = None,
    json_out: str | pathlib.Path | None = None,
    seed: int = 0,
    tracker: MemoryTracker | None = None,
) -> dict[str, t.Any]:
    """Allocate per-expert precision, rewrite the GGUF in place, verify and report."""
    path = pathlib.Path(path)
    tracker = tracker or MemoryTracker()
    reader = GGUFReader(path)
    tmp_name: str | None = None
    try:
        layout = read_layout(reader)
        choice, meta = _select_choice(
            reader,
            layout,
            budget_bytes=budget_bytes,
            shared_dtype=shared_dtype,
            max_dtype=max_dtype,
        )
        writer, _cache = _build_writer(
            reader, layout, choice, producers=True, tracker=tracker
        )
        total_bytes = writer.estimate_size()
        tensor_data_bytes = sum(wt.nbytes for wt in writer.tensors)
        if budget_bytes is not None and total_bytes > budget_bytes:
            raise BudgetError(
                f"allocation produced {total_bytes} bytes, over budget {budget_bytes}"
            )
        fd, tmp_name = tempfile.mkstemp(
            prefix=path.name + ".alloc.", suffix=".tmp", dir=str(path.parent)
        )
        os.close(fd)
        writer.write(tmp_name, validate=True)
        drift = quant_drift_report(tmp_name, path, layout, seed=seed)
        failed = strict_proof and (
            drift["mse"] > max_quant_mse
            or any(x["mse"] > max_quant_mse for x in drift["layers"])
        )
        if failed:
            raise AllocationError(
                f"post-quantization drift gate failed: aggregate mse {drift['mse']:.6g} "
                f"(max layer mse {max(x['mse'] for x in drift['layers']):.6g}) exceeds {max_quant_mse}"
            )
        # Manifest.
        n_layers = int(layout["n_layers"])
        e_count = int(layout["n_experts"])
        n_embd = int(layout["n_embd"])
        layers_manifest: list[dict[str, t.Any]] = []
        hist: dict[str, int] = {}
        shared_total = 0
        routed_total = 0
        for l in range(n_layers):
            sw = int(layout["shared_widths"][l])
            pad = int(layout["padded_widths"][l])
            sb = choice.per_layer_shared_bytes[l]
            shared_total += sb
            experts_m: list[dict[str, t.Any]] = []
            for e in range(e_count):
                dt = choice.expert_dtypes[l][e]
                eb = choice.per_layer_expert_bytes[l][e]
                routed_total += eb
                hist[dt] = hist.get(dt, 0) + 1
                experts_m.append(
                    {
                        "expert": e,
                        "dtype": dt,
                        "count": int(layout["routed_counts"][l][e]),
                        "padded_width": pad,
                        "elements": 3 * n_embd * pad,
                        "bytes": eb,
                        "score": float(meta["scores"][l][e]),
                    }
                )
            layers_manifest.append(
                {
                    "layer": l,
                    "shared": {
                        "dtype": choice.shared_dtype,
                        "width": sw,
                        "elements": 3 * n_embd * sw,
                        "bytes": sb,
                    },
                    "experts": experts_m,
                    "bytes": sb + sum(x["bytes"] for x in experts_m),
                    "tensor_layout": "fused"
                    if len(set(choice.expert_dtypes[l])) == 1
                    else "per_expert",
                }
            )
        manifest: dict[str, t.Any] = {
            "format": "hosoforge.allocation.v1",
            "path": str(path),
            "budget_bytes": None if budget_bytes is None else int(budget_bytes),
            "total_bytes": int(total_bytes),
            "within_budget": True
            if budget_bytes is None
            else bool(total_bytes <= int(budget_bytes)),
            "file_size_before": int(path.stat().st_size),
            "tensor_data_bytes": int(tensor_data_bytes),
            "fixed_overhead_bytes": int(meta["fixed_overhead_bytes"]),
            "shared_bytes": int(shared_total),
            "routed_bytes": int(routed_total),
            "shared_dtype": shared_dtype,
            "max_dtype": max_dtype,
            "tiers": list(meta["tiers"]),
            "dtype_histogram": hist,
            "layers": layers_manifest,
            "strict_proof": bool(strict_proof),
            "max_quant_mse": float(max_quant_mse),
            "drift": drift,
            "memory": tracker.report(),
        }
        # Windows cannot replace a file that still has an open memory map.
        reader.close()
        os.replace(tmp_name, path)
        tmp_name = None
        manifest["file_size_after"] = int(path.stat().st_size)
        for target in (allocation_out, json_out):
            if target is not None:
                p = pathlib.Path(target)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
    finally:
        reader.close()
        if tmp_name is not None and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
