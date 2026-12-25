"""Dense-to-MoE plan construction, streaming GGUF export and convert orchestration."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import tempfile
import typing as t

import numpy as np

from .allocate import allocate_file
from .arch import (
    ArchInfo,
    ArchitectureError,
    detect_architecture,
    validate_source_tensors,
)
from .calib import (
    DEFAULT_ACT_TAU,
    DEFAULT_SKETCH_DIM,
    CalibrationResult,
    calibrate,
    save_calibration_stats,
)
from .gguf_io import GGUFReader, GGUFWriter, encode_tensor
from .lora_hook import emit_lora_config as write_lora_config
from .memory import MemoryTracker
from .partition import (
    GROUPINGS,
    LayerPartition,
    expert_scores,
    partition_layer,
)
from .prove import ProofError, exact_proof
from .router import ROUTER_MODES, init_router
from .schema import (
    FORMAT_KEY,
    FORMAT_VERSION,
    LAYOUT_KEY,
    OUTPUT_ARCH,
    expert_fused_names,
    expert_fused_shapes,
    router_name,
    shared_names,
    shared_shapes,
)
from .utilization import plan_utilization


@dataclasses.dataclass
class LayerPlan:
    layer: int
    partition: LayerPartition
    router: np.ndarray
    scores: list[float]
    entropy: float
    top_k: int


@dataclasses.dataclass
class ConversionPlan:
    src_path: pathlib.Path
    info: ArchInfo
    experts: int
    top_k: list[int]
    grouping: str
    shared_fraction: float
    shared_expert_width: int | None
    router_mode: str
    router_scale: float
    seed: int
    layers: list[LayerPlan]
    calibration: CalibrationResult
    utilization: dict[str, t.Any]
    vision_tensors: list[str]
    mmproj_tensors: list[str]
    skip_vision: bool
    layout: dict[str, t.Any]
    calib_tokens: int

    def plan_report(self, tracker: MemoryTracker | None = None) -> dict[str, t.Any]:
        report: dict[str, t.Any] = {
            "format": "hosoforge.plan.v1",
            "source": str(self.src_path),
            "arch": self.info.to_dict(),
            "experts": int(self.experts),
            "top_k": list(self.top_k),
            "top_k_sum": int(sum(self.top_k)),
            "grouping": self.grouping,
            "shared_fraction": float(self.shared_fraction),
            "shared_expert_width": self.shared_expert_width,
            "router_mode": self.router_mode,
            "router_scale": float(self.router_scale),
            "seed": int(self.seed),
            "calibration": self.calibration.to_summary(),
            "calib_tokens": int(self.calib_tokens),
            "utilization": self.utilization,
            "vision": {
                "present": bool(self.info.vision_present),
                "skip_vision": bool(self.skip_vision),
                "tensors": list(self.vision_tensors),
                "mmproj_tensors": list(self.mmproj_tensors),
            },
            "layers": [
                {
                    **lp.partition.to_summary(),
                    "layer_type": self.info.layer_types[lp.layer],
                    "top_k": int(lp.top_k),
                    "entropy": float(lp.entropy),
                    "expert_scores": [float(x) for x in lp.scores],
                    "router_rows": int(lp.router.shape[0]),
                    "router_cols": int(lp.router.shape[1]),
                    "router_row_norm": float(np.linalg.norm(lp.router[0])),
                }
                for lp in self.layers
            ],
        }
        if tracker is not None:
            report["memory"] = tracker.report()
        return report


def _select_layer_types(utilization: dict[str, t.Any], info: ArchInfo) -> None:
    for row in utilization.get("layers", []):
        l = int(row["layer"])
        if 0 <= l < info.n_layers:
            row["sliding_window"] = bool(info.layer_is_sliding(l))
            row["layer_type"] = info.layer_types[l]


def build_plan(
    reader: GGUFReader,
    info: ArchInfo,
    *,
    src_path: str | pathlib.Path,
    experts: int = 8,
    top_k: int | str | list[int] = 2,
    shared_fraction: float = 0.10,
    shared_expert_width: int | None = None,
    grouping: str = "activation",
    utilization_budget: int | None = None,
    min_k: int = 1,
    max_k: int | None = None,
    calib: str | pathlib.Path | None = None,
    calib_stats: str | pathlib.Path | None = None,
    max_calib_tokens: int = 128,
    router_mode: str = "analytical",
    router_scale: float = 1.0,
    seed: int = 0,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    act_tau: float = DEFAULT_ACT_TAU,
    skip_vision: bool | None = None,
    mmproj_tensors: list[str] | None = None,
    tracker: MemoryTracker | None = None,
    backend: str = "numpy",
) -> ConversionPlan:
    if int(experts) < 1:
        raise ArchitectureError(f"experts must be >= 1, got {experts}")
    if int(experts) > info.n_ff:
        raise ArchitectureError(f"experts {experts} exceeds FFN width {info.n_ff}")
    if grouping not in GROUPINGS:
        raise ArchitectureError(
            f"grouping must be one of {', '.join(GROUPINGS)}, got {grouping!r}"
        )
    if router_mode not in ROUTER_MODES:
        raise ArchitectureError(
            f"router-mode must be one of {', '.join(ROUTER_MODES)}, got {router_mode!r}"
        )
    if backend not in ("auto", "numpy", "torch"):
        raise ArchitectureError(f"backend must be auto/numpy/torch, got {backend!r}")
    if tracker is None:
        tracker = MemoryTracker()
    validation = validate_source_tensors(reader, info)
    del validation
    cal = calibrate(
        reader,
        info,
        calib=calib,
        calib_stats=calib_stats,
        max_tokens=int(max_calib_tokens),
        seed=int(seed),
        sketch_dim=int(sketch_dim),
        act_tau=float(act_tau),
        tracker=tracker,
    )
    utilization = plan_utilization(
        cal.layer_stats,
        top_k=top_k,
        n_experts=int(experts),
        utilization_budget=utilization_budget,
        min_k=int(min_k),
        max_k=max_k,
    )
    _select_layer_types(utilization, info)
    top_ks = [int(x) for x in utilization["top_k"]]
    layers: list[LayerPlan] = []
    for l in range(info.n_layers):
        stats = cal.layer_stats[l]
        _, _, down_name = info.ffn_names(l)
        down = reader.read_matrix_f32(down_name)
        live = int(down.nbytes)
        with tracker.layer_ffn(l, live):
            part = partition_layer(
                stats,
                int(experts),
                grouping=grouping,
                shared_fraction=float(shared_fraction),
                shared_expert_width=shared_expert_width,
                seed=int(seed),
            )
            router = init_router(
                router_mode,
                part,
                stats,
                down,
                router_scale=float(router_scale),
                seed=int(seed),
            )
            scores = [float(x) for x in expert_scores(part, stats)]
        ent = utilization["layers"][l]["entropy"]
        layers.append(LayerPlan(l, part, router, scores, float(ent), top_ks[l]))
    if skip_vision is None:
        skip_vision = info.arch == "muse-glimmer"
    vision_tensors = list(info.vision_tensors)
    mm_tensors = list(mmproj_tensors or [])
    shared_widths = [lp.partition.shared_width for lp in layers]
    routed_counts = [lp.partition.expert_counts for lp in layers]
    padded_widths = [lp.partition.padded_width for lp in layers]
    layout: dict[str, t.Any] = {
        "version": 1,
        "format": FORMAT_VERSION,
        "source_architecture": info.arch,
        "n_layers": info.n_layers,
        "n_embd": info.n_embd,
        "n_ff": info.n_ff,
        "n_experts": int(experts),
        "top_k": top_ks,
        "shared_widths": shared_widths,
        "routed_counts": routed_counts,
        "padded_widths": padded_widths,
        "grouping": grouping,
        "shared_fraction": float(shared_fraction),
        "shared_expert_width": shared_expert_width,
        "router_mode": router_mode,
        "router_scale": float(router_scale),
        "seed": int(seed),
        "layer_types": list(info.layer_types),
        "sliding_window": info.sliding_window,
        "entropies": [float(lp.entropy) for lp in layers],
        "expert_scores": [[float(s) for s in lp.scores] for lp in layers],
        "skip_vision": bool(skip_vision),
        "vision_tensors": vision_tensors,
        "mmproj_tensors": mm_tensors,
        "calib_tokens": int(cal.token_count),
        "sketch_dim": int(sketch_dim),
    }
    return ConversionPlan(
        src_path=pathlib.Path(src_path),
        info=info,
        experts=int(experts),
        top_k=top_ks,
        grouping=grouping,
        shared_fraction=float(shared_fraction),
        shared_expert_width=shared_expert_width,
        router_mode=router_mode,
        router_scale=float(router_scale),
        seed=int(seed),
        layers=layers,
        calibration=cal,
        utilization=utilization,
        vision_tensors=vision_tensors,
        mmproj_tensors=mm_tensors,
        skip_vision=bool(skip_vision),
        layout=layout,
        calib_tokens=int(cal.token_count),
    )


def _source_ffn_dtype(reader: GGUFReader, info: ArchInfo) -> str:
    tn = reader.tensor(info.ffn_names(0)[0]).type_name
    if tn in ("F32", "F16", "BF16"):
        return tn
    return "F32"


class _DensePayloadCache:
    """Encode one layer's shared, routed and router tensors at a time."""

    def __init__(
        self,
        reader: GGUFReader,
        plan: ConversionPlan,
        output_dtype: str,
        shared_dtype: str,
        router_dtype: str,
        tracker: MemoryTracker | None = None,
    ):
        self.reader = reader
        self.plan = plan
        self.output_dtype = output_dtype
        self.shared_dtype = shared_dtype
        self.router_dtype = router_dtype
        self.tracker = tracker
        self._layer = -1
        self._payloads: dict[str, bytes] = {}

    def get(self, name: str, layer: int) -> bytes:
        if layer != self._layer:
            self._layer = layer
            self._payloads = self._build(layer)
        data = self._payloads.pop(name)
        if not self._payloads:
            self._payloads = {}
            self._layer = -1
        return data

    def _build(self, layer: int) -> dict[str, bytes]:
        info = self.plan.info
        lp = self.plan.layers[layer]
        part = lp.partition
        n_embd = info.n_embd
        e_count = self.plan.experts
        width = part.shared_width
        pad = part.padded_width
        tracker = self.tracker
        live = (
            3 * n_embd * width * 4
            + 3 * e_count * n_embd * pad * 4
            + 3 * n_embd * info.n_ff * 4
        )
        ctx = tracker.layer_ffn(layer, live) if tracker is not None else _null()
        with ctx:
            gname, uname, dname = info.ffn_names(layer)
            wg = self.reader.read_matrix_f32(gname)
            wu = self.reader.read_matrix_f32(uname)
            wd = self.reader.read_matrix_f32(dname)
            sidx = part.shared_indices
            shared_gate = wg[sidx]
            shared_up = wu[sidx]
            shared_down = wd[:, sidx]
            exp_gate = np.zeros((e_count, pad, n_embd), dtype=np.float32)
            exp_up = np.zeros((e_count, pad, n_embd), dtype=np.float32)
            exp_down = np.zeros((e_count, n_embd, pad), dtype=np.float32)
            for e, idx in enumerate(part.expert_indices):
                if idx.size == 0:
                    continue
                exp_gate[e, : idx.size, :] = wg[idx]
                exp_up[e, : idx.size, :] = wu[idx]
                exp_down[e, :, : idx.size] = wd[:, idx]
            payloads: dict[str, bytes] = {}
            sh_names = shared_names(layer)
            payloads[sh_names[0]] = encode_tensor(shared_gate, self.shared_dtype)
            payloads[sh_names[1]] = encode_tensor(shared_up, self.shared_dtype)
            payloads[sh_names[2]] = encode_tensor(shared_down, self.shared_dtype)
            payloads[router_name(layer)] = encode_tensor(
                lp.router.astype(np.float32), self.router_dtype
            )
            eg, eu, ed = expert_fused_names(layer)
            payloads[eg] = encode_tensor(exp_gate, self.output_dtype)
            payloads[eu] = encode_tensor(exp_up, self.output_dtype)
            payloads[ed] = encode_tensor(exp_down, self.output_dtype)
            if tracker is not None:
                tracker.sample()
            return payloads


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _write_metadata(
    writer: GGUFWriter,
    reader: GGUFReader,
    plan: ConversionPlan,
    output_dtype: str,
    shared_dtype: str,
    router_dtype: str,
) -> None:
    meta = reader.metadata
    types = reader.meta_types
    for key, value in meta.items():
        if key == "general.alignment":
            continue
        writer.set_meta(key, value, types.get(key))
    writer.set_meta("general.alignment", int(reader.alignment), "u32")
    info = plan.info
    A = OUTPUT_ARCH + "."
    overrides: list[tuple[str, t.Any, str]] = [
        ("general.architecture", OUTPUT_ARCH, "string"),
        (A + "block_count", int(info.n_layers), "u32"),
        (A + "embedding_length", int(info.n_embd), "u32"),
        (A + "feed_forward_length", int(info.n_ff), "u32"),
        (A + "expert_count", int(plan.experts), "u32"),
        (A + "expert_used_count", int(max(plan.top_k)), "u32"),
        (
            A + "expert_feed_forward_length",
            int(max(plan.layout["padded_widths"])),
            "u32",
        ),
        (
            A + "expert_shared_feed_forward_length",
            int(max(plan.layout["shared_widths"])),
            "u32",
        ),
        (A + "expert_shared_count", 1, "u32"),
        (A + "attention.head_count", int(info.n_head), "u32"),
        (A + "attention.head_count_kv", int(info.n_head_kv), "u32"),
        (A + "attention.key_length", int(info.head_dim), "u32"),
        (A + "attention.value_length", int(info.head_dim), "u32"),
        (A + "attention.layer_norm_rms_epsilon", float(info.rms_norm_eps), "f32"),
        (A + "attention.gated", bool(info.gated_attention), "bool"),
        (A + "attention.layer_types", list(info.layer_types), "array:string"),
        (A + "rope.freq_base", float(info.rope_theta), "f32"),
        (A + "rope.dimension_count", int(info.head_dim), "u32"),
        (A + "context_length", int(info.context_length), "u32"),
        (A + "vocab_size", int(info.vocab_size), "u32"),
        (FORMAT_KEY, FORMAT_VERSION, "string"),
        (
            LAYOUT_KEY,
            json.dumps(
                {
                    **plan.layout,
                    "output_dtype": output_dtype,
                    "shared_dtype": shared_dtype,
                    "router_dtype": router_dtype,
                },
                separators=(",", ":"),
            ),
            "string",
        ),
        ("hosoforge.source_architecture", info.arch, "string"),
        ("hosoforge.top_k", list(plan.top_k), "array:i32"),
        ("hosoforge.layer_types", list(info.layer_types), "array:string"),
        ("hosoforge.vision_tensors", list(plan.vision_tensors), "array:string"),
        ("hosoforge.mmproj_tensors", list(plan.mmproj_tensors), "array:string"),
        ("hosoforge.skip_vision", bool(plan.skip_vision), "bool"),
        ("hosoforge.seed", int(plan.seed), "u32"),
        ("hosoforge.calib_tokens", int(plan.calib_tokens), "u32"),
        ("hosoforge.grouping", plan.grouping, "string"),
        ("hosoforge.router_mode", plan.router_mode, "string"),
        ("hosoforge.router_scale", float(plan.router_scale), "f32"),
        ("hosoforge.shared_fraction", float(plan.shared_fraction), "f32"),
        ("hosoforge.output_dtype", output_dtype, "string"),
        ("hosoforge.shared_dtype", shared_dtype, "string"),
        ("hosoforge.router_dtype", router_dtype, "string"),
    ]
    if info.sliding_window is not None:
        overrides.append(
            (A + "attention.sliding_window", int(info.sliding_window), "u32")
        )
    writer_overrides = {k: (v, ty) for k, v, ty in overrides}
    for key, (value, ty) in writer_overrides.items():
        writer.set_meta(key, value, ty)


def build_convert_writer(
    reader: GGUFReader,
    plan: ConversionPlan,
    *,
    output_dtype: str,
    shared_dtype: str,
    router_dtype: str = "F32",
    mmproj_reader: GGUFReader | None = None,
    tracker: MemoryTracker | None = None,
) -> GGUFWriter:
    writer = GGUFWriter(alignment=reader.alignment)
    _write_metadata(writer, reader, plan, output_dtype, shared_dtype, router_dtype)
    info = plan.info
    dense_names: set[str] = set()
    for l in range(info.n_layers):
        dense_names.update(info.ffn_names(l))
    existing = set()
    for ti in reader.tensor_infos:
        existing.add(ti.name)
        if ti.name in dense_names:
            continue
        writer.add_raw_tensor(
            ti.name, ti.shape, ti.type_name, reader.path, reader.data_start + ti.offset
        )
    if mmproj_reader is not None:
        for key, value in mmproj_reader.metadata.items():
            if (
                key.startswith(("clip.", "mmproj.", "vision."))
                and key not in writer.metadata
            ):
                writer.set_meta(key, value, mmproj_reader.meta_types.get(key))
        for ti in mmproj_reader.tensor_infos:
            name = ti.name
            while name in existing or name in dense_names:
                name = "mmproj." + name
            existing.add(name)
            writer.add_raw_tensor(
                name,
                ti.shape,
                ti.type_name,
                mmproj_reader.path,
                mmproj_reader.data_start + ti.offset,
            )
            if name not in plan.mmproj_tensors:
                plan.mmproj_tensors.append(name)
    cache = _DensePayloadCache(
        reader, plan, output_dtype, shared_dtype, router_dtype, tracker
    )
    n_embd = info.n_embd
    e_count = plan.experts
    for l in range(info.n_layers):
        lp = plan.layers[l]
        width = lp.partition.shared_width
        pad = lp.partition.padded_width
        sh_names = shared_names(l)
        for name, shape in zip(sh_names, shared_shapes(n_embd, width)):
            writer.add_tensor(
                name, shape, shared_dtype, lambda n=name, layer=l: cache.get(n, layer)
            )
        rname = router_name(l)
        writer.add_tensor(
            rname,
            [n_embd, e_count],
            router_dtype,
            lambda n=rname, layer=l: cache.get(n, layer),
        )
        for name, shape in zip(
            expert_fused_names(l), expert_fused_shapes(n_embd, pad, e_count)
        ):
            writer.add_tensor(
                name, shape, output_dtype, lambda n=name, layer=l: cache.get(n, layer)
            )
    return writer


def convert_model(
    src_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    plan: ConversionPlan | None = None,
    reader: GGUFReader | None = None,
    info: ArchInfo | None = None,
    config: str | pathlib.Path | None = None,
    experts: int = 8,
    top_k: int | str | list[int] = 2,
    shared_fraction: float = 0.10,
    shared_expert_width: int | None = None,
    grouping: str = "activation",
    utilization_budget: int | None = None,
    min_k: int = 1,
    max_k: int | None = None,
    calib: str | pathlib.Path | None = None,
    calib_stats: str | pathlib.Path | None = None,
    max_calib_tokens: int = 128,
    router_mode: str = "analytical",
    router_scale: float = 1.0,
    seed: int = 0,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    act_tau: float = DEFAULT_ACT_TAU,
    skip_vision: bool | None = None,
    mmproj: str | pathlib.Path | None = None,
    output_dtype: str = "auto",
    shared_dtype: str | None = None,
    router_dtype: str = "F32",
    budget_bytes: int | None = None,
    max_dtype: str = "BF16",
    strict_proof: bool = False,
    max_quant_mse: float = 1e-2,
    emit_lora_config: str | pathlib.Path | None = None,
    save_calib_stats_path: str | pathlib.Path | None = None,
    report_memory: bool = False,
    tracker: MemoryTracker | None = None,
    force: bool = False,
    backend: str = "numpy",
) -> dict[str, t.Any]:
    src_path = pathlib.Path(src_path)
    out_path = pathlib.Path(out_path)
    if out_path.resolve() == src_path.resolve():
        raise ArchitectureError("output path must differ from the source GGUF")
    if out_path.exists() and not force:
        raise FileExistsError(f"output exists: {out_path} (use --force to overwrite)")
    own_reader = False
    if reader is None:
        reader = GGUFReader(src_path)
        own_reader = True
    mm_reader: GGUFReader | None = None
    tmp_path: str | None = None
    tracker = tracker or MemoryTracker()
    try:
        if info is None:
            info = detect_architecture(reader, config=config)
        mm_tensors: list[str] = []
        if mmproj is not None:
            mm_reader = GGUFReader(mmproj)
            existing_names = {ti.name for ti in reader.tensor_infos}
            for ti in mm_reader.tensor_infos:
                name = ti.name
                while name in existing_names:
                    name = "mmproj." + name
                existing_names.add(name)
                mm_tensors.append(name)
        if plan is None:
            plan = build_plan(
                reader,
                info,
                src_path=src_path,
                experts=experts,
                top_k=top_k,
                shared_fraction=shared_fraction,
                shared_expert_width=shared_expert_width,
                grouping=grouping,
                utilization_budget=utilization_budget,
                min_k=min_k,
                max_k=max_k,
                calib=calib,
                calib_stats=calib_stats,
                max_calib_tokens=max_calib_tokens,
                router_mode=router_mode,
                router_scale=router_scale,
                seed=seed,
                sketch_dim=sketch_dim,
                act_tau=act_tau,
                skip_vision=skip_vision,
                mmproj_tensors=mm_tensors,
                tracker=tracker,
                backend=backend,
            )
        else:
            plan.mmproj_tensors = list(mm_tensors)
        out_dt = (
            _source_ffn_dtype(reader, info) if output_dtype == "auto" else output_dtype
        )
        if out_dt not in ("F32", "F16", "BF16", "Q8_0", "Q4_0", "Q2_0"):
            raise ArchitectureError(f"unsupported output dtype {out_dt!r}")
        sh_dt = (
            shared_dtype
            if shared_dtype is not None
            else (out_dt if out_dt in ("Q8_0", "BF16", "F16", "F32") else "Q8_0")
        )
        # Shared / routed expert encoding needs block alignment along the input dimension.
        for dt_name, dt in (("output", out_dt), ("shared", sh_dt)):
            if dt in ("Q8_0", "Q4_0") and (info.n_embd % 32):
                raise ArchitectureError(
                    f"{dt_name} dtype {dt} needs n_embd % 32 == 0, got {info.n_embd}"
                )
            if dt == "Q2_0" and (info.n_embd % 64):
                raise ArchitectureError(
                    f"{dt_name} dtype Q2_0 needs n_embd % 64 == 0, got {info.n_embd}"
                )
        if sh_dt not in ("Q8_0", "BF16", "F16", "F32"):
            raise ArchitectureError(
                f"shared dtype {sh_dt!r} must be Q8_0, BF16, F16 or F32"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            prefix=out_path.name + ".", suffix=".tmp", dir=str(out_path.parent)
        )
        os.close(fd)
        # Stage 1: exact F32 MoE intermediate for the hard pre-quantization proof gate.
        writer = build_convert_writer(
            reader,
            plan,
            output_dtype="F32",
            shared_dtype="F32",
            router_dtype="F32",
            mmproj_reader=mm_reader,
            tracker=tracker,
        )
        writer.write(tmp_path, validate=True)
        from .schema import assert_qwen35moe_meta, read_layout, validate_moe_tensors

        with GGUFReader(tmp_path) as tmp_reader:
            tmp_layout = read_layout(tmp_reader)
            problems = validate_moe_tensors(
                tmp_reader, tmp_layout
            ) + assert_qwen35moe_meta(tmp_reader, tmp_layout)
            if problems:
                raise ArchitectureError(
                    "output validation failed before proof: " + "; ".join(problems[:8])
                )
        proof = exact_proof(src_path, tmp_path, seed=seed, info=info)
        if not proof["passed"]:
            bad = [x["layer"] for x in proof["layers"] if not x["passed"]]
            raise ProofError(
                f"exact reconstruction proof failed before quantization on layers {bad[:8]}; "
                f"max_abs_err {proof['aggregate']['max_abs_err']:.3g}, rel_err {proof['aggregate']['rel_err']:.3g}"
            )
        allocation_report = None
        needs_quant = not (
            out_dt == "F32"
            and sh_dt == "F32"
            and router_dtype == "F32"
            and budget_bytes is None
        )
        if needs_quant:
            alloc_max = max_dtype
            if output_dtype != "auto":
                alloc_max = out_dt
            allocation_report = allocate_file(
                tmp_path,
                budget_bytes=None if budget_bytes is None else int(budget_bytes),
                shared_dtype=sh_dt,
                max_dtype=alloc_max,
                strict_proof=strict_proof,
                max_quant_mse=max_quant_mse,
                seed=seed,
                tracker=tracker,
            )
            allocation_report["path"] = str(out_path)
            hist = allocation_report.get("dtype_histogram", {})
            actual_out = (
                next(iter(hist)) if len(hist) == 1 else ("mixed" if hist else out_dt)
            )
            out_dt = actual_out
        os.replace(tmp_path, out_path)
        tmp_path = None
        lora_cfg = None
        if emit_lora_config is not None:
            lora_cfg = write_lora_config(
                emit_lora_config, info.n_layers, source_arch=info.arch, seed=seed
            )
        if save_calib_stats_path is not None:
            save_calibration_stats(plan.calibration, save_calib_stats_path)
        report = plan.plan_report(tracker if report_memory else tracker)
        report.update(
            {
                "format": "hosoforge.convert.v1",
                "output": str(out_path),
                "output_bytes": int(out_path.stat().st_size),
                "output_dtype": out_dt,
                "shared_dtype": sh_dt,
                "router_dtype": router_dtype,
                "tensors_written": len(writer.tensors),
                "proof": proof,
                "lora_config": str(emit_lora_config)
                if emit_lora_config is not None
                else None,
                "lora_config_data": lora_cfg,
                "allocation": allocation_report,
            }
        )
        if not report_memory:
            report["memory"] = tracker.report()
        return report
    finally:
        if mm_reader is not None:
            mm_reader.close()
        if own_reader:
            reader.close()
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
