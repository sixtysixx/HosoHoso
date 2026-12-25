"""Exact reconstruction proof and post-quantization drift reporting."""

from __future__ import annotations

import pathlib
import typing as t

import numpy as np

from .arch import ArchInfo, detect_architecture, validate_source_tensors
from .gguf_io import GGUFReader
from .schema import read_experts, read_layout, read_shared


class ProofError(RuntimeError):
    """Exact reconstruction or strict quantization proof failed."""


def _ffn(
    gate: np.ndarray, up: np.ndarray, down: np.ndarray, x: np.ndarray
) -> np.ndarray:
    g = x @ gate.T
    u = x @ up.T
    act = (g / (1.0 + np.exp(-g))) * u
    return act @ down.T


def dense_ffn_output(
    reader: GGUFReader, info: ArchInfo, layer: int, x: np.ndarray
) -> np.ndarray:
    gname, uname, dname = info.ffn_names(layer)
    wg = reader.read_matrix_f32(gname).astype(np.float64)
    wu = reader.read_matrix_f32(uname).astype(np.float64)
    wd = reader.read_matrix_f32(dname).astype(np.float64)
    return _ffn(wg, wu, wd, x)


def moe_all_output(
    reader: GGUFReader, layout: dict[str, t.Any], layer: int, x: np.ndarray
) -> np.ndarray:
    wg, wu, wd = read_shared(reader, layer, layout)
    out = _ffn(wg.astype(np.float64), wu.astype(np.float64), wd.astype(np.float64), x)
    eg, eu, ed = read_experts(reader, layer, layout)
    for e in range(eg.shape[0]):
        out = out + _ffn(
            eg[e].astype(np.float64),
            eu[e].astype(np.float64),
            ed[e].astype(np.float64),
            x,
        )
    return out


def _rel_error(err: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    max_abs = float(np.max(np.abs(err))) if err.size else 0.0
    denom = float(np.max(np.abs(ref))) if ref.size else 0.0
    if denom == 0.0:
        rel = 0.0 if max_abs == 0.0 else float("inf")
    else:
        rel = max_abs / denom
    return max_abs, rel


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def exact_proof(
    src_path: str | pathlib.Path,
    moe_path: str | pathlib.Path,
    *,
    seed: int = 0,
    samples: int = 8,
    tol: float = 1e-6,
    rtol: float = 1e-5,
    info: ArchInfo | None = None,
) -> dict[str, t.Any]:
    """Compare every layer's dense FFN against shared + all routed experts.

    Both sides are evaluated in float64 on deterministic test hidden states.  A
    layer passes only when max_abs_err <= tol and rel_err <= rtol.
    """
    src = GGUFReader(src_path)
    moe = GGUFReader(moe_path)
    try:
        if info is None:
            info = detect_architecture(src)
        validate_source_tensors(src, info)
        layout = read_layout(moe)
        structural_errors: list[str] = []
        if int(layout["n_layers"]) != info.n_layers:
            structural_errors.append(
                f"layer count {layout['n_layers']} != dense {info.n_layers}"
            )
        if int(layout["n_embd"]) != info.n_embd:
            structural_errors.append(
                f"n_embd {layout['n_embd']} != dense {info.n_embd}"
            )
        if int(layout["n_ff"]) != info.n_ff:
            structural_errors.append(f"n_ff {layout['n_ff']} != dense {info.n_ff}")
        layers: list[dict[str, t.Any]] = []
        overall_max = 0.0
        overall_rel = 0.0
        overall_mse_sum = 0.0
        overall_count = 0
        overall_dot = 0.0
        overall_ref2 = 0.0
        overall_moe2 = 0.0
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xE7AC]))
        for l in range(min(info.n_layers, int(layout["n_layers"]))):
            try:
                x = rng.standard_normal((samples, info.n_embd)).astype(np.float64)
                dense = dense_ffn_output(src, info, l, x)
                moe_out = moe_all_output(moe, layout, l, x)
            except Exception as exc:  # noqa: BLE001 - a malformed tensor is a proof failure
                structural_errors.append(f"layer {l}: {exc}")
                layers.append(
                    {
                        "layer": l,
                        "max_abs_err": 1e30,
                        "rel_err": 1e30,
                        "mse": 1e30,
                        "cosine_similarity": 0.0,
                        "passed": False,
                        "error": str(exc),
                    }
                )
                overall_max = 1e30
                overall_rel = 1e30
                continue
            err = moe_out - dense
            max_abs, rel = _rel_error(err, dense)
            se = float(np.sum(err * err))
            count = int(err.size)
            mse = se / max(count, 1)
            coverage_ok = (
                int(layout["shared_widths"][l])
                + sum(int(c) for c in layout["routed_counts"][l])
                == info.n_ff
            )
            if not coverage_ok:
                structural_errors.append(
                    f"layer {l}: shared width + routed counts != dense n_ff {info.n_ff}"
                )
            passed = bool(max_abs <= tol and rel <= rtol and coverage_ok)
            layers.append(
                {
                    "layer": l,
                    "max_abs_err": max_abs,
                    "rel_err": rel,
                    "mse": mse,
                    "cosine_similarity": _cosine(moe_out, dense),
                    "passed": passed,
                }
            )
            overall_max = max(overall_max, max_abs)
            overall_rel = max(overall_rel, rel)
            overall_mse_sum += se
            overall_count += count
            overall_dot += float(np.sum(moe_out * dense))
            overall_ref2 += float(np.sum(dense * dense))
            overall_moe2 += float(np.sum(moe_out * moe_out))
        denom = float(np.sqrt(overall_ref2) * np.sqrt(overall_moe2))
        overall_cos = 1.0 if denom == 0.0 else overall_dot / denom
        passed_all = (
            not structural_errors
            and all(x["passed"] for x in layers)
            and len(layers) == info.n_layers
        )
        return {
            "format": "hosoforge.proof.v1",
            "source": str(src_path),
            "moe": str(moe_path),
            "seed": int(seed),
            "samples_per_layer": int(samples),
            "tol": float(tol),
            "rtol": float(rtol),
            "passed": bool(passed_all),
            "structural_errors": structural_errors,
            "aggregate": {
                "max_abs_err": overall_max,
                "rel_err": overall_rel,
                "mse": overall_mse_sum / max(overall_count, 1),
                "cosine_similarity": overall_cos,
                "passed": bool(passed_all),
            },
            "layers": layers,
        }
    finally:
        src.close()
        moe.close()
