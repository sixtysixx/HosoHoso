"""Exhaustive oracle upper-bound benchmark versus the configured router."""

from __future__ import annotations

import itertools
import math
import pathlib
import time
import typing as t

import numpy as np

from .gguf_io import GGUFReader
from .router import router_logits, select_top_k
from .schema import read_experts, read_layout, read_router, read_shared

MAX_ORACLE_COMBINATIONS = 50000


class OracleError(ValueError):
    """Oracle evaluation cannot run for the requested topology."""


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _expert_outputs(
    wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, x: np.ndarray
) -> np.ndarray:
    g = x @ wg.T
    u = x @ wu.T
    return (_silu(g) * u) @ wd.T


def _metrics(out: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    diff = out - ref
    mse = float(np.mean(diff * diff)) if diff.size else 0.0
    na = float(np.linalg.norm(out))
    nb = float(np.linalg.norm(ref))
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = float(np.sum(out * ref) / (na * nb))
    return mse, cos


def _agreement(
    selected_a: list[list[int]], selected_b: list[list[int]]
) -> dict[str, float]:
    n = max(len(selected_a), 1)
    exact = 0
    jacc = 0.0
    for a, b in zip(selected_a, selected_b):
        sa, sb = set(a), set(b)
        if sa == sb:
            exact += 1
        union = sa | sb
        jacc += (len(sa & sb) / len(union)) if union else 1.0
    return {"exact_match": exact / n, "jaccard": jacc / n}


def evaluate_oracle(
    moe_path: str | pathlib.Path,
    *,
    tokens: int = 128,
    compare: bool = True,
    seed: int = 0,
    max_combinations: int = MAX_ORACLE_COMBINATIONS,
) -> dict[str, t.Any]:
    """Evaluate exhaustive top-k oracle selection and optionally the configured router.

    Test hidden states are deterministic seeded vectors of shape [tokens, n_embd]
    (the MoE GGUF alone defines the dense reference as shared + all experts).
    """
    if tokens < 1:
        raise OracleError(f"tokens must be >= 1, got {tokens}")
    path = pathlib.Path(moe_path)
    reader = GGUFReader(path)
    t_start = time.perf_counter()
    try:
        layout = read_layout(reader)
        n_layers = int(layout["n_layers"])
        n_embd = int(layout["n_embd"])
        e_count = int(layout["n_experts"])
        top_ks = [int(x) for x in layout["top_k"]]
        rng_x = np.random.default_rng(np.random.SeedSequence([int(seed), 0x0ACE, 0x11]))
        layers_report: list[dict[str, t.Any]] = []
        agg_oracle_se = 0.0
        agg_analytical_se = 0.0
        agg_count = 0
        agg_oracle_dot = agg_an_dot = 0.0
        agg_oracle_n2 = agg_an_n2 = agg_ref_n2 = 0.0
        total_oracle_ms = 0.0
        total_an_ms = 0.0
        total_ffn_ms = 0.0
        exact_num = 0.0
        jacc_num = 0.0
        agreement_tokens = 0
        for l in range(n_layers):
            k = top_ks[l]
            if not (1 <= k <= e_count):
                raise OracleError(f"layer {l}: top_k {k} outside [1, {e_count}]")
            combos_count = math.comb(e_count, k)
            if combos_count > max_combinations:
                raise OracleError(
                    f"layer {l}: C({e_count},{k}) = {combos_count} exceeds oracle limit {max_combinations}"
                )
            t0 = time.perf_counter()
            x = rng_x.standard_normal((tokens, n_embd))
            swg, swu, swd = read_shared(reader, l, layout)
            eg, eu, ed = read_experts(reader, l, layout)
            router = read_router(reader, l, layout)
            shared_out = _expert_outputs(
                swg.astype(np.float64),
                swu.astype(np.float64),
                swd.astype(np.float64),
                x,
            )
            exp_outs = np.empty((e_count, tokens, n_embd), dtype=np.float64)
            for e in range(e_count):
                exp_outs[e] = _expert_outputs(
                    eg[e].astype(np.float64),
                    eu[e].astype(np.float64),
                    ed[e].astype(np.float64),
                    x,
                )
            ref = shared_out + np.sum(exp_outs, axis=0)
            ffn_ms = (time.perf_counter() - t0) * 1000.0
            combos = list(itertools.combinations(range(e_count), k))
            # Exhaustive per-token selection minimizing MSE against the dense reference.
            t1 = time.perf_counter()
            combo_idx = np.asarray(combos, dtype=np.int64)
            combo_sum = np.sum(exp_outs[combo_idx], axis=1)  # [C, T, D]
            pred = shared_out[None, :, :] + combo_sum
            diff = pred - ref[None, :, :]
            mse_combos = np.mean(diff * diff, axis=2)  # [C, T]
            best_combo = np.argmin(
                mse_combos, axis=0
            )  # ties choose first (lexicographic)
            oracle_sel = [sorted(combos[int(b)]) for b in best_combo]
            oracle_out = pred[best_combo, np.arange(tokens), :]
            oracle_ms = (time.perf_counter() - t1) * 1000.0
            oracle_mse, oracle_cos = _metrics(oracle_out, ref)
            layer_entry: dict[str, t.Any] = {
                "layer": l,
                "top_k": k,
                "combinations": combos_count,
                "oracle": {"mse": oracle_mse, "cosine_similarity": oracle_cos},
                "runtime_ms": {
                    "ffn_compute": ffn_ms,
                    "oracle_selection": oracle_ms,
                    "analytical": 0.0,
                },
            }
            oracle_se = float(np.sum((oracle_out - ref) ** 2))
            agg_oracle_se += oracle_se
            agg_oracle_dot += float(np.sum(oracle_out * ref))
            agg_oracle_n2 += float(np.sum(oracle_out * oracle_out))
            agg_ref_n2 += float(np.sum(ref * ref))
            agg_count += int(ref.size)
            total_ffn_ms += ffn_ms
            total_oracle_ms += oracle_ms
            if compare:
                t2 = time.perf_counter()
                logits = router_logits(x, router)
                an_sel = select_top_k(logits, k)
                tok_idx = np.arange(tokens)[:, None]
                an_out = shared_out + np.sum(exp_outs[an_sel, tok_idx], axis=1)
                an_ms = (time.perf_counter() - t2) * 1000.0
                an_mse, an_cos = _metrics(an_out, ref)
                agreement = _agreement(an_sel, oracle_sel)
                rel_gap = (
                    0.0
                    if oracle_mse <= 1e-30
                    else max(0.0, (an_mse - oracle_mse) / oracle_mse * 100.0)
                )
                layer_entry["analytical"] = {"mse": an_mse, "cosine_similarity": an_cos}
                layer_entry["relative_gap_pct"] = rel_gap
                layer_entry["top_k_agreement"] = agreement
                layer_entry["runtime_ms"]["analytical"] = an_ms
                total_an_ms += an_ms
                agg_analytical_se += float(np.sum((an_out - ref) ** 2))
                agg_an_dot += float(np.sum(an_out * ref))
                agg_an_n2 += float(np.sum(an_out * an_out))
                exact_num += agreement["exact_match"] * tokens
                jacc_num += agreement["jaccard"] * tokens
                agreement_tokens += tokens
            layers_report.append(layer_entry)
        oracle_mse_all = agg_oracle_se / max(agg_count, 1)
        oracle_cos_all = (
            1.0
            if not agg_oracle_n2 or not agg_ref_n2
            else (agg_oracle_dot / float(np.sqrt(agg_oracle_n2) * np.sqrt(agg_ref_n2)))
        )
        aggregate: dict[str, t.Any] = {
            "oracle": {"mse": oracle_mse_all, "cosine_similarity": oracle_cos_all},
        }
        if compare:
            an_mse_all = agg_analytical_se / max(agg_count, 1)
            an_cos_all = (
                1.0
                if not agg_an_n2 or not agg_ref_n2
                else (agg_an_dot / float(np.sqrt(agg_an_n2) * np.sqrt(agg_ref_n2)))
            )
            gap = (
                0.0
                if oracle_mse_all <= 1e-30
                else max(0.0, (an_mse_all - oracle_mse_all) / oracle_mse_all * 100.0)
            )
            aggregate["analytical"] = {
                "mse": an_mse_all,
                "cosine_similarity": an_cos_all,
            }
            aggregate["relative_gap_pct"] = gap
            aggregate["top_k_agreement"] = {
                "exact_match": exact_num / max(agreement_tokens, 1),
                "jaccard": jacc_num / max(agreement_tokens, 1),
            }
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "format": "hosoforge.oracle.v1",
            "model": str(path),
            "tokens": int(tokens),
            "seed": int(seed),
            "expert_count": e_count,
            "top_k": top_ks,
            "compare": bool(compare),
            "aggregate": aggregate,
            "layers": layers_report,
            "runtime_ms": {
                "total": total_ms,
                "ffn_compute": total_ffn_ms,
                "oracle_selection": total_oracle_ms,
                "analytical": total_an_ms,
            },
        }
    finally:
        reader.close()
