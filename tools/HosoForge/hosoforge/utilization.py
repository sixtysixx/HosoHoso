"""Spectral-MoE heterogeneous per-layer top-k allocation."""

from __future__ import annotations

import typing as t

import numpy as np

from .calib import LayerStats


class UtilizationError(ValueError):
    """Invalid top-k or utilization budget."""


def layer_entropy(stats: LayerStats) -> dict[str, float]:
    """Normalised entropy over the neuron energy (mean_abs^2) distribution."""
    energy = np.asarray(stats.energy(), dtype=np.float64)
    energy = np.clip(energy, 0.0, None)
    total = float(energy.sum())
    n = energy.size
    if total <= 0 or n <= 1:
        return {"entropy": 0.0, "entropy_raw": 0.0, "normalized_entropy": 0.0}
    p = energy / total
    nz = p[p > 0]
    h = float(-np.sum(nz * np.log(nz)))
    h_norm = h / float(np.log(n))
    return {"entropy": h_norm, "entropy_raw": h, "normalized_entropy": h_norm}


def parse_top_k(
    value: int | str | list[int], n_layers: int, n_experts: int
) -> list[int]:
    """Accept a scalar, comma-separated vector or list for --top-k."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace(" ", ",").split(",") if p.strip()]
        vals = [int(p) for p in parts]
    elif isinstance(value, (list, tuple)):
        vals = [int(v) for v in value]
    else:
        vals = [int(value)]
    if len(vals) == 1:
        vals = vals * n_layers
    if len(vals) != n_layers:
        raise UtilizationError(
            f"top-k vector has {len(vals)} entries, expected 1 or {n_layers}"
        )
    for i, k in enumerate(vals):
        if not (1 <= k <= n_experts):
            raise UtilizationError(f"top_k[{i}] = {k} is outside [1, {n_experts}]")
    return vals


def allocate_layer_top_k(
    entropies: list[float],
    total_budget: int,
    *,
    min_k: int = 1,
    max_k: int,
) -> list[int]:
    """Allocate integer top_k slots proportional to per-layer entropy.

    Uses floor quotas followed by largest-remainder adjustment while clamping to
    [min_k, max_k].  The returned slots always sum to total_budget when
    min_k * L <= total_budget <= max_k * L.
    """
    l_count = len(entropies)
    budget = int(total_budget)
    if l_count == 0:
        raise UtilizationError("no layers")
    if not (1 <= min_k <= max_k):
        raise UtilizationError(f"invalid top-k bounds [{min_k}, {max_k}]")
    if budget < min_k * l_count or budget > max_k * l_count:
        raise UtilizationError(
            f"utilization budget {budget} is outside [{min_k * l_count}, {max_k * l_count}] "
            f"for {l_count} layers with top_k in [{min_k}, {max_k}]"
        )
    h = np.asarray(entropies, dtype=np.float64)
    h = np.clip(h, 0.0, None)
    if float(h.sum()) <= 0:
        weights = np.full(l_count, 1.0 / l_count)
    else:
        weights = h / float(h.sum())
    quota = budget * weights
    alloc = np.floor(quota).astype(np.int64)
    alloc = np.clip(alloc, min_k, max_k)
    # Adjust to the exact budget, largest fractional remainder first.
    guard = 0
    while int(alloc.sum()) < budget and guard < budget * l_count + 1000:
        guard += 1
        candidates = np.flatnonzero(alloc < max_k)
        if candidates.size == 0:
            break
        # Pick the largest (quota - alloc), ties by lower layer index.
        score = quota[candidates] - alloc[candidates]
        best = int(candidates[int(np.argmax(score))])
        alloc[best] += 1
    while int(alloc.sum()) > budget and guard < budget * l_count + 1000:
        guard += 1
        candidates = np.flatnonzero(alloc > min_k)
        if candidates.size == 0:
            break
        score = alloc[candidates] - quota[candidates]
        worst = int(candidates[int(np.argmax(score))])
        alloc[worst] -= 1
    if int(alloc.sum()) != budget:
        raise UtilizationError("failed to allocate the exact utilization budget")
    return [int(x) for x in alloc]


def plan_utilization(
    layer_stats: list[LayerStats],
    *,
    top_k: int | str | list[int] = 2,
    n_experts: int = 8,
    utilization_budget: int | None = None,
    min_k: int = 1,
    max_k: int | None = None,
    entropy_override: list[float] | None = None,
) -> dict[str, t.Any]:
    """Return the per-layer top_k vector, entropy values and allocation report."""
    max_k = n_experts if max_k is None else int(max_k)
    ent = [layer_entropy(s) for s in layer_stats]
    entropies = (
        [e["entropy"] for e in ent]
        if entropy_override is None
        else list(entropy_override)
    )
    if utilization_budget is not None:
        ks = allocate_layer_top_k(
            entropies, int(utilization_budget), min_k=min_k, max_k=max_k
        )
    else:
        ks = parse_top_k(top_k, len(layer_stats), n_experts)
        if min_k > 1 or max_k < n_experts:
            for k in ks:
                if not (min_k <= k <= max_k):
                    raise UtilizationError(f"top_k {k} is outside [{min_k}, {max_k}]")
    return {
        "top_k": ks,
        "top_k_sum": int(sum(ks)),
        "utilization_budget": None
        if utilization_budget is None
        else int(utilization_budget),
        "min_k": int(min_k),
        "max_k": int(max_k),
        "layers": [
            {
                "layer": i,
                "entropy": float(entropies[i]),
                "top_k": int(ks[i]),
                "sliding_window": None,
                "entropy_raw": float(ent[i]["entropy_raw"]),
            }
            for i in range(len(ks))
        ],
    }
