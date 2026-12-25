"""Analytical, uniform and random router initialisation.

For analytical mode, expert e's router row is the scaled L2-normalised centroid of
its neurons' output directions in the model's residual (router input) space:

    u_j = W_down[:, j] / ||W_down[:, j]||_2
    c_e = sum_{j in e} f_j * c_j * u_j
    W_gate[e, :] = router_scale * c_e / ||c_e||_2

where f_j is the neuron's activation frequency, c_j is its contribution score and
W_down[:, j] is neuron j's downstream column.  The row norm equals ``router_scale``,
which acts as the router logit temperature/scale.  If c_e is zero, a deterministic
unit vector is used.  No gradients are needed.
"""

from __future__ import annotations


import numpy as np

from .calib import LayerStats
from .partition import LayerPartition

ROUTER_MODES = ("analytical", "uniform", "random")


class RouterError(ValueError):
    """Invalid router configuration."""


def _l2_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    fallback = np.zeros_like(x)
    fallback[:, 0] = 1.0
    out = np.divide(x, norms, out=fallback.copy(), where=norms > 0)
    return out


def init_router(
    mode: str,
    part: LayerPartition,
    stats: LayerStats,
    down_matrix: np.ndarray,
    *,
    router_scale: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Return W_gate of shape [E, n_embd] with every row norm equal to router_scale."""
    if mode not in ROUTER_MODES:
        raise RouterError(
            f"unknown router mode {mode!r}; choose from {', '.join(ROUTER_MODES)}"
        )
    if router_scale <= 0:
        raise RouterError(f"router-scale must be positive, got {router_scale}")
    down = np.asarray(down_matrix, dtype=np.float64)  # (n_embd, n_ff)
    n_embd = int(down.shape[0])
    e_count = part.n_experts
    if mode == "uniform":
        rows = np.ones((e_count, n_embd), dtype=np.float64)
    elif mode == "random":
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(part.layer), 0x7A07])
        )
        rows = rng.standard_normal((e_count, n_embd))
    else:
        rows = np.zeros((e_count, n_embd), dtype=np.float64)
        freq = np.asarray(stats.freq, dtype=np.float64)
        contrib = np.asarray(stats.contribution, dtype=np.float64)
        col_norms = np.linalg.norm(down, axis=0)
        unit_down = np.divide(
            down,
            col_norms[None, :],
            out=np.zeros_like(down),
            where=col_norms[None, :] > 0,
        )
        for e, idx in enumerate(part.expert_indices):
            if idx.size == 0:
                continue
            weights = freq[idx] * contrib[idx]
            wsum = float(np.sum(weights))
            if not np.isfinite(wsum) or wsum <= 0:
                weights = np.ones(idx.size, dtype=np.float64)
                wsum = float(idx.size)
            rows[e] = unit_down[:, idx] @ (weights / wsum)
    rows = _l2_rows(rows) * float(router_scale)
    return np.ascontiguousarray(rows, dtype=np.float32)


def router_logits(x: np.ndarray, router_weight: np.ndarray) -> np.ndarray:
    """x: [tokens, n_embd], router_weight: [E, n_embd] -> logits [tokens, E]."""
    return (
        np.asarray(x, dtype=np.float64) @ np.asarray(router_weight, dtype=np.float64).T
    )


def select_top_k(logits: np.ndarray, k: int) -> list[list[int]]:
    """Deterministic top-k expert selection (higher logit, ties choose lower index)."""
    logits = np.atleast_2d(np.asarray(logits, dtype=np.float64))
    e_count = logits.shape[1]
    k = int(k)
    if not (1 <= k <= e_count):
        raise RouterError(f"top_k {k} is outside [1, {e_count}]")
    out: list[list[int]] = []
    for row in logits:
        order = np.lexsort((np.arange(e_count), -row))
        out.append(sorted(int(x) for x in order[:k]))
    return out
