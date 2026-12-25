"""Shared-expert extraction and balanced neuron partitioning."""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np

from .calib import LayerStats

SHARED_ALIGN_DEFAULT = 32
GROUPINGS = ("activation", "norm", "contiguous")


class PartitionError(ValueError):
    """Invalid partitioning parameters."""


@dataclasses.dataclass
class LayerPartition:
    layer: int
    shared_indices: np.ndarray  # sorted dense neuron indices
    expert_indices: list[np.ndarray]  # each sorted dense neuron indices; length E
    expert_counts: list[int]  # actual neuron counts (balanced, differ by <= 1)
    padded_width: int  # max(expert_counts); tensor row width with zero padding
    grouping: str
    feature_dim: int

    @property
    def n_experts(self) -> int:
        return len(self.expert_indices)

    @property
    def shared_width(self) -> int:
        return int(self.shared_indices.size)

    def to_summary(self) -> dict[str, t.Any]:
        return {
            "layer": self.layer,
            "grouping": self.grouping,
            "shared_width": self.shared_width,
            "expert_counts": list(self.expert_counts),
            "padded_width": self.padded_width,
            "feature_dim": self.feature_dim,
            "total_neurons": self.shared_width + int(sum(self.expert_counts)),
        }


def resolve_shared_width(
    n_ff: int,
    n_experts: int,
    shared_fraction: float = 0.10,
    shared_expert_width: int | None = None,
    alignment: int = SHARED_ALIGN_DEFAULT,
) -> int:
    """Choose the always-active shared expert width.

    Explicit ``--shared-expert-width`` is used as given.  Otherwise the width is
    ``round(shared_fraction * n_ff)`` rounded to a quantization block alignment
    (32 values when the FFN is large enough, otherwise the largest divisor up to 32).
    """
    if n_experts < 1:
        raise PartitionError("experts must be >= 1")
    if n_ff < n_experts + 1:
        raise PartitionError(
            f"FFN width {n_ff} is too small for {n_experts} routed experts plus a shared expert"
        )
    if shared_expert_width is not None:
        width = int(shared_expert_width)
        if width < 1:
            raise PartitionError("shared-expert-width must be >= 1")
        # Align explicit widths up to the quantization block alignment when possible.
        if alignment > 1 and n_ff >= width + alignment + n_experts:
            width = ((width + alignment - 1) // alignment) * alignment
        if width > n_ff - n_experts:
            raise PartitionError(
                f"shared-expert-width {width} leaves no neuron for each of {n_experts} routed experts (ffn width {n_ff})"
            )
        return width
    if not (0.0 < float(shared_fraction) < 1.0):
        raise PartitionError(
            f"shared-fraction must be in (0, 1), got {shared_fraction}"
        )
    raw = float(shared_fraction) * n_ff
    if alignment > 1 and n_ff >= 2 * alignment + n_experts:
        aligned = int(round(raw / alignment)) * alignment
        if aligned < alignment:
            aligned = alignment
    else:
        aligned = max(1, int(round(raw)))
    # Leave at least one neuron per routed expert.
    max_width = n_ff - n_experts
    while aligned > max_width and aligned > alignment:
        aligned -= alignment
    if aligned > max_width:
        aligned = max(1, max_width)
    return aligned


def extract_shared_indices(freq: np.ndarray, width: int) -> np.ndarray:
    """Top ``width`` neurons by activation frequency; ties choose the lower index."""
    freq = np.asarray(freq, dtype=np.float64)
    n = freq.shape[0]
    if not (1 <= width <= n):
        raise PartitionError(f"shared width {width} is outside [1, {n}]")
    order = np.lexsort((np.arange(n), -freq))
    return np.sort(order[:width]).astype(np.int64)


def _capacities(n: int, n_experts: int) -> np.ndarray:
    base, rem = divmod(n, n_experts)
    cap = np.full(n_experts, base, dtype=np.int64)
    if rem:
        cap[:rem] += 1
    return cap


def balanced_kmeans(
    features: np.ndarray,
    n_experts: int,
    *,
    seed: int = 0,
    max_iter: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced k-means with fixed capacities (each cluster gets floor or ceil(n/E)).

    Returns (labels, centers, counts).  Distances are Euclidean on L2-normalised
    features.  The assignment step sorts all (point, cluster) edges by cost and
    fills each cluster up to its exact capacity, so no cluster can drift.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise PartitionError(f"features must be 2-D, got shape {x.shape}")
    n = x.shape[0]
    if n_experts < 1:
        raise PartitionError("n_experts must be >= 1")
    if n < n_experts:
        raise PartitionError(f"{n} neurons cannot fill {n_experts} experts")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)
    capacities = _capacities(n, n_experts)
    rng = np.random.default_rng(int(seed))
    # k-means++ initialisation with deterministic RNG.
    centers = np.empty((n_experts, x.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    closest = np.sum((x - centers[0]) ** 2, axis=1)
    for e in range(1, n_experts):
        total = float(closest.sum())
        if total <= 0:
            pick = int(rng.integers(0, n))
        else:
            probs = closest / total
            pick = int(rng.choice(n, p=probs))
        centers[e] = x[pick]
        closest = np.minimum(closest, np.sum((x - centers[e]) ** 2, axis=1))
    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(max_iter):
        # cost matrix [n, E]
        diff = x[:, None, :] - centers[None, :, :]
        costs = np.sum(diff * diff, axis=2)
        flat = costs.ravel()
        order = np.argsort(flat, kind="stable")
        rem = capacities.copy()
        new_labels = np.full(n, -1, dtype=np.int64)
        assigned = 0
        for idx in order:
            p = int(idx // n_experts)
            if new_labels[p] != -1:
                continue
            e = int(idx % n_experts)
            if rem[e] == 0:
                continue
            new_labels[p] = e
            rem[e] -= 1
            assigned += 1
            if assigned == n:
                break
        if assigned != n:
            raise PartitionError("balanced assignment failed to fill all capacities")
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for e in range(n_experts):
            mask = labels == e
            if np.any(mask):
                centers[e] = x[mask].mean(axis=0)
    counts = np.bincount(labels, minlength=n_experts).astype(np.int64)
    if not np.array_equal(counts, capacities):
        raise PartitionError("balanced k-means violated capacity constraints")
    return labels, centers, counts


def _partition_by_1d(
    scores: np.ndarray, indices: np.ndarray, n_experts: int
) -> list[np.ndarray]:
    capacities = _capacities(indices.size, n_experts)
    # Stable sorted order by score, then neuron index.
    order = np.lexsort((indices, scores))
    sorted_idx = indices[order]
    out: list[np.ndarray] = []
    start = 0
    for cap in capacities:
        chunk = np.sort(sorted_idx[start : start + int(cap)]).astype(np.int64)
        out.append(chunk)
        start += int(cap)
    return out


def partition_layer(
    stats: LayerStats,
    n_experts: int,
    *,
    grouping: str = "activation",
    shared_fraction: float = 0.10,
    shared_expert_width: int | None = None,
    seed: int = 0,
) -> LayerPartition:
    """Split one layer's FFN neurons into one shared and E balanced routed experts."""
    if grouping not in GROUPINGS:
        raise PartitionError(
            f"unknown grouping {grouping!r}; choose from {', '.join(GROUPINGS)}"
        )
    n_ff = stats.n_ff
    width = resolve_shared_width(n_ff, n_experts, shared_fraction, shared_expert_width)
    shared = extract_shared_indices(stats.freq, width)
    mask = np.ones(n_ff, dtype=bool)
    mask[shared] = False
    remaining = np.flatnonzero(mask).astype(np.int64)
    feats = stats.feature_matrix()
    feature_dim = int(feats.shape[1])
    if grouping == "activation":
        labels, _, _ = balanced_kmeans(
            feats[remaining], n_experts, seed=int(seed) + stats.layer
        )
        experts = [
            np.sort(remaining[labels == e]).astype(np.int64) for e in range(n_experts)
        ]
    elif grouping == "norm":
        scores = np.asarray(stats.contribution, dtype=np.float64)[remaining]
        experts = _partition_by_1d(scores, remaining, n_experts)
    else:  # contiguous
        capacities = _capacities(remaining.size, n_experts)
        experts = []
        start = 0
        for cap in capacities:
            experts.append(
                np.sort(remaining[start : start + int(cap)]).astype(np.int64)
            )
            start += int(cap)
    expected_caps = _capacities(remaining.size, n_experts)
    actual = np.array([e.size for e in experts], dtype=np.int64)
    if grouping in ("activation", "contiguous") and not np.array_equal(
        actual, expected_caps
    ):
        raise PartitionError("expert counts do not match balanced capacities")
    if grouping == "norm" and np.max(actual) - np.min(actual) > 1:
        raise PartitionError("norm grouping produced unbalanced expert counts")
    # Pad the per-expert tensor row width to the 32-value Q8_0/Q4_0 block alignment.
    raw_width = int(max((e.size for e in experts), default=0))
    padded_width = (
        (raw_width + SHARED_ALIGN_DEFAULT - 1) // SHARED_ALIGN_DEFAULT
    ) * SHARED_ALIGN_DEFAULT
    if padded_width < 1:
        padded_width = SHARED_ALIGN_DEFAULT
    return LayerPartition(
        layer=stats.layer,
        shared_indices=shared,
        expert_indices=experts,
        expert_counts=[int(c) for c in actual],
        padded_width=padded_width,
        grouping=grouping,
        feature_dim=feature_dim,
    )


def expert_scores(part: LayerPartition, stats: LayerStats) -> np.ndarray:
    """Sensitivity x activation-frequency score for each routed expert."""
    contrib = np.asarray(stats.contribution, dtype=np.float64)
    freq = np.asarray(stats.freq, dtype=np.float64)
    out = np.empty(part.n_experts, dtype=np.float64)
    for e, idx in enumerate(part.expert_indices):
        if idx.size == 0:
            out[e] = 0.0
        else:
            out[e] = float(np.sum(contrib[idx] * (0.1 + freq[idx])))
    return out
