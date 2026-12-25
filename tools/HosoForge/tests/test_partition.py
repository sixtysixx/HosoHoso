from __future__ import annotations

import numpy as np
import pytest

from hosoforge.calib import LayerStats
from hosoforge.partition import (
    PartitionError,
    balanced_kmeans,
    expert_scores,
    extract_shared_indices,
    partition_layer,
    resolve_shared_width,
)
from hosoforge.router import RouterError, init_router, router_logits, select_top_k


def _stats(n_ff: int = 64, seed: int = 0, layer: int = 0) -> LayerStats:
    rng = np.random.default_rng(seed)
    freq = rng.random(n_ff)
    mean_abs = rng.random(n_ff) * 0.5
    max_abs = mean_abs * 2.0
    contrib = mean_abs * rng.random(n_ff)
    coact = rng.standard_normal((n_ff, 8)).astype(np.float32)
    return LayerStats(
        layer, freq, mean_abs, max_abs, contrib, coact=coact, token_count=32
    )


def test_balanced_kmeans_capacity_and_determinism() -> None:
    rng = np.random.default_rng(11)
    feats = rng.standard_normal((53, 5))
    labels, centers, counts = balanced_kmeans(feats, 4, seed=9)
    assert counts.tolist() in (
        [14, 13, 13, 13],
        [13, 14, 13, 13],
        [13, 13, 14, 13],
        [13, 13, 13, 14],
    )
    assert int(np.max(counts) - np.min(counts)) <= 1
    assert int(counts.sum()) == 53
    assert centers.shape == (4, 5)
    labels2, centers2, counts2 = balanced_kmeans(feats, 4, seed=9)
    np.testing.assert_array_equal(labels, labels2)
    np.testing.assert_array_equal(counts, counts2)
    np.testing.assert_allclose(centers, centers2)
    # Different seeds still satisfy the capacity constraint.
    l3, _, c3 = balanced_kmeans(feats, 4, seed=10)
    assert int(c3.max() - c3.min()) <= 1
    assert sorted(c3.tolist()) == [13, 13, 13, 14]


def test_balanced_kmeans_small_and_errors() -> None:
    feats = np.arange(12, dtype=np.float64).reshape(6, 2)
    labels, _, counts = balanced_kmeans(feats, 4, seed=0)
    assert counts.tolist() == [2, 2, 1, 1]
    assert len(labels) == 6
    with pytest.raises(PartitionError):
        balanced_kmeans(feats, 7)
    with pytest.raises(PartitionError):
        balanced_kmeans(np.zeros((4, 2, 1)), 2)
    with pytest.raises(PartitionError):
        balanced_kmeans(feats, 0)


def test_extract_shared_indices_top_frequency_ties() -> None:
    freq = np.array([0.1, 0.9, 0.5, 0.9, 0.2])
    idx = extract_shared_indices(freq, 2)
    # top values 0.9 at index 1 and 3; index 1 wins tie for first, then 3.
    assert idx.tolist() == [1, 3]
    assert extract_shared_indices(freq, 3).tolist() == [1, 2, 3]
    with pytest.raises(PartitionError):
        extract_shared_indices(freq, 0)
    with pytest.raises(PartitionError):
        extract_shared_indices(freq, 6)


def test_resolve_shared_width_default_alignment_and_explicit() -> None:
    assert resolve_shared_width(256, 4, 0.10) == 32
    assert resolve_shared_width(19968, 8, 0.10) == 1984  # 1996.8 rounds to 62*32
    assert resolve_shared_width(256, 4, 0.10, shared_expert_width=64) == 64
    assert resolve_shared_width(256, 4, 0.10, shared_expert_width=40) == 64
    assert resolve_shared_width(16, 2, 0.25) == 4
    with pytest.raises(PartitionError):
        resolve_shared_width(4, 4, 0.10)
    with pytest.raises(PartitionError):
        resolve_shared_width(256, 4, 1.2)
    with pytest.raises(PartitionError):
        resolve_shared_width(256, 4, 0.1, shared_expert_width=253)


def test_partition_layer_coverage_balance_and_determinism() -> None:
    stats = _stats(128, seed=2, layer=1)
    part = partition_layer(
        stats, 4, grouping="activation", shared_fraction=0.10, seed=5
    )
    assert part.shared_width == 32  # aligned default
    assert sum(part.expert_counts) + part.shared_width == stats.n_ff
    assert max(part.expert_counts) - min(part.expert_counts) <= 1
    assert sum(part.expert_counts) == 96
    assert part.expert_counts == [24, 24, 24, 24]
    assert part.padded_width == 32
    all_idx = np.concatenate([part.shared_indices, *part.expert_indices])
    assert sorted(all_idx.tolist()) == list(range(128))
    assert all(np.all(np.diff(e) > 0) for e in part.expert_indices)
    # Shared neurons are the highest-frequency ones.
    assert np.all(
        stats.freq[part.shared_indices] >= np.min(stats.freq[part.shared_indices])
    )
    top = np.sort(np.argsort(-stats.freq, kind="stable")[:32])
    np.testing.assert_array_equal(part.shared_indices, top)
    part2 = partition_layer(
        stats, 4, grouping="activation", shared_fraction=0.10, seed=5
    )
    for a, b in zip(part.expert_indices, part2.expert_indices):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("grouping", ["norm", "contiguous"])
def test_partition_groupings_balance_and_cover(grouping: str) -> None:
    stats = _stats(100, seed=4, layer=0)
    part = partition_layer(stats, 3, grouping=grouping, shared_fraction=0.10, seed=1)
    assert sum(part.expert_counts) + part.shared_width == stats.n_ff
    assert max(part.expert_counts) - min(part.expert_counts) <= 1
    assert part.padded_width % 32 == 0
    assert part.grouping == grouping
    all_idx = np.sort(np.concatenate([part.shared_indices, *part.expert_indices]))
    assert all_idx.tolist() == list(range(100))
    with pytest.raises(PartitionError):
        partition_layer(stats, 3, grouping="bogus")


def test_partition_layer_explicit_shared_width_and_scores() -> None:
    stats = _stats(256, seed=8, layer=0)
    part = partition_layer(
        stats, 8, grouping="contiguous", shared_expert_width=64, seed=0
    )
    assert part.shared_width == 64
    assert sum(part.expert_counts) == 192
    assert all(c == 24 for c in part.expert_counts)
    scores = expert_scores(part, stats)
    assert scores.shape == (8,)
    assert np.all(scores > 0)
    # More neurons or larger contribution gives a larger score.
    alt = _stats(256, seed=8, layer=0)
    alt.contribution = alt.contribution * 2
    np.testing.assert_allclose(expert_scores(part, alt), scores * 2)


def test_router_modes_norms_and_determinism() -> None:
    stats = _stats(128, seed=3, layer=0)
    part = partition_layer(stats, 4, shared_fraction=0.10, seed=1)
    rng = np.random.default_rng(0)
    down = rng.standard_normal((128, 128)).astype(np.float32)
    analytical = init_router("analytical", part, stats, down, router_scale=2.5, seed=0)
    assert analytical.shape == (4, 128)
    np.testing.assert_allclose(np.linalg.norm(analytical, axis=1), 2.5, rtol=1e-6)
    uniform = init_router("uniform", part, stats, down, router_scale=1.5)
    np.testing.assert_allclose(np.linalg.norm(uniform, axis=1), 1.5, rtol=1e-6)
    np.testing.assert_allclose(
        uniform / 1.5, np.ones_like(uniform) / np.sqrt(128), rtol=1e-6
    )
    r1 = init_router("random", part, stats, down, router_scale=1.0, seed=42)
    r2 = init_router("random", part, stats, down, router_scale=1.0, seed=42)
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_allclose(np.linalg.norm(r1, axis=1), 1.0, rtol=1e-6)
    with pytest.raises(RouterError):
        init_router("bogus", part, stats, down)
    with pytest.raises(RouterError):
        init_router("analytical", part, stats, down, router_scale=0.0)


def test_router_logits_and_topk_ties() -> None:
    weight = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]], dtype=np.float32
    )
    x = np.array([[1.0, 0.0], [2.0, 2.0], [0.0, 0.0]], dtype=np.float32)
    logits = router_logits(x, weight)
    assert logits.shape == (3, 4)
    sel = select_top_k(logits, 2)
    # Row 2 ties all at zero: lower expert indices win.
    assert sel[2] == [0, 1]
    assert len(sel[0]) == 2 and 0 in sel[0]
    with pytest.raises(RouterError):
        select_top_k(logits, 0)
    with pytest.raises(RouterError):
        select_top_k(logits, 5)
