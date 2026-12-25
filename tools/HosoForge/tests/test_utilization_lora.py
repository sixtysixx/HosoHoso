from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from hosoforge.calib import LayerStats
from hosoforge.lora_hook import build_lora_config, emit_lora_config
from hosoforge.utilization import (
    UtilizationError,
    allocate_layer_top_k,
    layer_entropy,
    parse_top_k,
    plan_utilization,
)


def _stats(mean_abs: np.ndarray) -> LayerStats:
    n = mean_abs.size
    return LayerStats(0, np.full(n, 0.5), mean_abs, mean_abs, mean_abs)


def test_entropy_uniform_higher_than_peaked() -> None:
    uniform = layer_entropy(_stats(np.ones(64)))
    peaked = layer_entropy(_stats(np.array([1.0] + [0.0] * 63)))
    half = layer_entropy(_stats(np.array([1.0] * 32 + [0.0] * 32)))
    assert uniform["entropy"] == pytest.approx(1.0)
    assert peaked["entropy"] == pytest.approx(0.0)
    assert half["entropy"] == pytest.approx(
        5.0 / 6.0
    )  # 32 equal bins out of 64 possible
    assert uniform["entropy"] - half["entropy"] == pytest.approx(1.0 / 6.0)
    one_hot = layer_entropy(_stats(np.array([1.0, 0.0, 0.0, 0.0])))
    assert one_hot["entropy"] == pytest.approx(0.0)


def test_parse_top_k_forms_and_errors() -> None:
    assert parse_top_k(2, 4, 8) == [2, 2, 2, 2]
    assert parse_top_k("2", 3, 8) == [2, 2, 2]
    assert parse_top_k("1, 3,2", 3, 8) == [1, 3, 2]
    assert parse_top_k([1, 4], 2, 8) == [1, 4]
    with pytest.raises(UtilizationError):
        parse_top_k("1,2", 3, 8)
    with pytest.raises(UtilizationError):
        parse_top_k("1,0,3", 3, 8)
    with pytest.raises(UtilizationError):
        parse_top_k(9, 2, 8)


def test_allocate_layer_top_k_largest_remainder_and_clamps() -> None:
    assert allocate_layer_top_k([0.9, 0.1], 5, min_k=1, max_k=4) == [4, 1]
    assert allocate_layer_top_k([0.5, 0.5], 3, min_k=1, max_k=4) == [2, 1]
    assert allocate_layer_top_k([0.0, 0.0, 0.0], 6, min_k=1, max_k=3) == [2, 2, 2]
    assert allocate_layer_top_k([1.0, 1.0, 1.0], 3, min_k=1, max_k=2) == [1, 1, 1]
    assert allocate_layer_top_k([0.99, 0.005, 0.005], 5, min_k=1, max_k=2) == [2, 2, 1]
    with pytest.raises(UtilizationError):
        allocate_layer_top_k([1.0, 1.0], 3, min_k=2, max_k=2)
    with pytest.raises(UtilizationError):
        allocate_layer_top_k([1.0, 1.0], 0, min_k=1, max_k=2)
    with pytest.raises(UtilizationError):
        allocate_layer_top_k([], 1, min_k=1, max_k=2)


def test_plan_utilization_budget_aware_of_layer_types() -> None:
    stats = [_stats(np.linspace(1.0, 0.1, 32)), _stats(np.ones(32))]
    plan = plan_utilization(
        stats, top_k=2, n_experts=4, utilization_budget=6, min_k=1, max_k=4
    )
    assert sum(plan["top_k"]) == 6
    assert plan["top_k_sum"] == 6
    assert plan["utilization_budget"] == 6
    uniform = plan_utilization(stats, top_k="1,3", n_experts=4)
    assert uniform["top_k"] == [1, 3]
    assert uniform["top_k_sum"] == 4
    with pytest.raises(UtilizationError):
        plan_utilization(stats, top_k=2, n_experts=4, min_k=1, max_k=1)


def test_lora_config_router_only_all_layers(tmp_path: pathlib.Path) -> None:
    cfg = build_lora_config(52, source_arch="muse-glimmer", seed=3)
    assert cfg["r"] == 16
    assert cfg["lora_alpha"] == 32
    assert cfg["lora_dropout"] == 0.05
    assert cfg["target_modules"] == ["ffn_gate_inp"]
    assert cfg["target_tensor_pattern"] == "blk.*.ffn_gate_inp.weight"
    assert len(cfg["target_tensors"]) == 52
    assert cfg["target_tensors"][0] == "blk.0.ffn_gate_inp.weight"
    assert cfg["target_tensors"][-1] == "blk.51.ffn_gate_inp.weight"
    assert all("ffn_gate_inp" in t for t in cfg["target_tensors"])
    assert cfg["num_layers"] == 52
    assert cfg["seed"] == 3
    out = tmp_path / "lora_config.json"
    emitted = emit_lora_config(out, 2, source_arch="muse-glimmer", seed=1)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == emitted
    assert loaded["target_tensors"] == [
        "blk.0.ffn_gate_inp.weight",
        "blk.1.ffn_gate_inp.weight",
    ]
    with pytest.raises(ValueError):
        build_lora_config(0)
