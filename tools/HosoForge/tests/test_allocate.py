from __future__ import annotations

import hashlib
import json
import pathlib
import shutil

import pytest

from hosoforge.allocate import (
    AllocationError,
    BudgetError,
    allocate_file,
    allowed_tiers,
)
from hosoforge.gguf_io import GGUFReader
from hosoforge.schema import (
    expert_dtypes,
    read_experts,
    read_layout,
    read_shared,
    shared_dtype,
    validate_moe_tensors,
)


def _copy(path: pathlib.Path, tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    dst = tmp_path / name
    shutil.copyfile(path, dst)
    return dst


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_allocate_budget_roundtrip_and_shared_lock(
    tiny_moe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    model = _copy(tiny_moe, tmp_path, "alloc.gguf")
    manifest_out = tmp_path / "allocation_manifest.json"
    json_out = tmp_path / "allocation.json"
    budget = 900_000
    old_bytes = model.stat().st_size
    manifest = allocate_file(
        model,
        budget_bytes=budget,
        shared_dtype="Q8_0",
        max_dtype="BF16",
        strict_proof=True,
        max_quant_mse=1.0,
        allocation_out=manifest_out,
        json_out=json_out,
        seed=4,
    )
    assert manifest["total_bytes"] <= budget
    assert manifest["within_budget"] is True
    assert manifest["budget_bytes"] == budget
    assert manifest["file_size_before"] == old_bytes
    assert (
        manifest["file_size_after"] == model.stat().st_size == manifest["total_bytes"]
    )
    assert manifest["shared_dtype"] == "Q8_0"
    assert manifest["shared_bytes"] > 0 and manifest["routed_bytes"] > 0
    assert (
        manifest["shared_bytes"] + manifest["routed_bytes"]
        <= manifest["tensor_data_bytes"]
    )
    assert manifest["tensor_data_bytes"] > 0
    assert manifest["drift"]["mse"] > 0
    assert 0.0 < manifest["drift"]["cosine_similarity"] <= 1.0
    assert len(manifest["drift"]["layers"]) == 2
    # Shared stays locked at Q8_0 even while routed experts are downgraded.
    assert any(dt != "BF16" for dt in manifest["dtype_histogram"])
    with GGUFReader(model) as r:
        layout = read_layout(r)
        assert validate_moe_tensors(r, layout) == []
        for l in range(2):
            assert shared_dtype(r, l) == "Q8_0"
            entry = manifest["layers"][l]
            assert entry["shared"]["dtype"] == "Q8_0"
            assert entry["shared"]["elements"] == 3 * 128 * entry["shared"]["width"]
            assert len(entry["experts"]) == 4
            actual = expert_dtypes(r, l, layout)
            assert actual == [e["dtype"] for e in entry["experts"]]
            assert (
                sum(e["bytes"] for e in entry["experts"]) + entry["shared"]["bytes"]
                == entry["bytes"]
            )
            for e in entry["experts"]:
                assert e["elements"] == 3 * 128 * e["padded_width"]
                assert e["count"] in (56,)
                assert e["bytes"] > 0
                assert e["score"] > 0
            if len(set(actual)) == 1:
                assert entry["tensor_layout"] == "fused"
                assert "expert_single" not in entry["tensor_layout"]
            else:
                assert entry["tensor_layout"] == "per_expert"
                assert all(f"blk.{l}.ffn_gate_exps.{e}.weight" in r for e in range(4))
        # Metadata updated to reflect final precision.
        assert r.metadata["hosoforge.shared_dtype"] == "Q8_0"
        assert r.metadata["hosoforge.output_dtype"] in (
            "mixed",
            "BF16",
            "Q8_0",
            "F16",
            "F32",
            "Q2_0",
            "Q4_0",
        )
        rb = json.loads(r.metadata["hosoforge.layout"])
        assert rb["shared_dtype"] == "Q8_0"
    loaded = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert loaded == json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded["total_bytes"] == manifest["total_bytes"]
    # Shared/router tensors remain readable after mixed-dtype rewrite.
    with GGUFReader(model) as r:
        layout = read_layout(r)
        for l in range(2):
            g, u, d = read_shared(r, l, layout)
            assert g.shape[1] == 128 and d.shape[1] == 32
            eg, eu, ed = read_experts(r, l, layout)
            assert eg.shape == (4, 64, 128)
            assert ed.shape == (4, 128, 64)


def test_allocate_uniform_fused_and_tiers(
    tiny_moe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    model = _copy(tiny_moe, tmp_path, "uniform.gguf")
    manifest = allocate_file(
        model, budget_bytes=None, shared_dtype="BF16", max_dtype="Q8_0"
    )
    assert manifest["dtype_histogram"] == {"Q8_0": 8}
    assert manifest["shared_dtype"] == "BF16"
    with GGUFReader(model) as r:
        layout = read_layout(r)
        for l in range(2):
            assert shared_dtype(r, l) == "BF16"
            assert expert_dtypes(r, l, layout) == ["Q8_0"] * 4
            assert manifest["layers"][l]["tensor_layout"] == "fused"


def test_allocate_impossible_budget_fails_cleanly(
    tiny_moe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    model = _copy(tiny_moe, tmp_path, "budget.gguf")
    before = _sha(model)
    with pytest.raises(BudgetError, match="cannot fit"):
        allocate_file(model, budget_bytes=1000, shared_dtype="Q8_0", strict_proof=False)
    assert _sha(model) == before
    assert list(tmp_path.glob("budget.gguf.alloc.*")) == []
    with pytest.raises(AllocationError):
        allocate_file(model, budget_bytes=0)
    with pytest.raises(AllocationError):
        allocate_file(model, shared_dtype="Q4_0")
    with pytest.raises(AllocationError):
        allocate_file(model, max_dtype="BOGUS")


def test_allocate_strict_proof_gate_leaves_file_untouched(
    tiny_moe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    model = _copy(tiny_moe, tmp_path, "strict.gguf")
    before = _sha(model)
    with pytest.raises(AllocationError, match="drift gate failed"):
        allocate_file(
            model,
            budget_bytes=900_000,
            shared_dtype="Q8_0",
            max_dtype="BF16",
            strict_proof=True,
            max_quant_mse=1e-12,
        )
    assert _sha(model) == before
    assert list(tmp_path.glob("strict.gguf.alloc.*")) == []
    # Drift report alone still usable with relaxed threshold.
    manifest = allocate_file(
        model,
        budget_bytes=900_000,
        shared_dtype="Q8_0",
        max_dtype="BF16",
        strict_proof=True,
        max_quant_mse=1.0,
    )
    assert manifest["strict_proof"] is True
    assert manifest["drift"]["mse"] <= 1.0


def test_allowed_tiers_alignment() -> None:
    layout = {"n_embd": 128, "shared_widths": [32, 32], "padded_widths": [64, 64]}
    tiers = allowed_tiers(layout)
    assert "Q2_0" in tiers and "Q8_0" in tiers and "F32" in tiers
    layout2 = {"n_embd": 96, "shared_widths": [32], "padded_widths": [32]}
    tiers2 = allowed_tiers(layout2)
    assert "Q8_0" in tiers2 and "Q4_0" in tiers2
    assert "Q2_0" not in tiers2  # 96/32 not divisible by 64
