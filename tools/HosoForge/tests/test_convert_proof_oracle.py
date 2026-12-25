from __future__ import annotations

import json
import pathlib
import shutil
import struct

import numpy as np
import pytest

from hosoforge.convert import build_plan, convert_model
from hosoforge.gguf_io import GGUFReader, GGUFWriter, encode_tensor
from hosoforge.memory import MemoryTracker
from hosoforge.oracle import OracleError, evaluate_oracle
from hosoforge.prove import ProofError, exact_proof
from hosoforge.schema import (
    OUTPUT_ARCH,
    read_layout,
    validate_moe_tensors,
)


def _copy(
    path: pathlib.Path, tmp_path: pathlib.Path, name: str = "copy.gguf"
) -> pathlib.Path:
    dst = tmp_path / name
    shutil.copyfile(path, dst)
    return dst


def _corrupt_tensor(path: pathlib.Path, tensor_name: str) -> None:
    with GGUFReader(path) as r:
        info = r.tensor(tensor_name)
        offset = r.data_start + info.offset
        type_name = info.type_name
    with path.open("r+b") as fh:
        fh.seek(offset)
        if type_name == "F32":
            val = struct.unpack("<f", fh.read(4))[0]
            fh.seek(offset)
            fh.write(struct.pack("<f", val + 1.0))
        else:
            b = fh.read(1)
            fh.seek(offset)
            fh.write(bytes([b[0] ^ 0x55]))


def test_convert_end_to_end_metadata_vision_lora(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "moe.gguf"
    lora = tmp_path / "lora_config.json"
    tracker = MemoryTracker()
    report = convert_model(
        tiny_gguf,
        out,
        experts=4,
        top_k=2,
        shared_fraction=0.1,
        calib=tiny_calib,
        router_mode="analytical",
        skip_vision=True,
        report_memory=True,
        emit_lora_config=lora,
        seed=13,
        tracker=tracker,
    )
    assert report["proof"]["passed"] is True
    assert report["proof"]["aggregate"]["max_abs_err"] <= 1e-6
    assert report["proof"]["aggregate"]["rel_err"] <= 1e-5
    assert report["memory"]["max_live_layers"] == 1
    assert tracker.max_concurrent_layers == 1
    assert report["calib_tokens"] == 128
    assert lora.is_file()
    cfg = json.loads(lora.read_text(encoding="utf-8"))
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32 and cfg["lora_dropout"] == 0.05
    assert cfg["target_modules"] == ["ffn_gate_inp"]
    assert cfg["target_tensors"] == [
        "blk.0.ffn_gate_inp.weight",
        "blk.1.ffn_gate_inp.weight",
    ]

    with GGUFReader(tiny_gguf) as src, GGUFReader(out) as moe:
        meta = moe.metadata
        assert meta["general.architecture"] == OUTPUT_ARCH
        assert meta["qwen35moe.block_count"] == 2
        assert meta["qwen35moe.embedding_length"] == 128
        assert meta["qwen35moe.feed_forward_length"] == 256
        assert meta["qwen35moe.expert_count"] == 4
        assert meta["qwen35moe.expert_used_count"] == 2
        assert meta["qwen35moe.expert_shared_count"] == 1
        assert meta["qwen35moe.attention.head_count"] == 4
        assert meta["qwen35moe.attention.head_count_kv"] == 2
        assert meta["qwen35moe.attention.key_length"] == 32
        assert meta["qwen35moe.attention.sliding_window"] == 16
        assert meta["qwen35moe.attention.layer_types"] == ["sliding", "global"]
        assert meta["hosoforge.format"] == "hosoforge-moe-v1"
        assert meta["hosoforge.skip_vision"] is True
        assert meta["hosoforge.source_architecture"] == "muse-glimmer"
        assert meta["hosoforge.top_k"] == [2, 2]
        assert meta["tokenizer.ggml.model"] == "llama"
        assert len(meta["tokenizer.ggml.tokens"]) == 64
        layout = read_layout(moe)
        assert layout["n_experts"] == 4
        assert layout["shared_widths"] == [32, 32]
        assert layout["routed_counts"] == [[56, 56, 56, 56], [56, 56, 56, 56]]
        assert layout["padded_widths"] == [64, 64]
        assert layout["layer_types"] == ["sliding", "global"]
        assert layout["skip_vision"] is True
        assert layout["vision_tensors"]
        assert validate_moe_tensors(moe, layout) == []
        # Tensor presence and removal of dense FFN weights.
        for l in range(2):
            for name in (
                f"blk.{l}.ffn_gate_shexp.weight",
                f"blk.{l}.ffn_up_shexp.weight",
                f"blk.{l}.ffn_down_shexp.weight",
                f"blk.{l}.ffn_gate_inp.weight",
                f"blk.{l}.ffn_gate_exps.weight",
                f"blk.{l}.ffn_up_exps.weight",
                f"blk.{l}.ffn_down_exps.weight",
            ):
                assert name in moe, name
            for role in ("gate", "up", "down"):
                assert f"blk.{l}.ffn_{role}.weight" not in moe
        # Vision tensors are preserved byte for byte and outside expert tensors.
        for name in [ti.name for ti in src.tensor_infos if "vision" in ti.name]:
            assert src.raw_bytes(name) == moe.raw_bytes(name)
            assert "exps" not in name and "shexp" not in name
        # Non-FFN weights are copied raw.
        assert src.raw_bytes("blk.0.attn_q.weight") == moe.raw_bytes(
            "blk.0.attn_q.weight"
        )
        assert src.raw_bytes("blk.0.attn_gate.weight") == moe.raw_bytes(
            "blk.0.attn_gate.weight"
        )
        # Shared is ungated; router has shape [n_embd, E].
        assert moe.tensor("blk.0.ffn_gate_inp.weight").shape == [128, 4]
        assert "ffn_gate_inp_shexp.weight" not in moe
        # qwen35moe metadata from source is retained under muse-glimmer prefix.
        assert meta["muse-glimmer.mock"] is True


def test_proof_passes_and_corruption_fails_loud(
    tiny_gguf: pathlib.Path, tiny_moe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    report = exact_proof(tiny_gguf, tiny_moe, seed=0)
    assert report["passed"] is True
    assert len(report["layers"]) == 2
    for layer in report["layers"]:
        assert layer["passed"] is True
        assert layer["max_abs_err"] <= 1e-6
        assert layer["rel_err"] <= 1e-5
        assert layer["cosine_similarity"] == pytest.approx(1.0, abs=1e-9)

    corrupt = _copy(tiny_moe, tmp_path, "corrupt.gguf")
    _corrupt_tensor(corrupt, "blk.0.ffn_gate_shexp.weight")
    bad = exact_proof(tiny_gguf, corrupt, seed=0)
    assert bad["passed"] is False
    assert bad["layers"][0]["passed"] is False
    assert bad["layers"][0]["max_abs_err"] > 1e-3


def test_convert_proof_gate_removes_partial_and_fails(
    tiny_gguf: pathlib.Path,
    tiny_calib: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_proof(*args, **kwargs):
        return {
            "passed": False,
            "layers": [{"layer": 0, "passed": False}],
            "aggregate": {"max_abs_err": 1.0, "rel_err": 1.0},
        }

    import hosoforge.convert as conv

    monkeypatch.setattr(conv, "exact_proof", fake_proof)
    out = tmp_path / "should_not_exist.gguf"
    with pytest.raises(ProofError, match="exact reconstruction proof failed"):
        convert_model(tiny_gguf, out, experts=2, top_k=1, calib=tiny_calib, seed=0)
    assert not out.exists()
    leftovers = list(tmp_path.glob("should_not_exist.gguf.*"))
    assert leftovers == []


def test_convert_determinism_and_no_calib_fallback(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    a = tmp_path / "a.gguf"
    b = tmp_path / "b.gguf"
    c = tmp_path / "c.gguf"
    convert_model(
        tiny_gguf, a, experts=4, top_k=2, calib=tiny_calib, seed=21, skip_vision=True
    )
    convert_model(
        tiny_gguf, b, experts=4, top_k=2, calib=tiny_calib, seed=21, skip_vision=True
    )
    assert a.read_bytes() == b.read_bytes()
    convert_model(
        tiny_gguf, c, experts=4, top_k=2, calib=None, seed=21, skip_vision=True
    )
    assert c.exists()
    with GGUFReader(c) as r:
        layout = read_layout(r)
        assert layout["calib_tokens"] == 128
    # Existing output requires --force.
    with pytest.raises(FileExistsError):
        convert_model(tiny_gguf, a, experts=4, top_k=2, calib=tiny_calib, seed=21)
    convert_model(
        tiny_gguf, a, experts=4, top_k=2, calib=tiny_calib, seed=21, force=True
    )


def test_utilization_budget_plan_uses_layer_types(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path
) -> None:
    with GGUFReader(tiny_gguf) as r:
        from hosoforge.arch import detect_architecture

        info = detect_architecture(r)
        plan = build_plan(
            r,
            info,
            src_path=tiny_gguf,
            experts=4,
            top_k=2,
            calib=tiny_calib,
            utilization_budget=3,
            min_k=1,
            max_k=4,
            seed=0,
        )
        assert sum(plan.top_k) == 3
        assert plan.top_k == [2, 1] or plan.top_k == [1, 2]
        assert plan.utilization["layers"][0]["layer_type"] == "sliding"
        assert plan.utilization["layers"][1]["layer_type"] == "global"
        assert plan.utilization["layers"][0]["sliding_window"] is True
        assert plan.utilization["layers"][1]["sliding_window"] is False
        assert plan.plan_report()["top_k_sum"] == 3


def test_mmproj_passthrough_tiny_gguf(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    mm = tmp_path / "mmproj.gguf"
    w = GGUFWriter(alignment=32)
    w.set_meta("general.architecture", "mmproj", "string")
    w.set_meta("mmproj.projector_type", "test", "string")
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    w.add_tensor("mmproj.proj.weight", [4, 4], "F32", encode_tensor(arr, "F32"))
    w.write(mm, validate=True)
    out = tmp_path / "moe_mm.gguf"
    report = convert_model(
        tiny_gguf, out, experts=4, top_k=2, calib=tiny_calib, mmproj=mm, seed=1
    )
    with GGUFReader(out) as r:
        assert "mmproj.proj.weight" in r
        assert r.metadata["mmproj.projector_type"] == "test"
        assert "mmproj.proj.weight" in r.metadata["hosoforge.mmproj_tensors"]
        assert r.metadata["hosoforge.layout"]
        assert "vision.patch_embd.weight" in r
        layout = read_layout(r)
        assert "mmproj.proj.weight" in layout["mmproj_tensors"]
        assert layout["skip_vision"] is True
    assert report["vision"]["mmproj_tensors"] == ["mmproj.proj.weight"]


def test_oracle_compare_and_alone(tiny_moe: pathlib.Path) -> None:
    rep = evaluate_oracle(tiny_moe, tokens=12, compare=True, seed=3)
    assert rep["expert_count"] == 4
    assert rep["top_k"] == [2, 2]
    assert len(rep["layers"]) == 2
    for l, layer in enumerate(rep["layers"]):
        assert layer["layer"] == l
        assert layer["combinations"] == 6
        assert 0.0 <= layer["oracle"]["mse"] <= layer["analytical"]["mse"] + 1e-12
        assert (
            layer["oracle"]["cosine_similarity"]
            >= layer["analytical"]["cosine_similarity"] - 1e-9
        )
        assert layer["relative_gap_pct"] >= 0.0
        assert 0.0 <= layer["top_k_agreement"]["exact_match"] <= 1.0
        assert 0.0 <= layer["top_k_agreement"]["jaccard"] <= 1.0
        assert set(layer["runtime_ms"]) == {
            "ffn_compute",
            "oracle_selection",
            "analytical",
        }
    assert rep["aggregate"]["relative_gap_pct"] >= 0.0
    assert (
        rep["aggregate"]["oracle"]["mse"]
        <= rep["aggregate"]["analytical"]["mse"] + 1e-12
    )
    rep2 = evaluate_oracle(tiny_moe, tokens=12, compare=True, seed=3)
    assert rep2["aggregate"]["oracle"]["mse"] == pytest.approx(
        rep["aggregate"]["oracle"]["mse"]
    )
    assert rep2["aggregate"]["analytical"]["mse"] == pytest.approx(
        rep["aggregate"]["analytical"]["mse"]
    )
    alone = evaluate_oracle(tiny_moe, tokens=8, compare=False, seed=3)
    assert "analytical" not in alone["aggregate"]
    assert "analytical" not in alone["layers"][0]
    with pytest.raises(OracleError):
        evaluate_oracle(tiny_moe, tokens=0)
    with pytest.raises(OracleError, match="exceeds oracle limit"):
        evaluate_oracle(tiny_moe, tokens=2, max_combinations=2)


def test_calibration_stats_input_matches_forward(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    with GGUFReader(tiny_gguf) as r:
        from hosoforge.arch import detect_architecture
        from hosoforge.calib import calibrate, save_calibration_stats

        info = detect_architecture(r)
        cal = calibrate(r, info, calib=tiny_calib, max_tokens=32, seed=0)
        stats = tmp_path / "calib.npz"
        save_calibration_stats(cal, stats)
        plan_a = build_plan(
            r,
            info,
            src_path=tiny_gguf,
            experts=4,
            top_k=2,
            calib=tiny_calib,
            max_calib_tokens=32,
            seed=0,
        )
        plan_b = build_plan(
            r,
            info,
            src_path=tiny_gguf,
            experts=4,
            top_k=2,
            calib_stats=stats,
            max_calib_tokens=32,
            seed=0,
        )
        for a, b in zip(plan_a.layers, plan_b.layers):
            np.testing.assert_array_equal(
                a.partition.shared_indices, b.partition.shared_indices
            )
            for ea, eb in zip(a.partition.expert_indices, b.partition.expert_indices):
                np.testing.assert_array_equal(ea, eb)
            np.testing.assert_allclose(a.router, b.router, rtol=1e-6, atol=1e-7)
        out = tmp_path / "stats_moe.gguf"
        rep = convert_model(
            tiny_gguf, out, calib_stats=stats, experts=4, top_k=2, seed=0
        )
        assert rep["proof"]["passed"] is True
