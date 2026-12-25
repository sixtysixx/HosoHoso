from __future__ import annotations

import pathlib

import pytest

from hosoforge.arch import (
    ArchInfo,
    ArchitectureError,
    detect_architecture,
    validate_source_tensors,
)
from hosoforge.gguf_io import GGUFReader, GGUFWriter


def _muse_real_config() -> dict:
    return {
        "model_type": "muse_glimmer",
        "text_config": {
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "sliding_window": 2048,
            "sliding_window_pattern": 4,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "attn_output_gate": True,
        },
        "vision_config": {"hidden_size": 1152, "num_hidden_layers": 27},
    }


def test_detect_tiny_from_gguf(tiny_gguf: pathlib.Path) -> None:
    with GGUFReader(tiny_gguf) as r:
        info = detect_architecture(r)
        assert isinstance(info, ArchInfo)
        assert info.arch == "muse-glimmer"
        assert info.n_layers == 2
        assert info.n_embd == 128
        assert info.n_ff == 256
        assert info.n_head == 4
        assert info.n_head_kv == 2
        assert info.head_dim == 32
        assert info.vocab_size == 64
        assert info.sliding_window == 16
        assert info.layer_types == ["sliding", "global"]
        assert info.layer_is_sliding(0) is True
        assert info.layer_is_sliding(1) is False
        assert info.gated_attention is True
        assert info.mock is True
        assert info.vision_present is True
        assert "vision.patch_embd.weight" in info.vision_tensors
        assert info.n_sliding_layers == 1
        assert info.n_global_layers == 1
        validate_source_tensors(r, info)


def test_detect_tiny_from_config(tiny_config: pathlib.Path) -> None:
    info = detect_architecture(config=tiny_config)
    assert info.source == "config"
    assert info.arch == "muse-glimmer"
    assert info.n_layers == 2
    assert info.n_embd == 128
    assert info.n_ff == 256
    assert info.layer_types == ["sliding", "global"]
    assert info.gated_attention is True
    assert info.vision_present is True


def test_detect_real_muse_glimmer_topology_and_schedule() -> None:
    info = detect_architecture(config=_muse_real_config())
    assert info.arch == "muse-glimmer"
    assert info.mock is False
    assert info.n_layers == 52
    assert info.n_embd == 6656
    assert info.n_ff == 19968
    assert info.n_head == 32
    assert info.n_head_kv == 2
    assert info.head_dim == 128
    assert info.sliding_window == 2048
    assert info.n_sliding_layers == 39
    assert info.n_global_layers == 13
    for l in range(52):
        assert info.layer_is_sliding(l) == ((l % 4) != 3)
    assert info.vision_present is True


def test_detect_real_muse_rejects_wrong_layer_count() -> None:
    cfg = _muse_real_config()
    cfg["text_config"]["num_hidden_layers"] = 12
    cfg["text_config"]["layer_types"] = ["sliding_attention"] * 9 + [
        "full_attention"
    ] * 3
    with pytest.raises(ArchitectureError, match="52 layers"):
        detect_architecture(config=cfg)


def test_detect_rejects_bad_gqa_groups() -> None:
    cfg = _muse_real_config()
    cfg["text_config"]["num_key_value_heads"] = 3
    with pytest.raises(ArchitectureError, match="mismatch|divisible"):
        detect_architecture(config=cfg)
    bad = {
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 3,
    }
    with pytest.raises(ArchitectureError, match="divisible"):
        detect_architecture(config=bad)


def test_detect_missing_fields_and_unsupported_arch() -> None:
    with pytest.raises(ArchitectureError, match="layer count"):
        detect_architecture(config={"model_type": "llama"})
    with pytest.raises(ArchitectureError, match="unsupported architecture"):
        detect_architecture(config={"model_type": "unknown_arch"})
    with pytest.raises(ArchitectureError, match="cannot detect architecture"):
        detect_architecture(metadata={})


def test_detect_llama_qwen_mistral_configs() -> None:
    base = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 100,
    }
    for model_type, arch in (
        ("llama", "llama"),
        ("qwen2", "qwen2"),
        ("mistral", "mistral"),
    ):
        info = detect_architecture(config={"model_type": model_type, **base})
        assert info.arch == arch
        assert info.n_layers == 2
        assert info.layer_types == ["global", "global"]
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "text_config": {
            **base,
            "sliding_window": 32,
            "layer_types": ["sliding", "full"],
        },
    }
    info = detect_architecture(config=cfg)
    assert info.layer_types == ["sliding", "global"]


def test_detect_mistral_with_sliding_window_only() -> None:
    cfg = {
        "model_type": "mistral",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "sliding_window": 32,
    }
    info = detect_architecture(config=cfg)
    assert info.sliding_window == 32
    assert info.layer_types == ["sliding"] * 3


def test_validate_source_tensors_missing_and_shape(
    tiny_gguf: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    with GGUFReader(tiny_gguf) as r:
        info = detect_architecture(r)
        p = tmp_path / "missing.gguf"
        raw = __import__("numpy").zeros((64, 128), dtype="float32").tobytes()
        w = GGUFWriter()
        w.set_meta("general.architecture", "llama", "string")
        w.add_tensor("token_embd.weight", [128, 64], "F32", raw)
        w.write(p, validate=True)
        with GGUFReader(p) as bad:
            with pytest.raises(ArchitectureError, match="missing dense tensor"):
                validate_source_tensors(bad, info)
        # Wrong FFN shape.
        w2 = GGUFWriter()
        w2.set_meta("general.architecture", "llama", "string")
        for l in range(2):
            b = f"blk.{l}."
            for role, shape in (
                ("ffn_gate.weight", [128, 128]),
                ("ffn_up.weight", [128, 256]),
                ("ffn_down.weight", [256, 128]),
            ):
                el = 1
                for d in shape:
                    el *= d
                w2.add_tensor(b + role, shape, "F32", b"\0" * (4 * el))
        p2 = tmp_path / "bad_shape.gguf"
        w2.write(p2, validate=True)
        with GGUFReader(p2) as bad:
            with pytest.raises(ArchitectureError, match="shape"):
                validate_source_tensors(bad, info)


def test_moe_gguf_is_not_rejected_as_random_source_but_reports_moe_hint(
    tiny_moe: pathlib.Path,
) -> None:
    # Output arch qwen35moe with hosoforge layout is an MoE, not a dense source.
    with GGUFReader(tiny_moe) as r:
        with pytest.raises(ArchitectureError, match="converts dense sources only"):
            detect_architecture(r)
