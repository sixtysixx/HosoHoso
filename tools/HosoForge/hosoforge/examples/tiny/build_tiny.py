#!/usr/bin/env python3
"""Build the reproducible tiny 2-layer, 128-dim dense Muse-Glimmer-style fixture.

Outputs in the target directory:
  tiny.gguf        dense F32 GGUF with hybrid sliding/global GQA, gated attention,
                   a vision-tensor group (preserved by --skip-vision) and tokenizer metadata
  config.json      Hugging Face-style mock config mirroring Muse Glimmer 1.5 structure
  calibration.txt  deterministic calibration text (>= 128 byte tokens)

Usage: python hosoforge/examples/tiny/build_tiny.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hosoforge.gguf_io import GGUFWriter, encode_tensor  # noqa: E402

HIDDEN = 128
FFN = 256
LAYERS = 2
VOCAB = 64
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 32
SLIDING = 16
CTX = 1024
VISION_DIM = 32

CALIBRATION_TEXT = (
    "HosoForge converts a dense transformer into a mixture of experts with exact reconstruction. "
    "Calibration statistics measure neuron frequency and contribution. Shared experts stay active "
    "while routed experts are selected by a router. Every layer keeps the same dense function. "
    "Sliding window and global attention layers alternate in a three to one schedule. "
    "The tiny fixture repeats this short calibration corpus for deterministic tests. "
) * 4


def _meta(w: GGUFWriter) -> None:
    w.set_meta("general.architecture", "muse-glimmer", "string")
    w.set_meta("general.name", "HosoForge Tiny Muse Glimmer", "string")
    w.set_meta("general.alignment", 32, "u32")
    A = "muse-glimmer."
    w.set_meta(A + "mock", True, "bool")
    w.set_meta(A + "block_count", LAYERS, "u32")
    w.set_meta(A + "embedding_length", HIDDEN, "u32")
    w.set_meta(A + "feed_forward_length", FFN, "u32")
    w.set_meta(A + "attention.head_count", HEADS, "u32")
    w.set_meta(A + "attention.head_count_kv", KV_HEADS, "u32")
    w.set_meta(A + "attention.key_length", HEAD_DIM, "u32")
    w.set_meta(A + "attention.value_length", HEAD_DIM, "u32")
    w.set_meta(A + "attention.layer_norm_rms_epsilon", 1e-5, "f32")
    w.set_meta(A + "rope.freq_base", 10000.0, "f32")
    w.set_meta(A + "context_length", CTX, "u32")
    w.set_meta(A + "vocab_size", VOCAB, "u32")
    w.set_meta(A + "attention.sliding_window", SLIDING, "u32")
    w.set_meta(A + "attention.sliding_window_pattern", 4, "u32")
    w.set_meta(A + "attention.gated", True, "bool")
    w.set_meta(
        A + "attention.layer_types",
        ["sliding_attention", "full_attention"],
        "array:string",
    )
    # Mock perception/vision metadata mirroring Muse Glimmer 1.5 structure.
    w.set_meta(A + "vision.block_count", 1, "u32")
    w.set_meta(A + "vision.embedding_length", VISION_DIM, "u32")
    w.set_meta("clip.projector_type", "muse-glimmer", "string")
    # Minimal tokenizer metadata.
    tokens = ["<unk>", "<s>", "</s>"] + [f"tok{i}" for i in range(3, VOCAB)]
    w.set_meta("tokenizer.ggml.model", "llama", "string")
    w.set_meta("tokenizer.ggml.tokens", tokens, "array:string")
    w.set_meta("tokenizer.ggml.token_type", [0] * VOCAB, "array:i32")
    w.set_meta("tokenizer.ggml.bos_token_id", 1, "u32")
    w.set_meta("tokenizer.ggml.eos_token_id", 2, "u32")
    w.set_meta("tokenizer.chat_template", "{{ messages[0]['content'] }}", "string")


def _add_f32(w: GGUFWriter, name: str, arr: np.ndarray, shape_gguf: list[int]) -> None:
    w.add_tensor(
        name,
        shape_gguf,
        "F32",
        encode_tensor(np.ascontiguousarray(arr, dtype=np.float32), "F32"),
    )


def build(out_dir: pathlib.Path, seed: int = 20261223) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w = GGUFWriter(alignment=32)
    _meta(w)

    def normal(*shape: int, scale: float = 0.02) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    # token embedding: logical (rows=vocab, cols=hidden) -> GGUF [hidden, vocab]
    emb = normal(VOCAB, HIDDEN, scale=0.05)
    _add_f32(w, "token_embd.weight", emb, [HIDDEN, VOCAB])
    _add_f32(w, "output_norm.weight", np.ones((HIDDEN,), dtype=np.float32), [HIDDEN])
    _add_f32(w, "output.weight", normal(VOCAB, HIDDEN), [HIDDEN, VOCAB])

    for l in range(LAYERS):
        b = f"blk.{l}."
        _add_f32(
            w, b + "attn_norm.weight", np.ones((HIDDEN,), dtype=np.float32), [HIDDEN]
        )
        _add_f32(
            w, b + "ffn_norm.weight", np.ones((HIDDEN,), dtype=np.float32), [HIDDEN]
        )
        # GQA: 4 query heads, 2 KV heads, head_dim 32.
        _add_f32(
            w,
            b + "attn_q.weight",
            normal(HEADS * HEAD_DIM, HIDDEN),
            [HIDDEN, HEADS * HEAD_DIM],
        )
        _add_f32(
            w,
            b + "attn_k.weight",
            normal(KV_HEADS * HEAD_DIM, HIDDEN),
            [HIDDEN, KV_HEADS * HEAD_DIM],
        )
        _add_f32(
            w,
            b + "attn_v.weight",
            normal(KV_HEADS * HEAD_DIM, HIDDEN),
            [HIDDEN, KV_HEADS * HEAD_DIM],
        )
        _add_f32(
            w,
            b + "attn_gate.weight",
            normal(HEADS * HEAD_DIM, HIDDEN),
            [HIDDEN, HEADS * HEAD_DIM],
        )
        _add_f32(
            w,
            b + "attn_output.weight",
            normal(HIDDEN, HEADS * HEAD_DIM),
            [HEADS * HEAD_DIM, HIDDEN],
        )
        # Dense SwiGLU FFN; logical gate/up (ffn, hidden) -> GGUF [hidden, ffn].
        _add_f32(w, b + "ffn_gate.weight", normal(FFN, HIDDEN), [HIDDEN, FFN])
        _add_f32(w, b + "ffn_up.weight", normal(FFN, HIDDEN), [HIDDEN, FFN])
        # down logical (hidden, ffn) -> GGUF [ffn, hidden]
        _add_f32(w, b + "ffn_down.weight", normal(HIDDEN, FFN), [FFN, HIDDEN])

    # Vision / perception tensors must remain untouched by FFN partitioning.
    _add_f32(w, "vision.patch_embd.weight", normal(VISION_DIM, 64), [64, VISION_DIM])
    _add_f32(
        w,
        "vision.blk.0.attn_q.weight",
        normal(VISION_DIM, VISION_DIM),
        [VISION_DIM, VISION_DIM],
    )
    _add_f32(
        w, "vision.blk.0.ffn_gate.weight", normal(64, VISION_DIM), [VISION_DIM, 64]
    )
    _add_f32(w, "vision.blk.0.ffn_up.weight", normal(64, VISION_DIM), [VISION_DIM, 64])
    _add_f32(
        w, "vision.blk.0.ffn_down.weight", normal(VISION_DIM, 64), [64, VISION_DIM]
    )
    _add_f32(
        w,
        "vision.blk.0.norm.weight",
        np.ones((VISION_DIM,), dtype=np.float32),
        [VISION_DIM],
    )

    gguf_path = out_dir / "tiny.gguf"
    w.write(gguf_path, validate=True)

    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "hosoforge_tiny": True,
        "mock": True,
        "text_config": {
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB,
            "max_position_embeddings": CTX,
            "sliding_window": SLIDING,
            "sliding_window_pattern": 4,
            "layer_types": ["sliding_attention", "full_attention"],
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "attn_output_gate": True,
            "gated_attention": True,
        },
        "vision_config": {
            "hidden_size": VISION_DIM,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 8,
            "image_size": 64,
            "num_channels": 3,
            "projector_type": "muse-glimmer",
        },
        "_comment": "Mock hybrid 3:1 sliding-window/global GQA + vision metadata mirroring Muse Glimmer 1.5 structure.",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "calibration.txt").write_text(CALIBRATION_TEXT, encoding="utf-8")
    return gguf_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(pathlib.Path(__file__).resolve().parent))
    ap.add_argument("--seed", type=int, default=20261223)
    a = ap.parse_args(argv)
    out = build(pathlib.Path(a.out_dir), seed=a.seed)
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
