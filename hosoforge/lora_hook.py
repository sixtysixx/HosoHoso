"""LoRA router fine-tune sidecar configuration emitter.

``convert --emit-lora-config PATH`` writes rank-16 adapters (alpha 32, dropout
0.05) that target only the router projection weights of every layer.  The config
is a sidecar for HosoHoso's fine-tuning tooling; hosoforge does not train it.
"""
from __future__ import annotations

import json
import pathlib
import typing as t

LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05


def build_lora_config(n_layers: int, *, source_arch: str | None = None, seed: int = 0,
                      recommended_samples: int = 2048) -> dict[str, t.Any]:
    if n_layers < 1:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    targets = [f"blk.{l}.ffn_gate_inp.weight" for l in range(n_layers)]
    return {
        "format": "hosoforge.lora-router.v1",
        "r": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["ffn_gate_inp"],
        "target_tensor_pattern": "blk.*.ffn_gate_inp.weight",
        "target_tensors": targets,
        "num_layers": int(n_layers),
        "source_architecture": source_arch,
        "seed": int(seed),
        "training": {
            "recommended_samples": int(recommended_samples),
            "objective": "router supervision to close the analytical-to-oracle routing gap",
            "trainable_parameters": "router projections only (all layers)",
        },
        "hosohoso_usage": {
            "tool": "tools/hosohoso/finetune/train_knowledge.py",
            "note": "Documented in hosoforge/README.md; adapt router targets when exporting an HF checkpoint.",
        },
    }


def emit_lora_config(path: str | pathlib.Path, n_layers: int, *, source_arch: str | None = None,
                     seed: int = 0) -> dict[str, t.Any]:
    cfg = build_lora_config(n_layers, source_arch=source_arch, seed=seed)
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg
