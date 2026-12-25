#!/usr/bin/env python3
"""SFT / QLoRA launcher built on Arcee AI's DistillKit trainer.

DistillKit's CLI (``distillkit config.yaml``) is designed for knowledge
distillation and always needs a teacher signal. For benchmark SFT without a
teacher, this launcher instantiates DistillKit's ``DistillationTrainer`` with a
cross-entropy-only loss list and a null signal source (``CrossEntropyLoss``
ignores the teacher signal). On Kaggle/Colab it adds 4-bit NF4 loading and
PEFT LoRA so a 35B-A3B model fits on a single GPU.

Install DistillKit in the notebook/Colab environment:

    git clone https://github.com/arcee-ai/DistillKit.git
    pip install -e DistillKit

Then run:

    python tools/HosoBench/benchmarks/distillkit_sft.py --config configs/finetune_qwen4_distillkit.yaml --dry-run
    python tools/HosoBench/benchmarks/distillkit_sft.py --config configs/finetune_qwen4_distillkit.yaml

For full fine-tuning or teacher distillation, use DistillKit's native CLI
(``distillkit config.yaml``) with a teacher model or pre-captured logits; see
docs/compression/finetune.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

DEFAULTS = {
    "model": "Qwen/Qwen4-35B-A3B",
    "output_dir": "qwen4-distillkit-lora",
    "train_file": "data/benchmarks/finetune/train.jsonl",
    "val_file": "data/benchmarks/finetune/val.jsonl",
    "sequence_length": 1024,
    "load_in_4bit": True,
    "unwrap_language_model": True,
    "merge_dir": None,
    "lora": {
        "enabled": True,
        "r": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": "all-linear",
    },
    "training_args": {
        "max_steps": 200,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "logging_steps": 5,
        "save_steps": 100,
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": "none",
        "remove_unused_columns": False,
        "dataset_text_field": "text",
        "packing": False,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict:
    """Load YAML or JSON config and apply defaults."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - environment specific
            raise SystemExit(
                "PyYAML is required for YAML configs: pip install pyyaml"
            ) from exc
        raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise SystemExit(f"config must be a mapping: {p}")
    return _merge(DEFAULTS, raw)


def resolve_path(path_value: str, base_dir: Path | None = None) -> str:
    p = Path(path_value).expanduser()
    if p.is_absolute() or base_dir is None:
        return str(p)
    candidate = (base_dir / p).resolve()
    if candidate.exists():
        return str(candidate)
    return str(p.resolve())


def build_plan(cfg: dict, config_path: Path | None = None) -> dict:
    """Return the resolved training plan without importing torch."""
    base = config_path.parent if config_path is not None else None
    plan = {
        "model": cfg["model"],
        "output_dir": str(Path(cfg["output_dir"]).expanduser().resolve()),
        "train_file": resolve_path(str(cfg["train_file"]), base)
        if base
        else str(cfg["train_file"]),
        "val_file": resolve_path(str(cfg["val_file"]), base)
        if base and cfg.get("val_file")
        else cfg.get("val_file"),
        "sequence_length": int(cfg["sequence_length"]),
        "load_in_4bit": bool(cfg.get("load_in_4bit", True)),
        "merge_dir": str(Path(cfg["merge_dir"]).expanduser().resolve())
        if cfg.get("merge_dir")
        else None,
        "lora": cfg.get("lora", {}),
        "training_args": cfg.get("training_args", {}),
        "trainer": "distillkit.trainer.DistillationTrainer",
        "loss_functions": [{"function": "cross_entropy", "weight": 1.0}],
        "teacher_signal": "null (cross-entropy only)",
    }
    return plan


def _load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    tokenizer.padding_side = "right"
    return tokenizer


def _load_model(cfg: dict, use_bf16: bool):
    import torch
    import transformers

    model_id = cfg["model"]
    load_4bit = bool(cfg.get("load_in_4bit", True))
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if load_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if use_bf16 else torch.float16

    errors = []
    candidates = [
        "AutoModelForCausalLM",
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
    ]
    model = None
    for name in candidates:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_id, **kwargs)
            print(f"Loaded {model_id} with {name}", flush=True)
            break
        except Exception as exc:  # noqa: BLE001 - report all loader attempts
            errors.append(f"{name}: {exc!r}")
    if model is None:
        try:
            from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration

            model = Qwen4MoeForConditionalGeneration.from_pretrained(model_id, **kwargs)
            print(
                f"Loaded {model_id} with Qwen4MoeForConditionalGeneration", flush=True
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Qwen4MoeForConditionalGeneration: {exc!r}")
            raise RuntimeError(
                "Could not load model. Tried:\n" + "\n".join(errors)
            ) from exc

    language_model = getattr(model, "language_model", None)
    if (
        cfg.get("unwrap_language_model", True)
        and language_model is not None
        and hasattr(language_model, "config")
    ):
        print(
            "Detected multimodal wrapper; training .language_model for text LoRA.",
            flush=True,
        )
        model = language_model
    return model


def _attach_lora(model, cfg: dict):
    lora_cfg = cfg.get("lora") or {}
    if not lora_cfg.get("enabled", True):
        return model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if cfg.get("load_in_4bit", True):
        try:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True
            )
        except Exception as exc:  # noqa: BLE001
            print(f"prepare_model_for_kbit_training fallback: {exc}", flush=True)
            for param in model.parameters():
                param.requires_grad = False
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    target_modules = lora_cfg.get("target_modules", "all-linear")
    lora_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model


def _make_null_signal_source(vocab_size: int):
    import torch
    from distillkit.signals import DenseSignal, SignalSource

    class NullSignalSource(SignalSource):
        """Cross-entropy ignores teacher signals; return an empty dense signal."""

        def supports_hidden_states(self) -> bool:
            return False

        def get_signal(self, batch, return_hidden_states: bool = False):
            if return_hidden_states:
                raise RuntimeError("hidden-state losses are not available in SFT mode")
            return DenseSignal(
                logits=torch.zeros(1, device=batch["input_ids"].device),
                hidden_states=None,
                generation_temperature=1.0,
                vocab_size=vocab_size,
            )

    return NullSignalSource()


def train(cfg: dict, plan: dict) -> None:
    try:
        import torch
        import datasets
        import trl
        from distillkit.configuration import LossFunction, LossFunctionConfig
        from distillkit.trainer import DistillationTrainer
    except ImportError as exc:
        raise SystemExit(
            "DistillKit/torch/trl/datasets are missing. Install with:\n"
            "  git clone https://github.com/arcee-ai/DistillKit.git && pip install -e DistillKit\n"
            "  pip install -r notebooks/requirements.txt\n"
            f"Import error: {exc}"
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU detected. Enable a Colab/Kaggle GPU runtime first."
        )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    use_bf16 = torch.cuda.is_bf16_supported()
    tokenizer = _load_tokenizer(cfg["model"])
    model = _load_model(cfg, use_bf16)
    model = _attach_lora(model, cfg)

    train_file = plan["train_file"]
    val_file = plan.get("val_file")
    if not Path(train_file).exists():
        raise SystemExit(f"train_file not found: {train_file}")
    train_ds = datasets.load_dataset("json", data_files=train_file, split="train")
    if "text" not in train_ds.column_names:
        raise SystemExit(f"train_file must have a 'text' column: {train_file}")
    eval_ds = None
    if val_file and Path(val_file).exists():
        eval_ds = datasets.load_dataset("json", data_files=val_file, split="train")
        if "text" not in eval_ds.column_names:
            raise SystemExit(f"val_file must have a 'text' column: {val_file}")

    vocab_size = max(
        len(tokenizer.get_vocab()), max(tokenizer.get_vocab().values()) + 1
    )
    signal_source = _make_null_signal_source(vocab_size)

    training_args = dict(cfg.get("training_args") or {})
    output_dir = plan["output_dir"]
    dataset_kwargs = training_args.pop("dataset_kwargs", {})
    max_length = int(training_args.pop("max_length", plan["sequence_length"]))
    training_args.setdefault("output_dir", output_dir)
    training_args.setdefault("bf16", use_bf16)
    if not use_bf16:
        training_args.setdefault("fp16", True)
    try:
        import bitsandbytes  # noqa: F401

        training_args.setdefault("optim", "paged_adamw_8bit")
    except Exception:  # noqa: BLE001
        training_args.setdefault("optim", "adamw_torch")
    if eval_ds is not None and len(eval_ds) > 0:
        training_args.setdefault("eval_strategy", "steps")
        training_args.setdefault(
            "eval_steps", max(1, int(training_args.get("save_steps", 100)) // 2)
        )

    try:
        sft_args = trl.SFTConfig(
            **training_args,
            max_length=max_length,
            output_dir=output_dir,
            dataset_kwargs=dataset_kwargs,
        )
    except TypeError:
        # Older/newer TRL may not accept every config kwarg; drop unsupported ones.
        import dataclasses

        valid = {f.name for f in dataclasses.fields(trl.SFTConfig)}
        filtered = {k: v for k, v in training_args.items() if k in valid}
        sft_args = trl.SFTConfig(
            **filtered,
            max_length=max_length,
            output_dir=output_dir,
            dataset_kwargs=dataset_kwargs,
        )

    # DistillKit's trainer reads config.loss_functions and config.dataset.eos_label_token_ids.
    dk_config = SimpleNamespace(
        loss_functions=[
            LossFunctionConfig(function=LossFunction.CROSS_ENTROPY, weight=1.0)
        ],
        dataset=SimpleNamespace(eos_label_token_ids=None),
    )

    trainer = DistillationTrainer(
        model=model,
        config=dk_config,
        signal_source=signal_source,
        true_vocab_size=vocab_size,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_args,
        processing_class=tokenizer,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    try:
        trainer.train()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        message = str(exc).lower()
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in message:
            raise SystemExit(
                "GPU out of memory. Lower sequence_length (for example 512), "
                "max_steps, or per_device_train_batch_size; or use a larger GPU "
                "(Colab L4/A100, Kaggle GPU with more VRAM)."
            ) from exc
        raise

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved DistillKit SFT adapter and tokenizer to {output_dir}", flush=True)

    merge_dir = plan.get("merge_dir")
    if merge_dir:
        print(
            f"Merging LoRA adapter into base weights at {merge_dir} (this needs extra RAM/VRAM)",
            flush=True,
        )
        try:
            merged = model.merge_and_unload()
            Path(merge_dir).mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(merge_dir, safe_serialization=True)
            tokenizer.save_pretrained(merge_dir)
            print(f"Saved merged checkpoint to {merge_dir}", flush=True)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                "Adapter was saved but merging failed (often memory-related with 4-bit models). "
                "Merge on a larger machine or load the base model in BF16 and call "
                "PeftModel.from_pretrained(...).merge_and_unload(). "
                f"Original error: {exc}"
            ) from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, help="YAML or JSON training config")
    ap.add_argument(
        "--dry-run", action="store_true", help="Print the resolved plan and exit"
    )
    ap.add_argument("--model", default=None, help="Override config model id/path")
    ap.add_argument("--output-dir", default=None, help="Override config output_dir")
    ap.add_argument("--train-file", default=None, help="Override config train_file")
    ap.add_argument("--val-file", default=None, help="Override config val_file")
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    cfg = load_config(config_path)
    if args.model:
        cfg["model"] = args.model
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.val_file:
        cfg["val_file"] = args.val_file
    plan = build_plan(cfg, config_path)

    if args.dry_run:
        print("DISTILLKIT_SFT_PLAN " + json.dumps(plan, ensure_ascii=False), flush=True)
        return 0
    train(cfg, plan)
    print(
        "DISTILLKIT_SFT_DONE "
        + json.dumps({"output_dir": plan["output_dir"], "model": cfg["model"]}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
