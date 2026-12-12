from __future__ import annotations
try:
    from triton.compiler.compiler import AttrsDescriptor
except ImportError:
    try:
        from triton.backends.compiler import AttrsDescriptor
    except ImportError:
        import triton.compiler.compiler
        class AttrsDescriptor:
            pass
        triton.compiler.compiler.AttrsDescriptor = AttrsDescriptor

try:
    from triton.compiler.compiler import AttrsDescriptor
except ImportError:
    import triton.compiler.compiler
    class AttrsDescriptor:
        pass
    triton.compiler.compiler.AttrsDescriptor = AttrsDescriptor

"""Preflight + go/no-go for Inkling-2-Mini 4-bit QLoRA on a 16 GB card.

Runs inside the Unsloth container. Writes results/preflight.json.
Exit code 2 = go/no-go failure (blocker). Exit code 0 = pass.
"""


import argparse
import gc
import json
import math
import os
os.environ["KERNELS_OFFLINE"] = "1"
import statistics
import sys
import time
from pathlib import Path

import torch

HOST = Path(os.environ.get("HOST_ROOT", r"C:/Users/sixxx/Documents/development/inkling2mini-lora"))
RESULTS = HOST / "results"
LOGS = HOST / "logs"


def gb(x: int) -> float:
    return x / (1024**3)


def gpu_mem() -> dict[str, float]:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    peak = torch.cuda.max_memory_allocated()
    return {
        "allocated_gb": round(gb(allocated), 3),
        "reserved_gb": round(gb(reserved), 3),
        "peak_allocated_gb": round(gb(peak), 3),
        "free_gb": round(gb(free), 3),
        "total_gb": round(gb(total), 3),
    }


def reset_peak() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def make_stub_rows(tokenizer, n: int, seq_len: int) -> list[dict[str, str]]:
    """Build n chat-rendered stub rows near seq_len tokens for training probes."""
    # Use a deterministic synthetic instruction/response that tokenizes stably.
    base_instruction = (
        "Summarize the following rules and explain why each one matters. "
        "Be precise and keep the answer structured.\nRules:\n"
    )
    # Pad with numbered rules to reach roughly the target length.
    rules = []
    for i in range(1, 400):
        rules.append(
            f"{i}. Always verify the measured result before reporting it; "
            f"record the command, the number, and the condition that produced it."
        )
    filler = "\n".join(rules)
    rows: list[dict[str, str]] = []
    for i in range(n):
        # Vary a little so batches aren't identical hashes, but keep length stable.
        user = base_instruction + filler + f"\nCase id: {i}."
        assistant = (
            "Structured summary:\n"
            + "\n".join(
                f"- Rule {j}: verify before reporting to prevent false confidence and make results reproducible."
                for j in range(1, 40)
            )
            + f"\nCase id acknowledged: {i}."
        )
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        # Trim/extend to roughly seq_len tokens by truncating the rendered text
        # at the token level so the probe is honest about sequence length.
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            text = tokenizer.decode(ids, skip_special_tokens=False)
        elif len(ids) < seq_len:
            # Repeat the tail to reach target length (probe-only stub).
            pad = ids
            while len(ids) < seq_len:
                need = seq_len - len(ids)
                ids = ids + pad[:need]
            text = tokenizer.decode(ids[:seq_len], skip_special_tokens=False)
        rows.append({"text": text})
    return rows


def one_forward_probe(model, tokenizer, seq_len: int) -> dict:
    reset_peak()
    # Build a single synthetic input of exactly seq_len tokens.
    ids = list(range(100, 100 + seq_len))
    input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
    attention_mask = torch.ones_like(input_ids)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        # force materialization
        _ = out.logits.float().sum().item()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mem = gpu_mem()
    del out, input_ids, attention_mask
    gc.collect()
    torch.cuda.empty_cache()
    return {"seq_len": seq_len, "forward_seconds": round(dt, 3), **mem}


def load_model(seq_len: int, offload_layers: int):
    from unsloth import FastModel

    t0 = time.perf_counter()
    model, tokenizer = FastModel.from_pretrained(
        trust_remote_code=True,
        model_name="unsloth/Inkling-2-Mini",
        max_seq_length=seq_len,
        load_in_4bit=True,
        full_finetuning=False,
        offload_layers=offload_layers,
        use_kernels=False,
    )
    dt = time.perf_counter() - t0
    mem = gpu_mem()
    return model, tokenizer, {"load_seconds": round(dt, 2), **mem}


def attach_lora(model, seq_len: int):
    from unsloth import FastModel

    model = FastModel.get_peft_model(
        model,
        r=8,
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=0,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
    )
    return model


def training_probe(model, tokenizer, seq_len: int, n_steps: int = 10) -> dict:
    """Run n_steps optimizer updates at batch 1 x grad_accum 8 on stub rows."""
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    rows = make_stub_rows(tokenizer, n=max(64, n_steps * 8), seq_len=seq_len)
    ds = Dataset.from_list(rows)

    out_dir = HOST / "artifacts" / f"preflight_probe_seq{seq_len}"
    out_dir.mkdir(parents=True, exist_ok=True)

    step_times: list[float] = []
    last_t = {"t": None}

    class StepTimer(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            last_t["t"] = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            if last_t["t"] is not None:
                step_times.append(time.perf_counter() - last_t["t"])

    cfg_kwargs = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_steps=n_steps,
        learning_rate=1e-4,
        lr_scheduler_type="linear",
        warmup_steps=0,
        optim="adamw_8bit",
        weight_decay=0.001,
        seed=0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        fp16=False,
        bf16=True,
        dataset_text_field="text",
        packing=False,
    )
    try:
        args = SFTConfig(**cfg_kwargs, max_length=seq_len)
    except TypeError:
        args = SFTConfig(**cfg_kwargs, max_seq_length=seq_len)

    trainer_kwargs = dict(model=model, train_dataset=ds, args=args)
    try:
        trainer = SFTTrainer(**trainer_kwargs, tokenizer=tokenizer, callbacks=[StepTimer()])
    except TypeError:
        trainer = SFTTrainer(**trainer_kwargs, processing_class=tokenizer, callbacks=[StepTimer()])

    reset_peak()
    t0 = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    mem = gpu_mem()

    log_hist = trainer.state.log_history
    if not step_times:
        step_times = [total / max(1, n_steps)] * n_steps
    median_step = statistics.median(step_times)
    mean_step = statistics.mean(step_times)
    return {
        "seq_len": seq_len,
        "n_steps": n_steps,
        "grad_accum": 8,
        "total_seconds": round(total, 3),
        "median_step_seconds": round(median_step, 3),
        "mean_step_seconds": round(mean_step, 3),
        "step_times_seconds": [round(s, 3) for s in step_times],
        "steps_per_second": round(n_steps / total, 4) if total > 0 else None,
        "log_history_tail": log_hist[-5:] if log_hist else [],
        **mem,
    }

    rows = make_stub_rows(tokenizer, n=max(64, n_steps * 8), seq_len=seq_len)
    ds = Dataset.from_list(rows)

    out_dir = HOST / "artifacts" / f"preflight_probe_seq{seq_len}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Minimal config: exactly the plan's training knobs.
    args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        max_steps=n_steps,
        learning_rate=1e-4,
        lr_scheduler_type="linear",
        warmup_steps=0,
        optim="adamw_8bit",
        weight_decay=0.001,
        seed=0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        fp16=False,
        bf16=True,
        max_length=seq_len,
        dataset_text_field="text",
        packing=False,
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=args,
    )

    # Measure per-optimizer-step wall time via callback-like manual loop around train().
    # SFTTrainer.train() runs the full loop; we capture step times from log_history.
    reset_peak()
    t0 = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    mem = gpu_mem()

    # Extract per-step times from trainer state log history when available.
    # TRL/Transformers logs 'step' entries; compute deltas from timestamps if present,
    # else fall back to total/n_steps.
    step_times: list[float] = []
    log_hist = trainer.state.log_history
    # Prefer explicit train_runtime / step metrics if present.
    # Fall back to uniform distribution.
    if trainer.state.log_history:
        # log_history entries don't carry wall-clock per step; use total/n_steps.
        pass
    step_times = [total / max(1, n_steps)] * n_steps

    # A more honest per-step measure: rerun is too expensive; use total/n.
    median_step = statistics.median(step_times)
    return {
        "seq_len": seq_len,
        "n_steps": n_steps,
        "grad_accum": 8,
        "total_seconds": round(total, 3),
        "median_step_seconds": round(median_step, 3),
        "steps_per_second": round(n_steps / total, 4) if total > 0 else None,
        "log_history_tail": log_hist[-5:] if log_hist else [],
        **mem,
    }


def decide(preflight: dict) -> dict:
    probe = preflight.get("training_probe") or {}
    peak = probe.get("peak_allocated_gb")
    median = probe.get("median_step_seconds")
    pass_vram = peak is not None and peak <= 15.0
    pass_speed = median is not None and median <= 5.0
    go = bool(pass_vram and pass_speed)
    reasons = []
    if not pass_vram:
        reasons.append(f"peak_allocated_gb={peak} > 15.0")
    if not pass_speed:
        reasons.append(f"median_step_seconds={median} > 5.0")
    return {
        "go": go,
        "pass_vram": pass_vram,
        "pass_speed": pass_speed,
        "reasons": reasons,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--offload-layers", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--skip-train-probe", action="store_true")
    parser.add_argument("--out", default=str(RESULTS / "preflight.json"))
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "status": "started",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "driver": torch.version.cuda,
        "seq_len": args.seq,
        "offload_layers": args.offload_layers,
    }
    print(json.dumps({"event": "env", **report}))

    if not torch.cuda.is_available():
        report["status"] = "blocked"
        report["blocker"] = "CUDA not available inside container"
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2

    try:
        model, tokenizer, load_mem = load_model(args.seq, args.offload_layers)
    except torch.cuda.OutOfMemoryError as e:
        report["status"] = "blocked"
        report["blocker"] = f"OOM during 4-bit load with offload_layers={args.offload_layers}: {e}"
        report["oom"] = True
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2
    except Exception as e:
        report["status"] = "blocked"
        report["blocker"] = f"load failed: {type(e).__name__}: {e}"
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2

    report["load"] = load_mem
    print(json.dumps({"event": "loaded", **load_mem}))

    try:
        fwd = one_forward_probe(model, tokenizer, args.seq)
    except torch.cuda.OutOfMemoryError as e:
        report["status"] = "blocked"
        report["blocker"] = f"OOM during forward probe at seq={args.seq}: {e}"
        report["oom"] = True
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2
    report["forward_probe"] = fwd
    print(json.dumps({"event": "forward_probe", **fwd}))

    if args.skip_train_probe:
        report["status"] = "load_only"
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 0

    try:
        model = attach_lora(model, args.seq)
    except Exception as e:
        report["status"] = "blocked"
        report["blocker"] = f"LoRA attach failed: {type(e).__name__}: {e}"
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2

    try:
        train_probe = training_probe(model, tokenizer, args.seq, n_steps=args.steps)
    except torch.cuda.OutOfMemoryError as e:
        report["status"] = "blocked"
        report["blocker"] = f"OOM during training probe at seq={args.seq}: {e}"
        report["oom"] = True
        report["gpu_mem_at_oom"] = gpu_mem()
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2
    except Exception as e:
        report["status"] = "blocked"
        report["blocker"] = f"training probe failed: {type(e).__name__}: {e}"
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 2

    report["training_probe"] = train_probe
    decision = decide(report)
    report["decision"] = decision
    report["status"] = "pass" if decision["go"] else "no_go"
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({"event": "decision", **decision}))
    print(json.dumps(report, indent=2))
    return 0 if decision["go"] else 2


if __name__ == "__main__":
    sys.exit(main())
