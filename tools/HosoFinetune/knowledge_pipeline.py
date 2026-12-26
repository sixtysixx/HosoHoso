#!/usr/bin/env python3
"""End-to-end knowledge-injection pipeline for HF causal-LM checkpoints.

Stages (each verified by parsing its marker line):
  1. tools/HosoFinetune/knowledge_data.py   -> train/val JSONL from SFT parquet + wiki text
  2. tools/HosoFinetune/train_knowledge.py  -> QLoRA adapter + merged bf16 HF checkpoint
  3. convert_hf_to_gguf.py              -> BF16 GGUF
  4. tools/HosoCompress/auto_compress.py    -> compressed GGUF at --target-bpw + PPL

Output GGUF names are derived from the --model basename (or --name).
Writes <out>/summary.json and prints PIPELINE_DONE <out>/summary.json.

Usage:
  uv run --with numpy python tools/HosoFinetune/knowledge_pipeline.py \
      --out out/knowledge-run --model <snapshot dir> \
      --llama-dir <llama.cpp build dir> --convert-script <convert_hf_to_gguf.py> \
      --max-steps 50 [--vision]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FINETUNE_DIR = "tools/HosoFinetune"
COMPRESSION_DIR = "tools/HosoCompress"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
# Pin the CUDA wheel: a bare `--index-url` on uv run replaces PyPI and breaks
# resolving the other --with packages, and plain PyPI torch is CPU-only.
TORCH_SPEC = "torch==2.11.0+cu128"


def python_for(modules: list[str], torch_cu128: bool = False) -> list[str]:
    """Interpreter command that can import all `modules`.

    Reuses sys.executable when the modules are importable there; otherwise runs
    through `uv run --with ...` so the pipeline works from a bare env.
    """
    if all(importlib.util.find_spec(m) is not None for m in modules):
        return [sys.executable]
    uv = shutil.which("uv") or "uv"
    cmd = [uv, "run"]
    for m in modules:
        cmd += ["--with", TORCH_SPEC if (torch_cu128 and m == "torch") else m]
    if torch_cu128:
        cmd += ["--extra-index-url", TORCH_INDEX]
    return cmd + ["python"]


def run(cmd: list[str], marker: str | None = None) -> dict | None:
    """Run a stage with live output; return parsed JSON from the last `marker {json}` line."""
    print("RUN " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    for raw_line in proc.stdout:
        print(raw_line, end="", flush=True)
        for line in raw_line.replace("\r", "\n").splitlines():
            if line:
                lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"stage failed (exit {rc}): {' '.join(cmd)}")
    if marker is None:
        return None
    prefix = marker + " "
    for line in reversed(lines):
        if line.startswith(prefix):
            return json.loads(line[len(prefix) :])
    raise SystemExit(f"stage produced no '{marker}' line: {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="End-to-end knowledge-injection pipeline (data -> QLoRA -> merge -> GGUF -> compress)"
    )
    ap.add_argument("--out", default="out/knowledge-run")
    ap.add_argument(
        "--model", required=True, help="HF snapshot dir (bf16 or bnb-4bit checkpoint)"
    )
    ap.add_argument(
        "--name", default=None, help="output model slug (default: --model basename)"
    )
    ap.add_argument(
        "--sft-root",
        default=None,
        help="root dir of aya/sc2/smoltalk parquet data (omit to use wiki only)",
    )
    ap.add_argument(
        "--wiki", nargs="+", default=["calibration.txt", "wiki.train.tokens"]
    )
    ap.add_argument(
        "--llama-dir",
        required=True,
        help="llama.cpp build directory (llama-quantize, llama-perplexity, llama-bench)",
    )
    ap.add_argument(
        "--convert-script",
        required=True,
        help="path to llama.cpp convert_hf_to_gguf.py",
    )
    ap.add_argument("--imatrix", default="imatrix240.gguf")
    ap.add_argument("--target-bpw", type=float, default=2.6)
    ap.add_argument("--max-per-source", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument(
        "--warmup-ratio",
        type=float,
        default=None,
        help="forwarded to train_knowledge.py if provided",
    )
    ap.add_argument(
        "--lr-scheduler-type",
        default=None,
        help="forwarded to train_knowledge.py if provided",
    )
    ap.add_argument(
        "--attn-implementation",
        default=None,
        choices=["eager", "sdpa", "flash_attention_2"],
        help="forwarded to train_knowledge.py if provided",
    )
    ap.add_argument(
        "--lr", type=float, default=None, help="forwarded to train_knowledge.py"
    )
    ap.add_argument(
        "--lora-r", type=int, default=None, help="forwarded to train_knowledge.py"
    )
    ap.add_argument(
        "--lora-alpha", type=int, default=None, help="forwarded to train_knowledge.py"
    )
    ap.add_argument(
        "--lora-dropout",
        type=float,
        default=None,
        help="forwarded to train_knowledge.py",
    )
    ap.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="forwarded to train_knowledge.py",
    )
    ap.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="forwarded to train_knowledge.py",
    )
    ap.add_argument(
        "--packing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="forwarded to train_knowledge.py",
    )
    ap.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="forwarded to train_knowledge.py",
    )
    ap.add_argument(
        "--eval-steps", type=int, default=None, help="forwarded to train_knowledge.py"
    )
    ap.add_argument(
        "--eval-samples", type=int, default=None, help="forwarded to train_knowledge.py"
    )
    ap.add_argument(
        "--offload-experts",
        type=str,
        default=None,
        help="forwarded to train_knowledge.py",
    )
    ap.add_argument(
        "--skip-train", action="store_true", help="reuse <out>/adapter and <out>/merged"
    )
    ap.add_argument(
        "--vision",
        action="store_true",
        help="include the vision tower in training and export (Qwen4)",
    )
    ap.add_argument(
        "--abliterate-direction",
        default=None,
        help="path to refusal direction .npy/.npz; forwarded to auto_compress.py",
    )
    ap.add_argument(
        "--abliterate-layer",
        type=int,
        default=16,
        help="residual layer for abliteration (default 16)",
    )
    ap.add_argument(
        "--abliterate-strength",
        type=float,
        default=1.5,
        help="abliteration strength multiplier (default 1.5)",
    )
    args = ap.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)
    data_dir = os.path.join(out, "data")
    adapter_dir = os.path.join(out, "adapter")
    merged_dir = os.path.join(out, "merged")
    raw_slug = args.name or os.path.basename(os.path.normpath(args.model))
    slug = (
        "".join(c if c.isalnum() or c in "-_." else "-" for c in raw_slug).strip("-")
        or "model"
    )
    bf16_gguf = os.path.join(out, f"{slug}-Knowledge-BF16.gguf")
    quant_gguf = os.path.join(out, f"{slug}-Knowledge-{args.target_bpw:g}bpw.gguf")

    # 1. data prep
    data_cmd = [
        f"{FINETUNE_DIR}/knowledge_data.py",
        "--out",
        data_dir,
        "--wiki",
        *args.wiki,
        "--max-per-source",
        str(args.max_per_source),
    ]
    if args.sft_root:
        data_cmd += ["--sft-root", args.sft_root]
    if args.vision:
        data_cmd += ["--vision"]
    data_summary = run(
        python_for(["pyarrow"]) + data_cmd,
        marker="DATA_DONE",
    )

    # 2. QLoRA train + merge/export
    train_summary = None
    if not args.skip_train:
        train_cmd = [
            f"{FINETUNE_DIR}/train_knowledge.py",
            "--model",
            args.model,
            "--train",
            os.path.join(data_dir, "train.jsonl"),
            "--val",
            os.path.join(data_dir, "val.jsonl"),
            "--out",
            adapter_dir,
            "--export-dir",
            merged_dir,
            "--max-steps",
            str(args.max_steps),
            "--seq-len",
            str(args.seq_len),
        ]
        if args.warmup_ratio is not None:
            train_cmd += ["--warmup-ratio", str(args.warmup_ratio)]
        if args.lr_scheduler_type is not None:
            train_cmd += ["--lr-scheduler-type", args.lr_scheduler_type]
        if args.attn_implementation is not None:
            train_cmd += ["--attn-implementation", args.attn_implementation]
        if args.lr is not None:
            train_cmd += ["--lr", str(args.lr)]
        if args.lora_r is not None:
            train_cmd += ["--lora-r", str(args.lora_r)]
        if args.lora_alpha is not None:
            train_cmd += ["--lora-alpha", str(args.lora_alpha)]
        if args.lora_dropout is not None:
            train_cmd += ["--lora-dropout", str(args.lora_dropout)]
        if args.weight_decay is not None:
            train_cmd += ["--weight-decay", str(args.weight_decay)]
        if args.max_grad_norm is not None:
            train_cmd += ["--max-grad-norm", str(args.max_grad_norm)]
        if args.packing is not None:
            train_cmd += ["--packing" if args.packing else "--no-packing"]
        if args.early_stopping_patience is not None:
            train_cmd += [
                "--early-stopping-patience",
                str(args.early_stopping_patience),
            ]
        if args.eval_steps is not None:
            train_cmd += ["--eval-steps", str(args.eval_steps)]
        if args.eval_samples is not None:
            train_cmd += ["--eval-samples", str(args.eval_samples)]
        if args.offload_experts is not None:
            train_cmd += ["--offload-experts", str(args.offload_experts)]
        if args.vision:
            train_cmd += ["--vision"]
        train_summary = run(
            python_for(
                [
                    "torch",
                    "transformers",
                    "peft",
                    "bitsandbytes",
                    "accelerate",
                    "safetensors",
                    "numpy",
                    "tiktoken",
                ],
                torch_cu128=True,
            )
            + train_cmd,
            marker="TRAIN_DONE",
        )
    # 3. convert merged bf16 HF -> BF16 GGUF
    convert_cmd = [
        args.convert_script,
        merged_dir,
        "--outfile",
        bf16_gguf,
        "--outtype",
        "bf16",
    ]
    if args.vision:
        convert_cmd += ["--mmproj", os.path.join(merged_dir, "mmproj-F16.gguf")]
    run(
        python_for(["torch", "transformers", "numpy", "tiktoken"], torch_cu128=True)
        + convert_cmd
    )

    # 4. compress + evaluate
    calibration_file = "calibration.txt"
    compress_cmd = [
        f"{COMPRESSION_DIR}/auto_compress.py",
        "--model",
        bf16_gguf,
        "--out",
        quant_gguf,
        "--target-bpw",
        str(args.target_bpw),
        "--llama-dir",
        args.llama_dir,
        "--imatrix",
        args.imatrix,
        "--imatrix-sensitivity",
        "--calibration",
        calibration_file,
    ]
    if args.abliterate_direction:
        compress_cmd += [
            "--abliterate-direction",
            args.abliterate_direction,
            "--abliterate-layer",
            str(args.abliterate_layer),
            "--abliterate-strength",
            str(args.abliterate_strength),
        ]
    compress_summary = run(
        python_for(["numpy"]) + compress_cmd,
        marker="DONE",
    )

    summary = {
        "data": data_summary,
        "train": train_summary,
        "compress": compress_summary,
    }
    if calibration_file:
        summary["calibration_file"] = calibration_file
    if args.imatrix:
        summary["imatrix"] = args.imatrix

    summary_path = os.path.join(out, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"PIPELINE_DONE {summary_path}", flush=True)


if __name__ == "__main__":
    main()
