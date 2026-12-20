#!/usr/bin/env python3
"""End-to-end knowledge-injection pipeline for Inkling-2-Mini.

Stages (each verified by parsing its marker line):
  1. scripts/knowledge_data.py   -> train/val JSONL from SFT parquet + wiki text
  2. scripts/train_knowledge.py  -> QLoRA adapter + merged bf16 HF checkpoint
  3. convert_hf_to_gguf.py       -> BF16 GGUF
  4. scripts/auto_compress.py    -> compressed GGUF at --target-bpw + PPL

Writes <out>/summary.json and prints PIPELINE_DONE <out>/summary.json.

Usage:
  uv run --with numpy python scripts/knowledge_pipeline.py \
      --out out/knowledge-run --model <snapshot dir> --max-steps 50
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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
            return json.loads(line[len(prefix):])
    raise SystemExit(f"stage produced no '{marker}' line: {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end knowledge-injection pipeline (data -> QLoRA -> merge -> GGUF -> compress)")
    ap.add_argument("--out", default="out/knowledge-run")
    ap.add_argument("--model", required=True, help="HF snapshot dir (bnb-4bit unsloth checkpoint)")
    ap.add_argument("--sft-root", default="./data/sft", help="root dir of aya/sc2/smoltalk parquet data")
    ap.add_argument("--wiki", nargs="+", default=["calibration.txt", "wiki.train.tokens"])
    ap.add_argument("--llama-dir", default="./llama", help="dir with llama-quantize/llama-perplexity/llama-bench")
    ap.add_argument("--convert-script", default="./llama-src/convert_hf_to_gguf.py")
    ap.add_argument("--imatrix", default="imatrix.gguf")
    ap.add_argument("--target-bpw", type=float, default=2.6)
    ap.add_argument("--max-per-source", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--skip-train", action="store_true", help="reuse <out>/adapter and <out>/merged")
    args = ap.parse_args()

    out = args.out
    os.makedirs(out, exist_ok=True)
    data_dir = os.path.join(out, "data")
    adapter_dir = os.path.join(out, "adapter")
    merged_dir = os.path.join(out, "merged")
    bf16_gguf = os.path.join(out, "Inkling-Knowledge-BF16.gguf")
    quant_gguf = os.path.join(out, "Inkling-Knowledge-2.6bpw.gguf")

    # 1. data prep
    data_summary = run(
        python_for(["pyarrow"])
        + [
            "scripts/knowledge_data.py",
            "--out", data_dir,
            "--sft-root", args.sft_root,
            "--wiki", *args.wiki,
            "--max-per-source", str(args.max_per_source),
        ],
        marker="DATA_DONE",
    )

    # 2. QLoRA train + merge/export
    train_summary = None
    if not args.skip_train:
        train_summary = run(
            python_for(
                ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors", "numpy"],
                torch_cu128=True,
            )
            + [
                "scripts/train_knowledge.py",
                "--model", args.model,
                "--train", os.path.join(data_dir, "train.jsonl"),
                "--val", os.path.join(data_dir, "val.jsonl"),
                "--out", adapter_dir,
                "--export-dir", merged_dir,
                "--max-steps", str(args.max_steps),
                "--seq-len", str(args.seq_len),
            ],
            marker="TRAIN_DONE",
        )

    # 3. convert merged bf16 HF -> BF16 GGUF
    run(
        python_for(["torch", "transformers", "numpy"], torch_cu128=True)
        + [
            args.convert_script,
            merged_dir,
            "--outfile", bf16_gguf,
            "--outtype", "bf16",
        ]
    )

    # 4. compress + evaluate
    compress_summary = run(
        python_for(["numpy"])
        + [
            "scripts/auto_compress.py",
            "--model", bf16_gguf,
            "--out", quant_gguf,
            "--target-bpw", str(args.target_bpw),
            "--llama-dir", args.llama_dir,
            "--imatrix", args.imatrix,
            "--imatrix-sensitivity",
            "--calibration", "calibration.txt",
        ],
        marker="DONE",
    )

    summary_path = os.path.join(out, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "data": data_summary,
                "train": train_summary,
                "compress": compress_summary,
            },
            f,
            indent=2,
        )
    print(f"PIPELINE_DONE {summary_path}", flush=True)


if __name__ == "__main__":
    main()
