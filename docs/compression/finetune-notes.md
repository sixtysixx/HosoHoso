# Finetune caveats and hardware notes

Back to [HosoHoso Finetune](finetune.md).

## Caveats

- **Benchmark contamination:** training on benchmark items inflates exact-item scores. Keep a held-out split and report results on fresh or private data.
- **Licenses:** benchmark datasets retain their upstream licenses. Qwen4 weights are Apache-2.0. NemoChonk weights use the Mistral 5 Ecosystem Open-Weight License.
- **Memory:** merging a 35B model and converting to GGUF need substantial RAM/disk. Plan for tens of GB of free disk on Colab/Kaggle.
- **HosoHoso presets:** `--speed` requires `--imatrix`; always `--dry-run` first and compare PPL / held-out benchmark results against the NVFP4 baseline.

## Local exploration on RTX 4080 SUPER (16 GB, sm_89)

Validated locally without modifying the shipped pipeline:

- `tools/HosoBench/benchmarks/make_finetune_data.py --in-dir data/benchmarks/datasets --out-dir .omp/finetune-exp --val-frac 0.15 --format chatml` produced 324 train and 61 validation `{"text": ...}` records from the local benchmark JSONLs (eval-only tasks skipped, chain-of-thought preserved).
- `tools/HosoBench/benchmarks/distillkit_sft.py --config .omp/finetune-exp/distillkit_qwen4.json --dry-run` validated the QLoRA plan (`Qwen/Qwen4-35B-A3B`, 4-bit, LoRA `r=16`/`alpha=32`, `max_steps=200`, sequence length 1024, cosine schedule, warmup 0.03).
- `train_knowledge.py` and `knowledge_pipeline.py` now expose `--warmup-ratio`, `--lr-scheduler-type`, tokenizer saving, `--eval-steps` + `load_best_model_at_end`, and record `trainable_params`, `peak_cuda_mb`, `calibration_file`, and `imatrix` in their markers/summary.

Local QLoRA training was not executed here: this machine's `.venv` has CPU-only `torch 2.16.0+cpu` without `peft`, `bitsandbytes`, `accelerate`, or `datasets`, and `models/` contains `.hosohoso` packs rather than an HF BF16 Qwen4 checkpoint. Use the Colab/Kaggle path above (or a CUDA-enabled venv plus the HF checkpoint) for actual training.

For quality recovery at equal pack size, a domain-balanced calibration text was prepared by mixing the 324 reasoning/code/tool-call examples with 2 MB of the existing `artifacts/swaggifier/calibration.txt`; the existing `artifacts/swaggifier/imatrix*.gguf` files can seed an imatrix re-quantization experiment with `auto_compress.py --imatrix-sensitivity --speed`.
