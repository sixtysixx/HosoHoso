# Swaggifier components

Swaggifier is split into separate components so each workflow has its own documentation and entry point. Start with the component you need:

## Swaggifier

The desktop app, CLI entry point, backend selection, build and script discovery. See [Swaggifier](swaggifier.md).

- GUI executable: `tools/swaggifier/gui/bin/swaggifier.exe` (Wails3/Go + web frontend).
- CLI entry point: `uv run --with numpy python tools/swaggifier/compression/auto_compress.py --help`.
- GUI details: [GUI](gui.md).

## Swaggified Compression

The GGUF quantization and evaluation pipeline: sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ preprocessing, PPL and `llama-bench`, presets (`--speed`, `--quality-4bit`, `--asymmetric`, `--nemochonk`, ...), and safeguards. See [Swaggified Compression](compression.md).

Measured presets are model-dependent. Full measurements, evidence paths and caveats: [measured results](results.md).

## Swaggified Finetune

The fine-tuning and knowledge-injection workflow: benchmark-derived SFT data, Arcee DistillKit QLoRA on Kaggle/Colab, `train_knowledge.py` / `knowledge_pipeline.py`, adapter export and conversion to a BF16 GGUF source. See [Swaggified Finetune](finetune.md).

The companion notebook is [`notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb`](../../notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb).

## Swaggifier Native Packs

Build the native Swaggifier engine, convert checkpoints to `.swaggifier` packs, and serve or benchmark them. See [Swaggifier Native Packs](swaggifier-packs.md).

## Abliteration

Refusal-direction removal before allocation and quantization, with the direction format, supported tensors and formula. See [Abliteration](abliteration.md).

## Other tools

| Path | Component |
| --- | --- |
| `tools/swaggifier/compression/auto_compress.py` | Swaggified Compression core |
| `tools/swaggifier/compression/awq_scale.py` | AWQ per-channel scaling |
| `tools/swaggifier/compression/gptq_feedback.py`, `gptq_lite.py` | GPTQ preprocessing / prototype |
| `tools/swaggifier/compression/qwen4_expert_stats_gguf.py` | Expert covariance stats for GPTQ |
| `tools/swaggifier/compression/split_ngram.py` | PLE n-gram shard split |
| `tools/swaggifier/abliteration/abliterate.py` | Abliteration |
| `tools/swaggifier/finetune/knowledge_data.py`, `train_knowledge.py`, `knowledge_pipeline.py` | Swaggified Finetune |
| `tools/swaggifier/common/gguf_io.py`, `resolve_hf.py` | Shared GGUF/HF helpers |
| `tools/swaggifier/tuning/mtp_tune.py`, `runtime_tune.py`, `scale_tuning.py` | Runtime/MTP/scale tuning helpers |
| `tools/swaggifier/gui/` | Swaggifier desktop GUI |

## Model notes

- NemoChonk (Mistral 5 Nano/Flash): [NemoChonk guide](../guides/nemochonk.md), [NemoChonk precision](../precision/nemochonk.md).
- Qwen4 fine-tune workflow: [Swaggified Finetune](finetune.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `tools/swaggifier/` | Component tree: `common/`, `compression/`, `finetune/`, `abliteration/`, `tuning/`, `gui/`, `tests/` |
| `tools/swaggifier/gui/` | Wails3 GUI app (Go backend + vanilla-JS frontend); exe at `tools/swaggifier/gui/bin/swaggifier.exe` |
| `tools/swaggifier/tests/` | Unit tests for compression, knowledge and abliteration scripts (`test_swaggifier.py`, `test_knowledge_data.py`, `test_abliterate.py`) |
| `docs/compression/` | Component docs: `index.md`, `swaggifier.md`, `compression.md`, `finetune.md`, `swaggifier-packs.md`, `abliteration.md`, `gui.md`, `results.md` |
| `docs/compression/results/` | Bench, PPL, type-map and log evidence |
| large artifacts and logs | Gitignored and regenerable; keep them out of the repo |

## Requirements / notes

- GPU: benches/PPL assume a free GPU (no co-resident inference server); imatrix generation must be CPU-only (`-dev none`) on this llama.cpp build.
- Disk: BF16 sources and scaled-BF16 AWQ intermediates are large (tens of GB each); reserve room for the output GGUF and pack.
- Measured presets are model-dependent; re-measure PPL and throughput for any new model before treating a preset as a quality target.
- Honest gaps: see [measured results](results.md) "Honest gaps".
