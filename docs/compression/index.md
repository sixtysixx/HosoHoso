# HosoHoso components

HosoHoso is split into separate components so each workflow has its own documentation and entry point. Start with the component you need.

## Components

| Component | What it covers | Details |
| --- | --- | --- |
| **HosoHoso** | Desktop GUI, CLI entry point, backends, build and script discovery | [hosohoso.md](hosohoso.md) |
| **HosoHoso Compression** | Sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ, PPL/bench, presets | [compression.md](compression.md) |
| **HosoHoso Finetune** | Benchmark-derived SFT data, DistillKit QLoRA, knowledge training, export | [finetune.md](finetune.md) |
| **HosoHoso Native Packs** | Build, convert, serve and bench `.hosohoso` packs | [hosohoso-packs.md](hosohoso-packs.md) |
| **Abliteration** | Refusal-direction removal before compression, plus optional Oathburn uncensoring | [abliteration.md](abliteration.md) |
| **GUI** | Wails3 desktop app details | [gui.md](gui.md) |
| **Results** | Measured PPL, throughput, model findings, and evidence provenance | [results.md](results.md) |
| **Benchmarks** | Dataset adapters, runner, model matrix, results, PDFs, Lean invariants | [benchmarks](../benchmarks/index.md) |

- GUI executable: `tools/hosohoso/gui/bin/hosohoso.exe` (Wails3/Go + web frontend).
- CLI entry point: `uv run --with numpy python tools/hosohoso/compression/auto_compress.py --help`.
- Qwen4 fine-tune guide: [finetune_qwen4_hosohoso.md](../guides/finetune_qwen4_hosohoso.md).

## HosoHoso Compression

The GGUF quantization and evaluation pipeline: sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ preprocessing, PPL and `llama-bench`, presets (`--speed`, `--quality-4bit`, `--asymmetric`, `--nemochonk`, ...), and safeguards. See [HosoHoso Compression](compression.md).

Measured presets are model-dependent. Full measurements, evidence paths and caveats: [measured results](results.md).

## HosoHoso Finetune

The fine-tuning and knowledge-injection workflow: benchmark-derived SFT data, Arcee DistillKit QLoRA on Kaggle/Colab, `train_knowledge.py` / `knowledge_pipeline.py`, adapter export and conversion to a BF16 GGUF source. See [HosoHoso Finetune](finetune.md).

The companion notebook is [`notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb`](../../notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb).

## HosoHoso Native Packs

Build the native HosoHoso engine, convert checkpoints to `.hosohoso` packs, and serve or benchmark them. See [HosoHoso Native Packs](hosohoso-packs.md), [the `.hosohoso` file](../model-file.md), and [file format changes](../hosohoso-file-changelog.md).

## Abliteration and Oathburn

Refusal-direction removal before allocation and quantization, with the direction format, supported tensors and formula. Optional Oathburn uncensoring is an external stage invoked only with `--uncensor oathburn`. See [Abliteration](abliteration.md).

## Tools and scripts map

| Area | Path | Entry points |
| --- | --- | --- |
| Compression | `tools/hosohoso/compression/` | `auto_compress.py` (presets, allocation, imatrix, PPL/bench), `awq_scale.py`, `gptq_feedback.py`, `gptq_lite.py`, `qwen4_expert_stats_gguf.py`, `split_ngram.py` |
| Abliteration / Oathburn | `tools/hosohoso/abliteration/` | `abliterate.py`, `oathburn_stage.py` |
| Finetune | `tools/hosohoso/finetune/` | `knowledge_data.py`, `train_knowledge.py`, `knowledge_pipeline.py` |
| Tuning | `tools/hosohoso/tuning/` | `runtime_tune.py`, `mtp_tune.py`, `scale_tuning.py` |
| GUI | `tools/hosohoso/gui/` | Wails3 app (`appservice.go`, `main.go`, `frontend/`) |
| Component tests | `tools/hosohoso/tests/` | `test_hosohoso.py`, `test_knowledge_data.py`, `test_abliterate.py`, `test_oathburn_stage.py` |
| Shared helpers | `tools/hosohoso/common/` | `gguf_io.py`, `resolve_hf.py` |
| Benchmarks | `tools/benchmarks/` | `fetch_benchmarks.py`, `run_benchmarks.py`, `run_model_matrix.py`, `make_finetune_data.py`, `distillkit_sft.py`, `tool_calling.py`, `lean_facts.py` |
| Benchmark invariants | `tests/lean/` | `BenchmarkInvariants.lean`, exercised by `tools/test_benchmarks_lean.py` |
| Migrations | `tools/migrations/` | `hosohoso_v1_to_v2.py`, `config_v1_to_v2.py` |
| Quality suite | `tools/quality_suite/` | `score.py`, `hosohoso_score.py`, `extract.py`, `analysis.py`, `gen.py`, `make_req.py`, `slim_ref.py` |
| Convert | `tools/convert/` | `convert.py`, `checkpoint_*.py`, `nemochonk_pack.py`, `stq_pack.py`, `verify_pack.py`, `model_sections.py`, `legacy_pack.py` |
| Eval runners | `scripts/` | `eval_suite.py`, `run_benchmarks.py`, `summarize.py`, `sampler_http.py` |
| Benchmark docs | `docs/benchmarks/` | `index.md`, `results.md`, `index.pdf`, `results.pdf` |

## Repository layout

| Path | Contents |
| --- | --- |
| `tools/hosohoso/` | Component tree: `common/`, `compression/`, `finetune/`, `abliteration/`, `tuning/`, `gui/`, `tests/` |
| `tools/hosohoso/gui/` | Wails3 GUI app (Go backend + vanilla-JS frontend); exe at `tools/hosohoso/gui/bin/hosohoso.exe` |
| `tools/hosohoso/tests/` | Unit tests for compression, knowledge, abliteration, and Oathburn stage scripts |
| `tools/benchmarks/` | Benchmark catalog/adapters, runner, model matrix, SFT generation, DistillKit launcher, Lean facts |
| `tools/migrations/` | `.hosohoso` v1-to-v2 and server config v1-to-v2 converters |
| `tools/quality_suite/` | Quality-suite scoring and reference extraction |
| `tools/convert/` | Checkpoint/GGUF-to-`.hosohoso` conversion and pack verification |
| `scripts/` | IFEval/HumanEval eval runners and benchmark helpers |
| `tests/lean/` | Lean benchmark invariants |
| `docs/compression/` | Component docs: `index.md`, `hosohoso.md`, `compression.md`, `finetune.md`, `hosohoso-packs.md`, `abliteration.md`, `gui.md`, `results.md` |
| `docs/compression/results/` | Historical bench, PPL, type-map, and log evidence (raw filenames retain pre-rename provenance) |
| `docs/benchmarks/` | Benchmark docs, matrix results, and PDFs |
| `large artifacts and logs` | Gitignored and regenerable; keep them out of the repo |

## Model notes

- NemoChonk (Mistral 5 Nano/Flash): [NemoChonk guide](../guides/nemochonk.md), [NemoChonk model](../models/nemochonk.md), [NemoChonk precision](../precision/nemochonk.md), [NemoChonk pack](../model-file/nemochonk.md).
- Qwen4 fine-tune workflow: [HosoHoso Finetune](finetune.md), [Qwen4 fine-tune guide](../guides/finetune_qwen4_hosohoso.md).
- Benchmark matrix and evidence: [benchmarks](../benchmarks/index.md), [matrix results](../benchmarks/results.md).

## Requirements / notes

- GPU: benches/PPL assume a free GPU (no co-resident inference server); imatrix generation must be CPU-only (`-dev none`) on this llama.cpp build.
- Build targets: CMake defaults to Blackwell (`sm_120` on x86-64, `sm_121` on Arm64); Ada (`sm_89`) uses `-DCMAKE_CUDA_ARCHITECTURES=89` or `build_hoso.cmd` on Windows. `-DHOSOHOSO_MODELS` is required.
- Disk: BF16 sources and scaled-BF16 AWQ intermediates are large (tens of GB each); reserve room for the output GGUF and pack.
- Measured presets are model-dependent; re-measure PPL and throughput for any new model before treating a preset as a quality target.
- Honest gaps: see [measured results](results.md) "Honest gaps".
