# HosoHoso components

HosoHoso is split into separate components so each workflow has its own documentation and entry point. Start with the component you need.

## Components

| Component | What it covers | Details |

| --- | --- | --- |

| **HosoHoso** | Desktop GUI, CLI entry point, backends, build and script discovery | [hosohoso.md](hosohoso.md) |

| **HosoQuantize** | Sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ, PPL/bench, presets | [compression.md](compression.md) |

| **HosoFinetune** | Benchmark-derived SFT data, DistillKit QLoRA, knowledge training, export | [finetune.md](finetune.md) |

| **HosoHoso Native Packs** | Build, convert, serve and bench `.hosohoso` packs | [hosohoso-packs.md](hosohoso-packs.md) |

| **HosoNuke** | Refusal-direction removal before compression, plus optional Oathburn uncensoring | [abliteration.md](abliteration.md) |

| **GUI** | Wails3 desktop app details | [gui.md](gui.md) |

| **Results** | Measured PPL, throughput, model findings, and evidence provenance | [results.md](results.md) |

| **Benchmarks** | Dataset adapters, runner, model matrix, results, PDFs, Lean invariants | [benchmarks](../benchmarks/index.md) |

- GUI executable: `tools/HosoUI/bin/hosotoolkit.exe` (Wails3/Go + web frontend).

- CLI entry point: `uv run --with numpy python tools/HosoCompress/auto_compress.py --help`.

- Qwen4 fine-tune guide: [finetune_qwen4_hosohoso.md](../guides/finetune_qwen4_hosohoso.md).

## HosoQuantize

The GGUF quantization and evaluation pipeline: sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ preprocessing, PPL and `llama-bench`, presets (`--speed`, `--quality-4bit`, `--asymmetric`, `--nemochonk`, ...), and safeguards. See [HosoQuantize](compression.md).

Measured presets are model-dependent. Full measurements, evidence paths and caveats: [measured results](results.md).

## HosoFinetune

The fine-tuning and knowledge-injection workflow: benchmark-derived SFT data, Arcee DistillKit QLoRA on Kaggle/Colab, `train_knowledge.py` / `knowledge_pipeline.py`, adapter export and conversion to a BF16 GGUF source. See [HosoFinetune](finetune.md).

The companion notebook is [`notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb`](../../notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb).

## HosoHoso Native Packs

Build the native HosoHoso engine, convert checkpoints to `.hosohoso` packs, and serve or benchmark them. See [HosoHoso Native Packs](hosohoso-packs.md), [the `.hosohoso` file](../model-file.md), and [file format changes](../hosohoso-file-changelog.md).

## HosoNuke and Oathburn

Refusal-direction removal before allocation and quantization, with the direction format, supported tensors and formula. Optional Oathburn uncensoring is an external stage invoked only with `--uncensor oathburn`. See [HosoNuke](abliteration.md).

## Tools and scripts map

| Area | Path | Entry points |

| --- | --- | --- |

| HosoQuantize | `tools/HosoCompress/` | `auto_compress.py` (presets, allocation, imatrix, PPL/bench), `awq_scale.py`, `gptq_feedback.py`, `gptq_lite.py`, `qwen4_expert_stats_gguf.py`, `split_ngram.py` |

| HosoNuke / Oathburn | `tools/HosoNuke/` | `abliterate.py`, `oathburn_stage.py` |

| HosoFinetune | `tools/HosoFinetune/` | `knowledge_data.py`, `train_knowledge.py`, `knowledge_pipeline.py` |

| Tuning | `tools/HosoTune/` | `runtime_tune.py`, `mtp_tune.py`, `scale_tuning.py` |

| GUI | `tools/HosoUI/` | Wails3 app (`appservice.go`, `main.go`, `frontend/`) |

| Component tests | `tools/HosoVerify/tests/Python/` | `test_hosohoso.py`, `test_knowledge_data.py`, `test_abliterate.py`, `test_oathburn_stage.py` |

| Shared helpers | `tools/HosoHelper/` | `gguf_io.py`, `resolve_hf.py` |

| Benchmarks | `tools/HosoBench/benchmarks/` | `fetch_benchmarks.py`, `run_benchmarks.py`, `run_model_matrix.py`, `make_finetune_data.py`, `distillkit_sft.py`, `tool_calling.py`, `lean_facts.py` |

| Benchmark invariants | `tests/lean/` | `BenchmarkInvariants.lean`, exercised by `tools/HosoVerify/tests/Python/test_benchmarks_lean.py` |

| Migrations | `tools/HosoMigrate/` | `hosohoso_v1_to_v2.py`, `config_v1_to_v2.py` |

| Quality suite | `tools/HosoBench/quality_suite/` | `score.py`, `hosohoso_score.py`, `extract.py`, `analysis.py`, `gen.py`, `make_req.py`, `slim_ref.py` |

| Convert | `tools/HosoBuild/` | `convert.py`, `checkpoint_*.py`, `nemochonk_pack.py`, `stq_pack.py`, `verify_pack.py`, `model_sections.py`, `legacy_pack.py` |

| Eval runners | `tools/HosoBench/scripts/` | `eval_suite.py`, `run_benchmarks.py`, `summarize.py`, `sampler_http.py` |
| HosoForge | `tools/HosoForge/` | `python -m hosoforge` (dense-to-MoE GGUF conversion) |
| HosoVerify | `tools/HosoVerify/` | `tests/` and `checks/` for the repository |

| Benchmark docs | `docs/benchmarks/` | `index.md`, `results.md`, `index.pdf`, `results.pdf` |

## Repository layout

| Path | Contents |

| --- | --- |

| `tools/` | Tool suite: `HosoBuild/`, `HosoCompress/`, `HosoNuke/`, `HosoFinetune/`, `HosoTune/`, `HosoUI/`, `HosoVision/`, `HosoForge/`, `HosoHelper/`, `HosoBench/`, `HosoMigrate/`, `HosoVerify/` (see the [tool map](../tool-map.md)) |

| `pipelines/` | Windows pipeline launchers: `run_qwen4_pipeline.cmd` (balanced preset) and `run_nemochonk_pipeline.cmd` |

| `tools/HosoVerify/tests/Python/` | Unit tests for compression, knowledge, abliteration, and Oathburn stage scripts |

| `tools/HosoBench/benchmarks/` | Benchmark catalog/adapters, runner, model matrix, SFT generation, DistillKit launcher, Lean facts |

| `tools/HosoMigrate/` | `.hosohoso` v1-to-v2 and server config v1-to-v2 converters |

| `tools/HosoBench/quality_suite/` | Quality-suite scoring and reference extraction |

| `tools/HosoBuild/` | Checkpoint/GGUF-to-`.hosohoso` conversion and pack verification |

| `tools/HosoBench/scripts/` | IFEval/HumanEval eval runners and benchmark helpers |

| `tests/lean/` | Lean benchmark invariants |

| `docs/compression/` | Component docs: `index.md`, `hosohoso.md`, `compression.md`, `finetune.md`, `hosohoso-packs.md`, `abliteration.md`, `gui.md`, `results.md` |

| `docs/compression/results/` | Historical bench, PPL, type-map, and log evidence (raw filenames retain pre-rename provenance) |

| `docs/benchmarks/` | Benchmark docs, matrix results, and PDFs |

| `large artifacts and logs` | Gitignored and regenerable; keep them out of the repo |

## Model notes

- NemoChonk (Mistral 5 Nano/Flash): [NemoChonk guide](../guides/nemochonk.md), [NemoChonk model](../models/nemochonk.md), [NemoChonk precision](../precision/nemochonk.md), [NemoChonk pack](../model-file/nemochonk.md).

- Qwen4 fine-tune workflow: [HosoFinetune](finetune.md), [Qwen4 fine-tune guide](../guides/finetune_qwen4_hosohoso.md).

- Benchmark matrix and evidence: [benchmarks](../benchmarks/index.md), [matrix results](../benchmarks/results.md).

## Requirements / notes

- GPU: benches/PPL assume a free GPU (no co-resident inference server); imatrix generation must be CPU-only (`-dev none`) on this llama.cpp build.

- Build targets: CMake defaults to Blackwell (`sm_120` on x86-64, `sm_121` on Arm64); Ada (`sm_89`) uses `-DCMAKE_CUDA_ARCHITECTURES=89` or `build_hoso.cmd` on Windows. `-DHOSOHOSO_MODELS` is required.

- Disk: BF16 sources and scaled-BF16 AWQ intermediates are large (tens of GB each); reserve room for the output GGUF and pack.

- Measured presets are model-dependent; re-measure PPL and throughput for any new model before treating a preset as a quality target.

- Honest gaps: see [measured results](results.md) "Honest gaps".
