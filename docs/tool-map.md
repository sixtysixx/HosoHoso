# Tools and scripts map

| Area                    | Path                           | What it does                                                                 |
| ----------------------- | ------------------------------ | ---------------------------------------------------------------------------- |
| HosoQuantize            | `tools/HosoCompress/`  | GGUF presets, allocation, imatrix, AWQ/GPTQ, PPL/bench                       |
| HosoNuke / Oathburn     | `tools/HosoNuke/` | Direction ablation and optional Oathburn stage                               |
| HosoFinetune            | `tools/HosoFinetune/`     | Knowledge data, QLoRA training, pipeline                                     |
| Tuning                  | `tools/HosoTune/`       | Runtime, MTP, and scale tuning helpers                                       |
| GUI                     | `tools/HosoUI/`          | Wails3 desktop app (Go backend + web frontend)                               |
| Benchmarks              | `tools/HosoBench/benchmarks/`            | Adapters, fetcher, runner, matrix, SFT data, DistillKit launcher, Lean facts |
| Convert                 | `tools/HosoBuild/`               | `.hosohoso` conversion, verification, checkpoint/pack builders               |
| Quality suite           | `tools/HosoBench/quality_suite/`         | KLD/top-1 scoring, extraction, reference helpers                             |
| Migrations              | `tools/HosoMigrate/`            | `.hosohoso` and config v1-to-v2 converters                                   |
| Eval runners            | `scripts/`                     | `eval_suite.py`, `run_benchmarks.py`, `summarize.py`                         |
| Shared helpers          | `tools/HosoHelper/`       | GGUF I/O and Hugging Face resolution helpers                                 |

Back to the [README](../README.md).
