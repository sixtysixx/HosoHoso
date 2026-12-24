# Tools and scripts map

| Area                    | Path                           | What it does                                                                 |
| ----------------------- | ------------------------------ | ---------------------------------------------------------------------------- |
| HosoQuantize            | `tools/hosohoso/compression/`  | GGUF presets, allocation, imatrix, AWQ/GPTQ, PPL/bench                       |
| HosoNuke / Oathburn     | `tools/hosohoso/abliteration/` | Direction ablation and optional Oathburn stage                               |
| HosoFinetune            | `tools/hosohoso/finetune/`     | Knowledge data, QLoRA training, pipeline                                     |
| Tuning                  | `tools/hosohoso/tuning/`       | Runtime, MTP, and scale tuning helpers                                       |
| GUI                     | `tools/hosohoso/gui/`          | Wails3 desktop app (Go backend + web frontend)                               |
| Benchmarks              | `tools/benchmarks/`            | Adapters, fetcher, runner, matrix, SFT data, DistillKit launcher, Lean facts |
| Convert                 | `tools/convert/`               | `.hosohoso` conversion, verification, checkpoint/pack builders               |
| Quality suite           | `tools/quality_suite/`         | KLD/top-1 scoring, extraction, reference helpers                             |
| Migrations              | `tools/migrations/`            | `.hosohoso` and config v1-to-v2 converters                                   |
| Eval runners            | `scripts/`                     | `eval_suite.py`, `run_benchmarks.py`, `summarize.py`                         |
| Shared helpers          | `tools/hosohoso/common/`       | GGUF I/O and Hugging Face resolution helpers                                 |

Back to the [README](../README.md).
