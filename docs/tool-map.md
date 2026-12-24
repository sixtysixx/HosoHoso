# Tools and scripts map

| Area                    | Path                                                             | What it does                                                                 |
| ----------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| HosoBuild               | [`tools/HosoBuild/`](../tools/HosoBuild/README.md)               | `.hosohoso` conversion, verification, checkpoint/pack builders               |
| HosoCompress            | [`tools/HosoCompress/`](../tools/HosoCompress/README.md)         | GGUF presets, allocation, imatrix, AWQ/GPTQ, PPL/bench                       |
| HosoNuke / Oathburn     | [`tools/HosoNuke/`](../tools/HosoNuke/README.md)                 | Direction ablation and optional Oathburn stage                               |
| HosoFinetune            | [`tools/HosoFinetune/`](../tools/HosoFinetune/README.md)         | Knowledge data, QLoRA training, pipeline                                     |
| HosoTune                | [`tools/HosoTune/`](../tools/HosoTune/README.md)                 | Runtime, MTP, and scale tuning helpers                                       |
| HosoUI                  | [`tools/HosoUI/`](../tools/HosoUI/README.md)                     | Wails3 desktop app (Go backend + web frontend)                               |
| HosoVision              | [`tools/HosoVision/`](../tools/HosoVision/README.md)             | CUDA vision encoder built into the engine                                    |
| HosoForge               | [`tools/HosoForge/`](../tools/HosoForge/README.md)               | Dense transformer GGUF to exact-reconstruction MoE GGUF                      |
| HosoHarness             | [`tools/HosoHarness/`](../tools/HosoHarness/README.md)           | Rust terminal coding-agent harness                                           |
| HosoHelper              | [`tools/HosoHelper/`](../tools/HosoHelper/README.md)             | Shared GGUF I/O and Hugging Face resolution helpers                          |
| HosoMigrate             | [`tools/HosoMigrate/`](../tools/HosoMigrate/README.md)           | `.hosohoso` and server-config v1-to-v2 converters                            |
| HosoBench benchmarks    | [`tools/HosoBench/benchmarks/`](../tools/HosoBench/README.md)    | Adapters, fetcher, runner, matrix, SFT data, DistillKit launcher, Lean facts |
| HosoBench eval scripts  | [`tools/HosoBench/scripts/`](../tools/HosoBench/README.md)       | `eval_suite.py`, `run_benchmarks.py`, `summarize.py`, report renderers       |
| HosoBench quality suite | [`tools/HosoBench/quality_suite/`](../tools/HosoBench/README.md) | KLD/top-1 scoring, extraction, reference helpers                             |
| HosoVerify tests        | [`tools/HosoVerify/tests/`](../tools/HosoVerify/README.md)       | Python, C++/CUDA, Rust tests and Lean invariants                             |
| HosoVerify checks       | [`tools/HosoVerify/checks/`](../tools/HosoVerify/README.md)      | Invariant checks, release helpers, porting patches                           |

Back to the [README](../README.md).
