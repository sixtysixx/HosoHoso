# Repository Guidelines

## Project Overview

HosoHoso is a local compression and inference toolkit for LLMs on NVIDIA GPUs (Linux and Windows, x64 and Arm64). It combines a C++/CUDA inference engine, a GGUF compression/abliteration/fine-tuning/benchmark/convert toolset, a native `.hosohoso` pack format, a Python OpenAI- and Anthropic-compatible server, and a Wails3 desktop GUI. MIT licensed, derived from Basalt/Basalt Ada and Strata.

CUDA 13+ is required. One compute capability per build: Blackwell by default (`sm_120` on x86-64, `sm_121` on Arm64), or Ada Lovelace (`sm_89`) with an explicit build. A model runs on one GPU, optionally with peer GPUs holding expert tiers and system RAM holding the rest; a dense model runs fully on one GPU.

`CONTRIBUTING.md` is the project rulebook and applies in full. Read it before changing kernels, numerics, benchmarks, or public behavior.

## Architecture & Data Flow

**Engine (`engine/src/`, `engine/include/hosohoso/`)**: model-agnostic shared code plus per-model adapters.

- Model seam: `engine/include/hosohoso/model/adapter.hpp` defines `ModelDesc`, `ModelSession` (`decode_window`, `prefill_chunk`, `decode_batch`, `draft_begin`/`draft_end`, KV pool, vision, probe), `LoadedModel` (`plan`, `attach`, `peer`), and `ModelAdapter` (`arch`, `validate`, `describe`, `make_model`, `start`, `run`, `parse_flag`). Models register through `register_adapter`/`find_adapter`; `engine/cmake/models.cmake` generates `builtin_models.inc` consumed by `engine/src/models/builtin.cpp`.
- Shared subsystems: `core/` (weights, virtual memory, `peer_experts`, `kv_pool`, `elastic_kv`, `tier_policy`), `kernels/`, `prefill/`, `spec/`, `ngram/`, `program/` (CLI/options), `model/` (registry, start, split/peer hooks), `dense/` (shared dense decoder stack), `vision/`, `artifact/` (GGUF reader/dequantizers), `platform/` (OS-neutral layer).
- Placement: main card runs model layers; peer cards hold expert tiers; RAM holds remaining experts. `engine/include/hosohoso/core/tier_policy.hpp` (`plan_homes`, `split_by_bytes`, `place_of_rank`) decides Main/Peer/Ram/File placement. KV cache supports fp16, int8, NVFP4, and K8V5.
- Per-model code lives only under `engine/src/models/<arch>/` (`adapter.cpp`, `pack`, `model`, `session`, `load/`, `server/`, `decode/`, `prefill/`, `kernels/`, `cli/`). Builtin architecture ids: `qwen4exp`, `deepseek41`, `qwen35`, `qwen35moe`, `hy4flash`, `inkling2`, `ernie55`, `gemma4`, `glm5next`, `nemochonk`, `nemotron_h_moe`, `muse_glimmer`.

**Server (`server/`)**: Python HTTP layer over a resident C++ engine child process.

- Request path: `server/server.py` (`ThreadingHTTPServer`) -> `server/handler.py` (routes, auth, sessions, CORS, body limits) -> `server/router.py` (one model at a time, turn queueing, swaps, pools, model cache) -> `server/service.py` (engine lock, metrics, sampling defaults, dialect, tokenizer) -> `server/engine/process.py` (`ProcessEngine`) -> `hosohoso --serve` line protocol on stdin/stdout (`INFO`/`READY`, `GEN`/`T`/`PP`/`DONE`, `BGEN`/`BT`/`BDONE`, `PROMPT`, `VRAM`, `QUIT`) -> C++ `ModelSession` -> CUDA kernels -> SSE chunks to client.
- `server/engine/mock.py` (`MockEngine`) implements the same `generate(...)` protocol for GPU-free tests; `server/engine/gguf_model.py` proxies a private `llama-server` for GGUF models; `server/engine/vision.py` handles image/video encoding.
- APIs: `server/api/{openai,anthropic,responses,grammar,logit_bias,logprobs,structured,documents}.py`. Chat templates, tool-call parsing, and message normalization: `server/frontend.py`. Per-model Python helpers: `server/models/`. Web monitor: `server/web/`.
- Architectural rules: the engine does the work, the server serves. Tokenizing and per-request work run in C++; `server/` parses, routes, and streams, names no model outside the per-model helpers in `server/models/`, and never repairs model output. One serving loop runs every request of every model; a model plugs into it and never forks it. Shared code is model-agnostic and takes each model's numbers as parameters.

**State**: sessions own KV cache, recurrent state, and drafter state; conversation cache parks/restores conversations to RAM/disk; the KV pool backs per-position cells; expert tiers track VRAM/RAM/file residency.

## Key Directories

| Path                           | Purpose                                                                                                                             |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `engine/src/`, `engine/include/hosohoso/`    | C++/CUDA engine shared code and public headers (mirrored layout)                                                                    |
| `engine/src/models/<arch>/`           | Per-model adapter, session, packing, load/serve/decode/prefill/kernels                                                              |
| `server/`                       | Python server: config, handler, router, service, engine protocol, APIs, frontend, web UI                                            |
| `server/tests/`                 | Python `unittest` suite and fixtures                                                                                                |
| `tools/HosoVerify/tests/cpp/`  | C++/CUDA tests by area (`core/`, `kernels/`, `models/`, `prefill/`, `program/`, `platform/`, `spec/`, `ngram/`, `vision/`, `lean/`) |
| `tools/HosoVerify/`            | Tests (`tests/Python/`, `tests/cpp/`, `tests/rust/`) and checks (`checks/python/`, `checks/shell/`)                                  |
| `tools/`                       | Tool suite: `HosoBuild/`, `HosoCompress/`, `HosoNuke/`, `HosoFinetune/`, `HosoTune/`, `HosoUI/`, `HosoVision/`, `HosoForge/`, `HosoHelper/`, `HosoBench/`, `HosoMigrate/` |
| `pipelines/`                   | Windows pipeline launchers (`run_qwen4_pipeline.cmd`, `run_nemochonk_pipeline.cmd`) |
| `tools/HosoUI/`          | Wails3 (Go + Vite/Bun) desktop GUI and its Go tests                                                                                 |
| `tools/HosoBench/scripts/`     | Evaluation runners (`eval_suite.py`, `run_benchmarks.py`, `summarize.py`)                                                           |
| `engine/cmake/`             | Build modules (`target_arch`, `platform`, `models`, `engine_flags`, `arm64`)                                                        |
| `docs/`                        | Building, running, configuration, models, precision, architecture, compression, benchmarks, changelog                               |
| `bin/`                         | Built executables: `hosohoso`, `hosohoso-bench`, `hosohoso-probe`, `hosohoso-vision`                                                |
| `configs/`, `models/`, `data/` | Local configs, model files, benchmark/abliteration data (mostly gitignored)                                                         |
| `notebooks/`                   | Fine-tuning companion notebooks and their `requirements.txt`                                                                        |

## Development Commands

**Build (Linux, default Blackwell):**

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHOSOHOSO_MODELS=all
cmake --build build
```

**Build (Ada sm_89):**

```sh
cmake -S . -B build-hoso -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHOSOHOSO_MODELS=all
cmake --build build-hoso
```

**Build (Windows):**

```bat
build_hoso.cmd              rem configure build-hoso (defaults HOSOHOSO_MODELS=all, arch 89)
build_hoso.cmd build        rem cmake --build build-hoso -j %BUILD_JOBS%
build_hoso.cmd clean        rem remove build-hoso
```

`-DHOSOHOSO_MODELS` is required: `all` or a semicolon list from `cmake/models.cmake` (quote lists: `"-DHOSOHOSO_MODELS=qwen4exp;deepseek41"`). Outputs land in `bin/`.

**Test:**

```sh
# C++/CUDA
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DHOSOHOSO_MODELS=all
cmake --build build
ctest --test-dir build -L cpu -j 8 --output-on-failure   # CPU tests; GPU tests need a card

# Python server
pip install -r requirements-test.txt
python -m unittest discover -s server/tests -t .

# Individual tool tests
python3 -m pytest tools/HosoVerify/tests/Python/test_serve_hoso.py

# GUI
cd tools/HosoUI && go test ./...
```

**Run server:**

```sh
bin/hosohoso serve --config hosohoso_config.json          # default 127.0.0.1:8099
python -m server.server --config hosohoso_config.json      # or --mock-engine for no GPU
serve_hoso.cmd                                            # Windows wrapper (hosohoso_config.json, Qwen4 NVFP4 256k vision)
```

**Pipelines (Windows, from the repository root):**

```bat
pipelines\run_qwen4_pipeline.cmd --skip-download --skip-train --skip-convert-gguf   rem balanced preset, verbose by default
pipelines\run_nemochonk_pipeline.cmd --dry-run                                      rem NemoChonk flow
```

**Tools (run with `uv` or a venv):**

```sh
python3 tools/HosoBuild/convert.py --gguf MODEL.gguf --out MODEL.hosohoso
python3 tools/HosoBuild/convert.py --verify PACK.hosohoso --gguf MODEL.gguf
uv run --with numpy python tools/HosoCompress/auto_compress.py --help
python3 tools/HosoNuke/abliterate.py --help
python3 tools/HosoFinetune/train_knowledge.py --help
python3 tools/HosoTune/runtime_tune.py --help
hosohoso-bench --community --model PACK --submitter YourName
python3 tools/HosoVerify/checks/python/check_benchmarks.py --fix docs/community
```

**Lint/checks:** `.clang-format` (LLVM style), `.ruff.toml`, and `.githooks/` (pre-commit formats; pre-push lints; no Prettier) define the local format/lint hooks. No `.clang-tidy` or `pyproject.toml` exists. Warnings come from CMake (`-Wall -Wextra` or `/W4 /utf-8`; `-DWERROR=ON` makes them errors). Repository invariants are checked by scripts: `tools/HosoVerify/checks/shell/check_stderr_logging.sh`, `tools/HosoVerify/checks/shell/check_platform_boundary.sh`, `tools/HosoVerify/checks/shell/check_model_layering.sh`, `tools/HosoVerify/checks/shell/check_cu_includes.sh`, `tools/HosoVerify/checks/python/check_isa_isolation.py`, `tools/HosoVerify/checks/python/check_pdl_order.py`, `tools/HosoVerify/checks/python/check_benchmarks.py`.

## Code Conventions & Common Patterns

**C++/CUDA**

- C++20, `namespace hosohoso`, `#pragma once`, 4-space indent. Types `PascalCase`; functions/variables `snake_case`; constants `kCamelCase`; enum values `PascalCase` (`Status::Ok`, `Place::Main`). Doxygen `///` comments on structs/members.
- Errors: `model::Result { Status status; std::string message; bool ok(); }` with `Status::{Ok, NotImplemented, Error, Refused}`; `fail()` helper; CUDA calls checked inline (`cudaSuccess`, `cudaGetLastError()`).
- Logging: engine stderr lines go only through `engine/include/hosohoso/log.hpp` (`hosohoso::log::info/warn/error`), format `hosohoso <area>: [warning: |error: ]<text>`. The server parses the level marker, never the words. `tools/HosoVerify/checks/shell/check_stderr_logging.sh` rejects raw stderr.
- Kernels are `__device__` stage functions taking block/warp index as an argument, with thin `__global__` wrappers so they can fuse into persistent kernels. Never use `cp.async.bulk.shared::cluster`; use `cp.async.bulk.tensor.*.shared::cta` for TMA.
- Build structure: one `.cu` per kernel variant behind a getter (no relocatable device code); shared device code in headers with no kernel; a `.cu` never includes another `.cu` (`tools/HosoVerify/checks/shell/check_cu_includes.sh`, exceptions in `tools/HosoVerify/checks/python/cu_includes.allow`). Keep each `.cu` near 1-2 minutes standalone (`nvcc --time`); clean Release build under 10 minutes on 32 threads.
- Platform neutrality: no OS/compiler names or raw OS calls outside `engine/src/platform/`; add missing seams there with Linux and Windows bodies. Engine code reads no environment variables; everything is a CLI flag or config entry.
- One fast path: no runtime-selected alternative kernels or per-user tuning flags. Winning changes replace the old path; A/B and diagnostic flags are off by default and undocumented as settings. No shims, aliases, or dead code after removals.
- Comments are brief and stateless: what the code does and why. No hardware names, measured numbers, dates, or history in comments. Keep adapted third-party license headers intact.

**Python**

- Python 3.12+, `from __future__ import annotations`, type hints (`str | None`, `list[int]`), docstrings on public functions/classes, `snake_case`/`PascalCase`, f-strings.
- Exceptions: `ModelError`, `EngineStartError`, `EngineError`, `EngineDied`, `EngineStuck`, `GpuBusy`, `ModelUnavailable`, `ServerStarting`, `BadBody`, `RamShort`, `TemplateRequestError`. `fail(msg)` prints `[server] error: <msg>` and exits 2. `ValueError` maps to client 400, `EngineError` to 500.
- Concurrency: `threading.Lock`/`Condition`/`Event`/`threading.local()`, `WakeEvent`, SSE streaming with keepalive pings. No real timers in tests.
- Dependency injection is explicit but minimal: `Router` holds `services`, `pools`, `cache`, `registry`, `shared`; `Service` holds `engine`, `tokenizer`, `template`, `dialect`, `vision`. The `Engine` protocol is implemented by `ProcessEngine` and `MockEngine`; `server/util/lazy.py` defers tokenizer/template construction.
- Config is version 2 JSON (`{"version": 2, "server": {...}, "engine": {...}, "models": [...]}`). `server.`/`engine.`/model keys are strictly separated; `api-key` is CLI-only; relative paths resolve against the config file directory; engine flags are validated against `--list-flags`. v1 configs migrate via `tools/HosoMigrate/`.

**Docs and commits**

- Docs: no file over 300 lines; split longer topics into folders; short, stateless, no duplication; Web UI text uses "HosoHoso" and no em dashes.
- Commits: small, logical, message style `area: what it does`; each commit must build; no amends or force-pushes; rebase-and-merge for PRs (squash acceptable for small commits). No notes, scratch files, or generated reports in the repo.

## Important Files

| Path                                                                      | Role                                                              |
| ------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `CMakeLists.txt`, `engine/cmake/models.cmake`, `engine/cmake/target_arch.cmake` | Root build, model selection, GPU arch validation (`{89,120,121}`) |
| `build_hoso.cmd`, `setup_hoso.cmd`, `serve_hoso.cmd`                      | The only shipped Windows convenience launchers                    |
| `requirements.txt`, `requirements-test.txt`, `notebooks/requirements.txt` | Pinned runtime/test deps; fine-tuning stack                       |
| `engine/include/hosohoso/model/adapter.hpp`                                      | Model/session/adapter seam and registry                           |
| `engine/include/hosohoso/log.hpp`                                                | Required engine logging interface                                 |
| `engine/src/dense/model.cpp`, `engine/src/dense/session.cpp`                            | Shared dense model and session (streams, arenas, KV, graphs)      |
| `engine/src/model/registry.cpp`, `engine/src/model/start.cpp`                           | Adapter registry and plan/place/attach start flow                 |
| `engine/src/program/options.hpp`                                                 | `CommonOptions` and CLI flag surface                              |
| `server/server.py`, `server/config.py`                                      | Server entry point and v2 config parsing/validation               |
| `server/handler.py`, `server/router.py`, `server/service.py`                 | HTTP handling, model routing/queueing, request service            |
| `server/engine/process.py`, `server/engine/mock.py`                         | Engine line protocol and GPU-free test engine                     |
| `hosohoso_config.example.json`                                            | Tracked config template (`hosohoso_config.json` is gitignored and used by `serve_hoso`) |
| `tools/HosoBuild/convert.py`                                                | Builds/verifies `.hosohoso` packs                                 |
| `tools/HosoCompress/auto_compress.py`                             | HosoQuantize GGUF compression pipeline                            |
| `tools/HosoNuke/abliterate.py`                               | HosoNuke direction-based abliteration                             |
| `tools/HosoFinetune/train_knowledge.py`                              | QLoRA fine-tune and merged export                                 |
| `docs/architecture/adding-a-model.md`, `docs/architecture/serving.md`     | Required architecture reading for new models/serving changes      |
| `docs/precision/quality-suite.md`                                         | KLD/top-1/PPL quality-suite procedure                             |
| `CONTRIBUTING.md`                                                         | Full rulebook (scope, change requirements, benchmark hygiene)     |

## Runtime/Tooling Preferences

- **Toolchain:** CMake 3.24+, Ninja, CUDA 13.0+ (`FATAL_ERROR` below 13), GCC 13+ (Linux) or Visual Studio 2022+/MSVC 19.44+ (Windows). `CMAKE_CUDA_ARCHITECTURES` accepts only `89`, `120`, or `121`; `-DPEER_HOSO=ON` adds sm_89 peer kernels, `-DPEER_AMPERE=ON` adds sm_86 peer kernels (peer roles compute no model layers).
- **Python:** 3.12+; `uv` is the preferred package manager for tools; server deps via `pip install -r requirements.txt` (numpy, jinja2, markupsafe, regex, pyyaml, tqdm, pillow, pypdf, psutil pinned); tests add `safetensors`.
- **GUI only:** Bun + Vite frontend (`tools/HosoUI/frontend`), Go and `wails3@v3.1.0`; not needed for engine/server work.
- **External dependencies:** GGUF compression needs a llama.cpp build dir with `llama-quantize`, `llama-perplexity`, `llama-bench`, `llama-imatrix`; video needs FFmpeg 6-9.
- **Constraints:** no ROCm/HIP/AMD/Intel/Apple/CPU-only main path; no shipped run scripts beyond the three `.cmd` launchers and the development launchers under `pipelines/`; no environment-variable knobs in engine code.

## Testing & QA

- **Frameworks:** C++/CUDA via `ctest` (`BUILD_TESTING=ON`; labels `cpu`, `gpu`, `avx512`; sources under `tools/HosoVerify/tests/cpp/`); Python via `unittest` (`server/tests/`, `tools/HosoVerify/tests/Python/`, `tools/HosoMigrate/`, `tools/HosoForge/tests/`); Go via `go test ./...` in `tools/HosoUI/`.
- **CI:** `.github/workflows/release.yml` builds Linux and Windows with `BUILD_TESTING=OFF` (no GPU); `.github/workflows/hosohoso-release.yml` runs `go test ./...` and builds the GUI. GPU-labelled tests are not run in CI.
- **Sanitizer:** `tools/HosoVerify/checks/shell/run_sanitizer.sh` runs a parity test under `compute-sanitizer --tool memcheck --padding 65536` with planted-over-read controls.
- **Required for kernel/numeric changes (CONTRIBUTING.md):**
  1. Parity test: random inputs plus real model geometry, compared against the replaced HosoHoso kernel and a CPU double-precision reference; report max absolute/relative error; verify token output is independent of batch/window width and token position; bitwise-neutral kernels match frozen hashes.
  2. Profile: microbench (µs/call and GB/s or TFLOP/s) plus `hosohoso-bench` ms per decode window and passes/s.
  3. Quality: bitwise greedy-identity check against the previous build with expert tiers pinned, or the quality suite against the BF16 reference in paired mode with mean KLD, top-1 agreement, and PPL ratio plus error bars. Default paths must stay lossless within the paired error bar; quality-costing changes are opt-in and documented in `docs/precision/`.
  4. Benchmark hygiene: state GPU power limit; alternate builds ABBA in one session with pinned expert tiers; include candidate/baseline revisions, command, configuration, four run-order measurements, power limit, placement, and raw output or durable artifact link. Cold first runs at real-user placement only.
- **QA scripts:** `tools/HosoVerify/checks/python/ppl_gate.py`, `tools/HosoVerify/checks/python/greedy_identity.py`, `tools/HosoVerify/checks/python/distribution_agreement.py`, `tools/HosoVerify/checks/python/forced_score_agreement.py`, `tools/HosoBench/quality_suite/`, `tools/HosoVerify/checks/python/check_benchmarks.py`, plus the `tools/check_*.sh` invariant checks.
- **No new tests** are required for changes that do not alter kernels, numerics, or user-visible behavior; run the narrowest test files covering changed behavior.

## Agent Rules

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about HosoHoso.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Do not claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
