# Building and testing

The build commands are in the [README](../README.md). Windows: [platforms](platforms.md).

## What is in the repository

- `engine/src/`, `engine/include/`: the engine (`hosohoso`, `hosohoso-bench`, `hosohoso-probe`, `hosohoso-vision`).

- `server/`: the Python server with the OpenAI and Anthropic API and the stats page.

- `tools/`: the tool suite. `HosoBuild/` converts and verifies packs; `HosoCompress/` is the GGUF compression pipeline; `HosoNuke/` does abliteration and Oathburn; `HosoFinetune/` does knowledge data, QLoRA training, and the pipeline; `HosoTune/` holds runtime, MTP, and scale tuning; `HosoUI/` is the Wails3 GUI; `HosoVision/` is the CUDA vision encoder; `HosoForge/` converts dense GGUF to MoE GGUF; `HosoHelper/` holds shared helpers; `HosoBench/` holds benchmarks, scripts, and the quality suite; `HosoMigrate/` holds v1-to-v2 converters; `HosoVerify/` holds tests and checks. See the [tool map](tool-map.md).

- `tools/HosoBench/benchmarks/`: benchmark catalog/adapters, runner, model matrix, SFT data, DistillKit launcher, Lean facts.

- `tools/HosoBuild/`: `.hosohoso` converters (`convert.py`, `nemochonk_pack.py`, checkpoint/pack builders) and `verify_pack.py`.

- `tools/HosoMigrate/`: `.hosohoso` and server-config v1-to-v2 converters.

- `tools/HosoBench/quality_suite/`: quality-suite scoring and extraction; `tools/HosoVerify/checks/python/model_file.py` is the `.hosohoso` reader; `tools/HosoVerify/checks/python/ppl_gate.py` is the wikitext KLD gate; `tools/HosoVerify/checks/python/tokenizer.py` and `tools/HosoVerify/checks/python/greedy_identity.py` are the tokenizer and greedy-identity helpers.

- `tools/HosoVerify/tests/cpp/`: C++/CUDA parity and unit tests, including `tools/HosoVerify/tests/cpp/lean/`; `tools/HosoVerify/tests/Python/`: Python tool tests; `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

- `pipelines/`: Windows pipeline launchers for Qwen4 (`run_qwen4_pipeline.cmd`) and NemoChonk (`run_nemochonk_pipeline.cmd`). Run them from the repository root.

The build fetches nothing. The ggml and llama.cpp parts HosoHoso uses (quantization formats, CPU dot products, MMQ) are in `engine/src/` and

`engine/include/hosohoso/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

## GPU target

CMake builds for one GPU compute capability per build (`engine/cmake/target_arch.cmake`). The default is Blackwell: `sm_120` on x86-64 and `sm_121` on Arm64 (integrated Blackwell). Ada Lovelace (`sm_89`) is built explicitly:

```sh

# Blackwell default (sm_120 on x86-64, sm_121 on Arm64)

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHOSOHOSO_MODELS=all



# Ada Lovelace (sm_89); on Windows, build_hoso.cmd configures build-hoso this way

cmake -S . -B build-hoso -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHOSOHOSO_MODELS=all

```

`CMAKE_CUDA_ARCHITECTURES` accepts 89, 120, or 121; a single build cannot mix capabilities. To add an older peer card to a Blackwell build, use `-DPEER_HOSO=ON` (sm_89 peer kernels) or `-DPEER_AMPERE=ON` (sm_86 peer kernels); those roles compute no model layers. `-DHOSOHOSO_MODELS` is required and takes `all` or a semicolon list of architecture ids. See [platforms](platforms.md) and [Arm64](arm64.md).

`-DWERROR=ON` makes project warnings errors.

## The generator

Build with Ninja (`-G Ninja`; `ninja-build` on Debian and Ubuntu). `cmake --build build` then runs one compile a CPU thread

(Ninja's default; `-j <n>` sets another number), and a compile starts as soon as a thread is free: the libraries compile side by

side.

With Unix Makefiles, what CMake picks on Linux when `-G` is left out, a library's sources wait until every library it links is

built, so threads sit idle: the same all-models build takes about a third longer at the same `-j`. There `cmake --build build -j`

without a number puts no limit on the compiles that run at once, and the build can use more memory than the machine has (a

compile takes up to about 1 GB); give the number, as in `cmake --build build -j 16`.

The generator is fixed when a build folder is first configured: to change it, configure into a new folder or delete the old one.

## Building only some models

`-DHOSOHOSO_MODELS=<ids>` is a semicolon list of architecture ids, or `all`, which builds every model, including any added later. The option is required: a configure that leaves it out stops and says so. A model left out is not compiled at

all: its C++ and CUDA sources, its kernels and its tests are skipped, which is most of the build time for DeepSeek.

| Model | Id |

| --------------------------------- | ------------ |

| Qwen3.8-Flash-Next, Qwen4-35B-A3B | `qwen4exp` |

| DeepSeek-V4.1-Flash | `deepseek41` |

| Qwen3.8-27B | `qwen35` |

| Qwen3.6-35B-A3B | `qwen35moe` |

| Hy4-flash | `hy4flash` |

| Inkling 2 Mini | `inkling2` |

| ERNIE-5.5-Flash | `ernie55` |

| Gemma 4 | `gemma4` |

| GLM-5.3-Flash | `glm5next` |

```sh

cmake -S . -B build -DHOSOHOSO_MODELS=qwen4exp                  # Flash-Next and Qwen4-35B-A3B only

cmake -S . -B build -DHOSOHOSO_MODELS=deepseek41                # DeepSeek only

cmake -S . -B build -DHOSOHOSO_MODELS=qwen35                    # the 27B only

cmake -S . -B build -DHOSOHOSO_MODELS=hy4flash                  # Hy4-flash only

cmake -S . -B build -DHOSOHOSO_MODELS=inkling2                  # Inkling 2 Mini only

cmake -S . -B build -DHOSOHOSO_MODELS=ernie55                   # ERNIE-5.5-Flash only

cmake -S . -B build "-DHOSOHOSO_MODELS=qwen4exp;deepseek41"     # a list; quote the semicolon

```

An unknown id, an empty value or no value stops the configure and names the valid ids. A pack of a model the build left out fails at load with

`architecture is 'deepseek41', a HosoHoso model this build left out (built with HOSOHOSO_MODELS=qwen4exp); rebuild with cmake

-DHOSOHOSO_MODELS="qwen4exp;deepseek41;qwen35" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DHOSOHOSO_MODELS=all` goes back to every

model).

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.

- Server tests: `python -m unittest discover -s server/tests -t .` after `pip install -r requirements-test.txt`.

- Tool and converter tests: `python -m unittest discover -s tools/HosoVerify/tests/Python -p "test_*.py"` and `python -m unittest discover -s tools/HosoBuild -p "test_*.py"`.

- GUI tests: `go test ./...` in `tools/HosoUI`.

- Tokenizer parity: register `tokenizer_parity` with `-DHOSOHOSO_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

A tail over-read is a read past the last byte a tensor owns, and the driver hands out device memory in slabs, so a plain

`compute-sanitizer --tool memcheck` misses one that lands in a neighbouring allocation's bytes. `tools/HosoVerify/checks/shell/run_sanitizer.sh`

runs a parity test under `--tool memcheck --padding 65536`, which puts a guard band after every allocation, and first

runs two controls that plant an over-read and must fault: without them a green run proves nothing. The sanitizer returns

the target's own exit status, so the gate reads the error count the sanitizer prints as well: a target that trips an

over-read and still exits 0 is not a pass.

`hosohoso-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
