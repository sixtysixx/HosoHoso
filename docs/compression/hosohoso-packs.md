# HosoHoso Native Packs

HosoHoso runs native `.hosohoso` packs through the HosoHoso engine; GGUF models can alternatively be served through the server's llama.cpp backend (`server/engine/gguf_model.py`, `server/engine/llama_server.py`). The native pack flow builds the engine, converts a checkpoint to a `.hosohoso` pack, and serves or benchmarks the result.

## Backend builds

CMake builds for one GPU compute capability per build (`engine/cmake/target_arch.cmake`). The default is Blackwell: `sm_120` on x86-64 and `sm_121` on Arm64. Ada Lovelace (`sm_89`) is an explicit build option.

| Backend | GPU series | Build |

| --- | --- | --- |

| HosoHoso Blackwell default | RTX 50-series (sm_120 on x86-64) or integrated Blackwell (sm_121 on Arm64) | `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHOSOHOSO_MODELS=all` (defaults to 120/121; pass `-DCMAKE_CUDA_ARCHITECTURES=120` or `121` explicitly to pin) |

| HosoHoso Ada | RTX 40-series (sm_89) | `build_hoso.cmd` on Windows, or `cmake -S . -B build-hoso -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHOSOHOSO_MODELS=all` |

| Blackwell + Ada peer | Blackwell main + RTX 40-series (sm_89) expert tier | Blackwell build + `-DPEER_HOSO=ON` (the peer is peer-only; main kernels require sm_120+) |

| Blackwell + Ampere peer | Blackwell main + RTX 30-series (sm_86) expert tier | Blackwell build + `-DPEER_AMPERE=ON` (peer-only) |

`build_hoso.cmd` configures `build-hoso` with `-DCMAKE_CUDA_ARCHITECTURES=89` and defaults `HOSOHOSO_MODELS` to `all`; set `HOSOHOSO_MODELS` to a semicolon list (for example `nemochonk;qwen4exp`) in the environment to build only some models. `-DHOSOHOSO_MODELS` is required for every configure. See [building](../building.md) and [platforms](../platforms.md).

## GUI flow

The **Backend** dropdown switches from llama.cpp GGUF compression to the HosoHoso engine. The flow is build -> convert -> server/bench:

1. Pick the **HosoHoso source dir**, **HF checkpoint dir** (safetensors release), and the **pack output** path. The GUI's `HOSOHOSO_MODELS` field defaults to `all`; narrow it to the models you build, for example `qwen4exp` or `inkling2;qwen4exp`. The default pack filename is derived from the checkpoint directory.

2. **Build HosoHoso** (tens of minutes; needs VS2022+ C++ workload, CUDA toolkit, CMake + Ninja; the GUI configures `build-hoso` with `-DCMAKE_CUDA_ARCHITECTURES=89`; `build_hoso.cmd` pins CUDA 13.5 / VS18 paths).

3. **Convert pack (optimize)**:

   `uv run --with numpy python tools/HosoBuild/convert.py --checkpoint <DIR> --out <PACK> --force`.

   Default pack form is **NVFP4-DQ8** (GUI checkbox on): layers 20-23 stored as Q8_0 instead of MXFP8. DQ8 is **required on Ada (sm_89)** for packs whose experts would otherwise use MXFP8, because HosoHoso's Ada prompt path has no MXFP8 tile (`mxfp8_shape()` is false below sm_120), so an MX8 pack fails to start there ("no tile for type 46"). The converter carries the env-gated switch in `tools/HosoBuild/checkpoint_inkling2.py`: `HOSOHOSO_INKLING2_DQ8=1`, which the GUI sets when DQ8 is checked. The switch is model-specific (it applies to Inkling-2-Mini MXFP8 experts; other models ignore it). Uncheck DQ8 for the native MX8 pack on Blackwell (sm_120).

4. **Serve/bench** the resulting `.hosohoso` pack with the HosoHoso engine (`bin/hosohoso serve`, `bin/hosohoso-bench`).

## NemoChonk pack notes

NemoChonk Nano/Flash can be built as a `.hosohoso` pack for the native NemoChonk adapter; see [NemoChonk model file](../model-file/nemochonk.md), [NemoChonk model](../models/nemochonk.md), and [NemoChonk precision](../precision/nemochonk.md). The native NemoChonk session runs the source GGUF through llama.cpp in-process and stores it verbatim in the pack's `gguf.source` section; build the pack with:

```sh

python tools/HosoBuild/nemochonk_pack.py --gguf <GGUF> --out <PACK.hosohoso> \
    --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf

```

`--mmproj` embeds the Pixtral projector as the pack's `vision/mmproj` section. Without it the pack has `vision: null`.

## Requirements

- For HosoHoso builds: Visual Studio 2022+ C++ workload (Windows), GCC 13+ (Linux), CUDA toolkit 13, CMake 3.24+, and Ninja.

- For conversion/serving: `uv`, Python 3.12+, and the HosoHoso engine binary.

- **Optional uncensoring (Oathburn):** `tools/HosoNuke/oathburn_stage.py` runs

  [Oathburn](https://github.com/Oathbreaker-AI/oathburn) (AGPL-3.0, not vendored) on a Hugging Face

  checkpoint to save an abliterated checkpoint, which `tools/HosoBuild/convert.py --uncensor oathburn`

  then converts to a `.hosohoso` pack. It is only invoked when you pass `--uncensor oathburn`; it is

  not part of the default conversion flow. See [Abliteration](abliteration.md#optional-automatic-uncensoring-with-oathburn)

  for the exact commands and license note.
