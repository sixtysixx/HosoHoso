# Swaggifier Native Packs

Swaggifier runs native `.swaggifier` packs rather than GGUFs. The native Swaggifier backend builds the native engine, converts a checkpoint to a pack, and serves or benchmarks the result.

## Backend builds

| Backend                     | GPU series                                             | Build                                                                                       |
| --------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| Swaggifier Blackwell (sm_120)   | RTX 50-series (60-series: newest supported arch)       | `cmake -DCMAKE_CUDA_ARCHITECTURES=120 -DSWAGGIFIER_MODELS=all`                                  |
| Swaggifier (sm_89)          | RTX 40-series                                          | `build_ada.cmd` (`SWAGGIFIER_MODELS=all`)                                                       |
| Swaggifier + 30-series peer | RTX 40-series main + RTX 30-series (sm_86) expert tier | Ada build + `-DPEER_AMPERE=ON` (30-series is peer-only; swaggifier main kernels require sm_89+) |

## GUI flow

The **Backend** dropdown switches from llama.cpp GGUF compression to the
[Basalt](https://github.com/jesdga95/basalt) engine. The flow is
build -> convert -> serve/bench:

1. Pick the **swaggifier source dir**, **HF checkpoint dir** (safetensors release),
   and the **pack output** path. The GUI's `SWAGGIFIER_MODELS` field defaults to
   `all`; narrow it to the models you build, for example `qwen4exp` or
   `inkling2;qwen4exp`. The default pack filename is derived from the
   checkpoint directory.
2. **Build swaggifier** (tens of minutes; needs VS2022+ C++ workload, CUDA
   toolkit, CMake + Ninja; `build_ada.cmd` pins CUDA 13.5 / VS18 paths).
3. **Convert pack (optimize)**:
   `uv run --with numpy python tools/convert/convert.py --checkpoint <DIR> --out <PACK> --force`.
   Default pack form is **NVFP4-DQ8** (GUI checkbox on): layers 20-23 stored
   as Q8_0 instead of MXFP8. DQ8 is **required on Ada (sm_89)** for packs whose
   experts would otherwise use MXFP8, because swaggifier's Ada prompt path has no
   MXFP8 tile (`mxfp8_shape()` is false below sm_120), so an MX8 pack fails to
   start there ("no tile for type 46"). The fork's converter carries the
   env-gated switch in `tools/convert/checkpoint_inkling2.py`:
   `SWAGGIFIER_INKLING2_DQ8=1`, which the GUI sets when DQ8 is checked. The switch
   is model-specific (it applies to Inkling-2-Mini MXFP8 experts; other models
   ignore it). Uncheck DQ8 for the native MX8 pack on Blackwell (sm_120).
4. **Serve/bench** the resulting `.swaggifier` pack with the Swaggifier engine.

## NemoChonk pack notes

NemoChonk Nano/Flash can be built as a `.swaggifier` pack for the native NemoChonk
adapter; see [NemoChonk model file](../model-file/nemochonk.md) and
[NemoChonk precision](../precision/nemochonk.md). The native NemoChonk session
uses the source GGUF through the in-process llama.cpp library and stores it in
the pack's `gguf.source` section; build with
`python tools/convert/nemochonk_pack.py --gguf <GGUF> --out <PACK.swaggifier>`.

## Requirements

- For Swaggifier builds: Visual Studio 2022+ C++ workload, CUDA toolkit, CMake,
  and Ninja.
- For conversion/serving: `uv`, Python 3.12+, and the Swaggifier engine binary.
