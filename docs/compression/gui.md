# Swaggifier GUI

Desktop frontend for Swaggifier built with Wails3 (Go backend + vanilla-JS
frontend), located at `tools/swaggifier/gui`.

## Prerequisites

- Go 1.27+
- [Wails3](https://v3.wails.io/) CLI (`go install github.com/wailsapp/wails/v3/cmd/wails3@latest`)
- [Bun](https://bun.sh/) or Node for the frontend (`bun install` in
  `tools/swaggifier/gui/frontend`)
- [uv](https://docs.astral.sh/uv/) (used to invoke
  `tools/swaggifier/compression/auto_compress.py` and the Swaggifier conversion script)
- For llama.cpp compression: a llama.cpp directory containing
  `llama-quantize`, `llama-perplexity`, and `llama-bench`
- For Swaggifier builds: Visual Studio 2022+ C++ workload, CUDA toolkit, CMake,
  and Ninja

## Development

Run from `tools/swaggifier/gui`:

```sh
cd tools/swaggifier/gui/frontend && bun install
cd tools/swaggifier/gui && wails3 dev
```

## Build

```sh
cd tools/swaggifier/gui
wails3 build
```

The Windows executable is written to `tools/swaggifier/gui/bin/swaggifier.exe`.

## Script discovery

`AppService` searches from the executable directory and the current working
directory, walking up to 7 ancestor levels, for
`tools/swaggifier/compression/auto_compress.py`, `compression/auto_compress.py`,
or `auto_compress.py` (first match wins). Keep the script reachable this way,
or run the GUI from inside the repo tree.

## Backends

### llama.cpp GGUF compression

Pick the source BF16 GGUF, output path, target bpw, llama.cpp directory, and
optional imatrix/calibration inputs, then start compression. The GUI exposes
the CLI's allocation and preprocessing options (`--speed`, `--quality-4bit`,
`--asymmetric`, safeguards, PLE quantization, routing stats, AWQ, GPTQ stats,
bench flash-attention/KV-cache flags). See [Swaggified Compression](compression.md) for flag
details.

#### Abliteration fields

The llama.cpp panel includes three optional fields for refusal-direction
removal before allocation and quantization:

- **Abliteration direction**: path to a direction `.npy` or `.npz` file. When
  non-empty, the GUI passes `--abliterate-direction` (and the two values
  below) to `auto_compress.py`, which runs `abliterate.py` first. Leave it
  empty to skip abliteration.
- **Abliteration layer**: layer index passed as `--abliterate-layer`
  (default `16`).
- **Abliteration strength**: ablation strength passed as
  `--abliterate-strength` (default `1.5`).

The abliterated intermediate defaults to `<output stem>.abliterated.gguf`;
pass `--abliterate-out` on the CLI to override it. See
[abliteration.md](abliteration.md) for the formula, supported tensors, and
direction provenance.

### Swaggifier tab

Build, convert, serve, and bench `.swaggifier` packs from an HF checkpoint:

- **Swaggifier source dir** and **HF checkpoint dir** (safetensors release).
- **`SWAGGIFIER_MODELS`** value passed to the CMake build (default `all`; narrow
  it to the models you build, for example `qwen4exp` or `inkling2;qwen4exp`).
- **Pack output** path. The default pack filename is derived from the
  checkpoint directory (with a `-NVFP4-DQ8` suffix when the DQ8 option is on).
- **DQ8** checkbox: sets `SWAGGIFIER_INKLING2_DQ8=1` during conversion, storing
  layers 20-23 as Q8_0 instead of MXFP8. This is required on Ada (sm_89) for
  packs whose experts would otherwise use MXFP8 (the switch is model-specific:
  Inkling-2-Mini MXFP8 experts use it; other models ignore it). Uncheck it for
  the native MX8 pack on Blackwell (sm_120).
