# HosoHoso

HosoHoso is the local compression, pack, and inference toolset. It is split into separate components so each workflow has its own entry point and documentation; the full tools and scripts map is in the [component index](index.md).

| Component | What it covers | Details |
| --- | --- | --- |
| **HosoHoso** | Desktop GUI, CLI entry point, backends, build and script discovery | this page |
| **HosoHoso Compression** | Sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ, evaluation | [compression.md](compression.md) |
| **HosoHoso Finetune** | Benchmark-derived data, DistillKit QLoRA, knowledge training, export | [finetune.md](finetune.md) |
| **HosoHoso Native Packs** | Build, convert, serve and bench `.hosohoso` packs | [hosohoso-packs.md](hosohoso-packs.md) |
| **Abliteration** | Refusal-direction removal before compression, plus optional Oathburn uncensoring | [abliteration.md](abliteration.md) |
| **GUI** | Wails3 desktop app details | [gui.md](gui.md) |
| **Results** | Measured PPL, throughput and model findings | [results.md](results.md) |
| **Benchmarks** | Adapters, runner, matrix, results, PDFs, Lean invariants | [benchmarks](../benchmarks/index.md) |

## Quick start (GUI exe, Windows)

`tools/hosohoso/gui/bin/hosohoso.exe` is the Wails3/Go + web frontend. The llama.cpp backend shells out to `uv run --with numpy python tools/hosohoso/compression/auto_compress.py`, so keep `tools/hosohoso/compression/auto_compress.py` discoverable from the exe/cwd or an ancestor directory (see [GUI](gui.md)) and `uv` on PATH:

1. Double-click `hosohoso.exe`.
2. Pick the source BF16 GGUF, output path, and target bpw (default 2.6).
3. Pick the llama.cpp directory containing `llama-quantize.exe`, `llama-perplexity.exe`, `llama-bench.exe` (b13335 used for all results).
4. Optional: imatrix GGUF (+ "weight sensitivity by imatrix" checkbox) and a calibration text file for perplexity evaluation.
5. **Start compression**: allocation, quantize, PPL, and bench run in sequence; progress streams to the log pane (quantize output itself is captured to `<output>.log`, so the pane can be quiet for a few minutes). **Stop** kills the whole process tree.

The CLI remains available directly:
`uv run --with numpy python tools/hosohoso/compression/auto_compress.py --help`.

## Backends

- **llama.cpp GGUF compression** — see [HosoHoso Compression](compression.md).
- **HosoHoso native packs** — build, convert, serve and bench `.hosohoso` packs; see [HosoHoso Native Packs](hosohoso-packs.md).
- **GGUF / llama.cpp serving** — `serve/engine/gguf_model.py` and `serve/engine/llama_server.py` run GGUF models through a private `llama-server`; see [running](../running.md) and [configuration](../configuration/index.md).
- **Finetune** — prepare data and train/export before compression; see [HosoHoso Finetune](finetune.md).

## Building the exe (Wails3)

Requires Go 1.27+, the Wails3 CLI
(`go install github.com/wailsapp/wails/v3/cmd/wails3@latest`), and Bun or Node
for the frontend:

```bash
cd tools/hosohoso/gui/frontend && bun install   # or npm install
cd .. && wails3 build                           # -> bin/hosohoso.exe
```

The Go backend (`tools/hosohoso/gui/appservice.go`) streams subprocess output
to the frontend over Wails events (batched via rAF). GUI details:
[GUI](gui.md).

## Building the engine for the GUI

The GUI's native-pack tab configures `build-hoso` with `-DCMAKE_CUDA_ARCHITECTURES=89` (Ada) and passes its `HOSOHOSO_MODELS` field to `-DHOSOHOSO_MODELS`. From a shell, CMake defaults to Blackwell (`sm_120` on x86-64, `sm_121` on Arm64); pass `-DCMAKE_CUDA_ARCHITECTURES=89` (or run `build_hoso.cmd` on Windows) for Ada. `-DHOSOHOSO_MODELS` is required. See [HosoHoso Native Packs](hosohoso-packs.md) and [building](../building.md).

## Requirements / notes

- GPU: benches/PPL assume a free GPU (no co-resident inference server);
  imatrix generation must be CPU-only (`-dev none`) on this llama.cpp build.
- Disk: BF16 sources and scaled-BF16 AWQ intermediates are large (tens of GB
  each); reserve room for the output GGUF and pack.
- Measured presets are model-dependent; re-measure PPL and throughput for any
  new model before treating a preset as a quality target.
- Honest gaps (no BFCL/GPQA/AIME/IFEval, no Ora scale tuning, imatrix sample
  size): see [measured results](results.md) "Honest gaps".
