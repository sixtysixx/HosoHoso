# Swaggifier

Swaggifier is the model-compression and Swaggifier pack toolset. It is split into separate components so each workflow has its own entry point and documentation:

| Component | What it covers | Details |
| --- | --- | --- |
| **Swaggifier** | Desktop GUI, CLI entry point, backends, build and script discovery | this page |
| **Swaggified Compression** | Sensitivity allocation, `llama-quantize`, imatrix, AWQ/GPTQ, evaluation | [compression.md](compression.md) |
| **Swaggified Finetune** | Benchmark-derived data, DistillKit QLoRA, knowledge training, export | [finetune.md](finetune.md) |
| **Swaggifier Native Packs** | Build, convert, serve and bench `.swaggifier` packs | [swaggifier-packs.md](swaggifier-packs.md) |
| **Abliteration** | Refusal-direction removal before compression | [abliteration.md](abliteration.md) |
| **GUI** | Wails3 desktop app details | [gui.md](gui.md) |
| **Results** | Measured PPL, throughput and model findings | [results.md](results.md) |

## Quick start (GUI exe, Windows)

`tools/swaggifier/gui/bin/swaggifier.exe` is the Wails3/Go + web frontend. The llama.cpp backend shells out to `uv run --with numpy python tools/swaggifier/compression/auto_compress.py`, so keep `tools/swaggifier/compression/auto_compress.py` discoverable from the exe/cwd or an ancestor directory (see [GUI](gui.md)) and `uv` on PATH:

1. Double-click `swaggifier.exe`.
2. Pick the source BF16 GGUF, output path, and target bpw (default 2.6).
3. Pick the llama.cpp directory containing `llama-quantize.exe`, `llama-perplexity.exe`, `llama-bench.exe` (b13335 used for all results).
4. Optional: imatrix GGUF (+ "weight sensitivity by imatrix" checkbox) and a calibration text file for perplexity evaluation.
5. **Start compression**: allocation, quantize, PPL, and bench run in sequence; progress streams to the log pane (quantize output itself is captured to `<output>.log`, so the pane can be quiet for a few minutes). **Stop** kills the whole process tree.

The CLI remains available directly:
`uv run --with numpy python tools/swaggifier/compression/auto_compress.py --help`.

## Backends

- **llama.cpp GGUF compression** — see [Swaggified Compression](compression.md).
- **Swaggifier** — build, convert, serve and bench `.swaggifier` packs; see [Swaggifier Native Packs](swaggifier-packs.md).
- **Finetune** — prepare data and train/export before compression; see [Swaggified Finetune](finetune.md).

## Building the exe (Wails3)

Requires Go 1.27+, the Wails3 CLI
(`go install github.com/wailsapp/wails/v3/cmd/wails3@latest`), and Bun or Node
for the frontend:

```bash
cd tools/swaggifier/gui/frontend && bun install   # or npm install
cd .. && wails3 build                           # -> bin/swaggifier.exe
```

The Go backend (`tools/swaggifier/gui/appservice.go`) streams subprocess output
to the frontend over Wails events (batched via rAF). GUI details:
[GUI](gui.md).

## Requirements / notes

- GPU: benches/PPL assume a free GPU (no co-resident inference server);
  imatrix generation must be CPU-only (`-dev none`) on this llama.cpp build.
- Disk: BF16 sources and scaled-BF16 AWQ intermediates are large (tens of GB
  each); reserve room for the output GGUF and pack.
- Measured presets are model-dependent; re-measure PPL and throughput for any
  new model before treating a preset as a quality target.
- Honest gaps (no BFCL/GPQA/AIME/IFEval, no Ora scale tuning, imatrix sample
  size): see [measured results](results.md) "Honest gaps".
