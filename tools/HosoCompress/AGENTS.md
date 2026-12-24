# HosoCompress

GGUF quantization and evaluation pipeline (HosoQuantize).

- `auto_compress.py` orchestrates allocation, quantization, and PPL/bench.
- Keep presets and measured claims tied to evidence in
  `docs/compression/results.md`.
- Use shared GGUF helpers from `tools/HosoHelper/`; do not duplicate them.
