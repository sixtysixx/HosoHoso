# HosoNuke

Direction-based abliteration and the optional Oathburn stage.

- Abliteration runs before lossy quantization, on BF16/F16/F32 sources.
- Oathburn is external and invoked only with `--uncensor oathburn`.
- Keep the direction format documented in `docs/compression/abliteration.md`.
