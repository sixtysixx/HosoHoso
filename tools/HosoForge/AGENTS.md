# HosoForge

`hosoforge` converts dense transformer GGUF files into exact-reconstruction
MoE GGUF files.

- Package code: `hosoforge/`; tests: `tests/`; tiny fixture:
  `hosoforge/examples/tiny/`.
- Read `README.md` for the stage pipeline (detect, calibrate, partition,
  router, utilization, export, allocate, verify).
- Run tests with `python -m pytest tests -q`; keep proof and determinism
  guarantees intact.
