# HosoBuild

`.hosohoso` conversion, verification, and pack builders.

- `convert.py` is the main entry point; `arch/` holds per-architecture hooks.
- Keep format changes in sync with `docs/hosohoso-file-changelog.md` and
  `tools/HosoVerify/checks/python/model_file.py`.
- Tests live in `tools/HosoVerify/tests/Python/`.
