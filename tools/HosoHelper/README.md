# HosoHelper

Shared Python helpers used by the HosoHoso tools.

- `gguf_io.py`: GGUF metadata and tensor reading/writing.
- `llama.py`: locate and invoke llama.cpp binaries.
- `resolve_hf.py`: resolve Hugging Face repositories and snapshots.

Tools import these as `HosoHelper.*` from the repository root.
