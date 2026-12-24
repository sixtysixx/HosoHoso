# HosoBuild

Builders and converters for `.hosohoso` packs.

- `convert.py`: GGUF, HF checkpoint, and drafter conversion plus `--verify`.
- `checkpoint_*.py`: per-model checkpoint converters.
- `nemochonk_pack.py`, `nemotronh_pack.py`, `stq_pack.py`: pack builders.
- `verify_pack.py`: pack verification helpers.

```sh
python3 tools/HosoBuild/convert.py --gguf MODEL.gguf --out MODEL.hosohoso
python3 tools/HosoBuild/convert.py --verify PACK.hosohoso --gguf MODEL.gguf
```

Docs: [native packs](../docs/compression/hosohoso-packs.md),
[the `.hosohoso` file](../docs/model-file.md).
