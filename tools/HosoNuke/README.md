# HosoNuke

Refusal-direction abliteration and optional Oathburn uncensoring.

- `abliterate.py`: direction-based ablation on BF16/F16/F32 GGUFs.
- `oathburn_stage.py`: external Oathburn stage (AGPL-3.0, not vendored).

```sh
uv run --with numpy python tools/HosoNuke/abliterate.py \
  --model path/to/model-BF16.gguf --out path/to/model-abliterated.gguf \
  --direction data/abliteration/qwen4_refusal_dirs.npy --layer 16 --strength 1.5
```

`convert.py --uncensor oathburn` also invokes the Oathburn stage. Docs:
[abliteration](../docs/compression/abliteration.md).
