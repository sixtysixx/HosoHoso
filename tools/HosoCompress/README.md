# HosoCompress (HosoQuantize)

GGUF compression and evaluation pipeline.

- `auto_compress.py`: sensitivity allocation, `--alloc-search` mixed-precision
  error search, imatrix, quantization, PPL and `llama-bench`, presets.
- `awq_scale.py`, `gptq_feedback.py`, `gptq_lite.py`: AWQ/GPTQ preprocessing.
- `qwen4_expert_stats_gguf.py`, `split_ngram.py`: model-specific helpers.

```sh
uv run --with numpy python tools/HosoCompress/auto_compress.py --help
```

Needs a llama.cpp build dir with `llama-quantize`, `llama-perplexity`,
`llama-bench`, and `llama-imatrix`. Docs:
[compression](../docs/compression/compression.md),
[results](../docs/compression/results.md).
