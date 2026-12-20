# Swaggifier component tree

Swaggifier is organized around component boundaries, with thin CLI entry points, shared helpers isolated in `common/`, and tests beside the components. Intent and documentation live under `docs/compression/`; measured evidence lives under `docs/compression/results/`.

```text
tools/swaggifier/
├── README.md                 # this component map
├── __init__.py
├── common/                   # shared, dependency-free helpers
│   ├── gguf_io.py            # GGUF reader/writer + imatrix loader
│   └── resolve_hf.py         # Hugging Face model resolution/download
├── compression/              # Swaggified Compression
│   ├── auto_compress.py      # allocation + llama-quantize + PPL/bench
│   ├── awq_scale.py          # AWQ per-channel scaling
│   ├── gptq_feedback.py      # GPTQ error-feedback patching
│   ├── gptq_lite.py          # diagonal-Hessian prototype
│   ├── qwen4_expert_stats_gguf.py
│   └── split_ngram.py        # PLE n-gram shard split
├── finetune/                 # Swaggified Finetune
│   ├── knowledge_data.py     # corpus -> train/val JSONL
│   ├── train_knowledge.py    # QLoRA fine-tune + merged bf16 export
│   └── knowledge_pipeline.py # data -> train -> GGUF -> compress
├── abliteration/             # Abliteration
│   └── abliterate.py
├── tuning/                   # runtime/MTP/scale tuning helpers
│   ├── mtp_tune.py
│   ├── runtime_tune.py
│   └── scale_tuning.py
├── gui/                      # Wails3 desktop app (Go + web frontend)
│   └── bin/swaggifier.exe
└── tests/                    # unittest modules; mirror component names
    ├── test_swaggifier.py
    ├── test_knowledge_data.py
    └── test_abliterate.py
```

## Conventions

- **One component, one directory.** Compression, finetune, abliteration, and tuning code do not import each other's internals; shared GGUF/network helpers live in `common/`.
- **Thin entry points.** Each script is runnable directly and imports only what it needs; heavy ML dependencies stay lazy so `--help` works on a bare interpreter.
- **Tests beside the tree.** Run from the repository root with `python -m unittest discover tools/swaggifier/tests -v` (or run a single test file).
- **Intent vs. evidence.** Design and usage docs are in `docs/compression/`; benchmark/PPL logs and type maps are in `docs/compression/results/`.
- **External artifacts stay out of git.** Large GGUFs, checkpoints, `out/`, and run logs are generated artifacts.

## Commands

```bash
# Compression
python tools/swaggifier/compression/auto_compress.py --help

# Finetune data and training
python tools/swaggifier/finetune/knowledge_data.py --help
python tools/swaggifier/finetune/train_knowledge.py --help
python tools/swaggifier/finetune/knowledge_pipeline.py --help

# Abliteration
python tools/swaggifier/abliteration/abliterate.py --help

# GUI discovery expects tools/swaggifier/compression/auto_compress.py
tools/swaggifier/gui/bin/swaggifier.exe
```

## Documentation

- [Component index](../../docs/compression/index.md)
- [Swaggifier](../../docs/compression/swaggifier.md)
- [Swaggified Compression](../../docs/compression/compression.md)
- [Swaggified Finetune](../../docs/compression/finetune.md)
- [Swaggifier Native Packs](../../docs/compression/swaggifier-packs.md)
- [Abliteration](../../docs/compression/abliteration.md)
- [Results](../../docs/compression/results.md)
