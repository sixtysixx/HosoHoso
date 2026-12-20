# qwengine additions — swaggifier script set

Drop-in Python tooling for [satellitedown/qwengine](https://github.com/satellitedown/qwengine):
the complete swaggifier script set (GGUF auto-compression / evaluation + the
knowledge-injection training pipeline).

```
tools/swaggifier/
  README.md          per-script usage, flags, requirements
  scripts/           12 Python modules (see below)
  tests/             2 unittest modules (numpy-only, no torch/pyarrow needed)
```

## Install into the qwengine repo

```bash
cp -r qwengine-additions/tools/swaggifier <path-to-qwengine>/tools/swaggifier
```

Then append the lines from `.gitignore.append` to qwengine's `.gitignore`
(ignores the `out/` run directory: merged bf16 checkpoints and GGUF artifacts).

Nothing in qwengine's C++ build, `scripts/`, or existing `tools/` is touched:
everything lives under `tools/swaggifier/` and its tests are plain Python
unittest (run them with `python -m unittest discover tools/swaggifier/tests`,
not through qwengine's CMake `ctest`).

## What is in the set

### Compression + evaluation (GGUF, llama.cpp)

| file                                                                                                  | role                                                                                                                                                                                                                        |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/auto_compress.py`                                                                            | sensitivity-driven per-tensor quantization to a target bpw + llama-perplexity/llama-bench eval (`--speed`, `--asymmetric`, `--quality-4bit`, `--safeguards`, `--decouple-ngram`, `--mtp-draft`, `--awq`, `--gptq-stats`, …) |
| `scripts/gguf_io.py`                                                                                  | dependency-free GGUF header/tensor reader/writer + imatrix loader                                                                                                                                                           |
| `scripts/scale_tuning.py`, `scripts/awq_scale.py`, `scripts/gptq_feedback.py`, `scripts/gptq_lite.py` | AWQ scale search and GPTQ error-feedback weight patching                                                                                                                                                                    |
| `scripts/split_ngram.py`                                                                              | split the PLE n-gram table into a separate GGUF shard (`--decouple-ngram`)                                                                                                                                                  |
| `scripts/mtp_tune.py`, `scripts/runtime_tune.py`                                                      | MTP/nextn and runtime flag tuning helpers                                                                                                                                                                                   |

`auto_compress.kind_of()` already classifies Qwen4 / Inkling expert tensors
(`ffn_gate_up_exps`, `ffn_down_exps`, `ffn_gate_shexp`, `attn_*`, `hc_*`, …),
so the Qwen4-35B-A3B GGUF exports work out of the box.

### Knowledge-injection training pipeline

| file                                                       | role                                                                                                                                                                                                            |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/knowledge_data.py`                                | SFT parquet (aya / sc2 / smoltalk) + wiki text → deduplicated, shuffled `train.jsonl` / `val.jsonl` (`{"text", "source"}` per line)                                                                             |
| `scripts/train_knowledge.py`                               | QLoRA fine-tune of the unsloth bnb-4bit Inkling-2-Mini snapshot → LoRA adapter + merged bf16 HF checkpoint in the raw key layout llama.cpp's `convert_hf_to_gguf.py` expects, plus before/after validation loss |
| `scripts/knowledge_pipeline.py`                            | end-to-end orchestrator: data → QLoRA train/merge → `convert_hf_to_gguf.py` (bf16) → `auto_compress.py` → `summary.json`                                                                                        |
| `tests/test_swaggifier.py`, `tests/test_knowledge_data.py` | unit tests (17 tests, numpy-only; CLI `--help` checks prove the heavy imports are lazy)                                                                                                                         |

## Requirements

- Python 3.10+; `numpy` for the compression scripts and tests.
- `pyarrow` for `knowledge_data.py` parquet sources (it skips sources with a
  message if missing; wiki-only runs work without it).
- For `train_knowledge.py`: `torch` (CUDA wheel), `transformers >= 5.27`,
  `peft`, `bitsandbytes >= 0.51`, `accelerate`, `safetensors`.
  `knowledge_pipeline.py` builds the environment with `uv run --with …`
  (`TORCH_SPEC = "torch==2.11.0+cu128"` at the top — adjust the pin if your
  CUDA/driver stack differs).
- External (not bundled): llama.cpp binaries (`llama-quantize`, `llama-perplexity`,
  `llama-bench`) and the matching `convert_hf_to_gguf.py` source tree; an
  imatrix GGUF and a calibration text file for `auto_compress.py`.

## Quick checks after copying

```bash
cd <qwengine>
python -m unittest discover tools/swaggifier/tests -v      # 17 tests, numpy only
python tools/swaggifier/scripts/auto_compress.py --help
python tools/swaggifier/scripts/knowledge_data.py --help
python tools/swaggifier/scripts/train_knowledge.py --help  # works without torch installed
```

## Relationship to qwengine's NVFP4 engine

qwengine serves **NVFP4 safetensors** checkpoints natively; the compression
scripts here operate on **BF16 GGUF** via llama.cpp. They are complementary:

- use `auto_compress.py` to produce GGUF variants (for llama.cpp / Ollama /
  LM Studio) from a BF16 GGUF of the same model family;
- the training side (`knowledge_data.py` → `train_knowledge.py` →
  `knowledge_pipeline.py`) is the verified implementation for the
  **Inkling-2-Mini bnb-4bit** snapshot. For a Qwen4-35B-A3B run you need a
  bnb-4bit (or other trainable) HF checkpoint and to adapt the
  architecture-specific hooks in `train_knowledge.py` (`patch_inkling2_experts`,
  LoRA `target_modules`, `device_map`, the `Inkling2LoopForConditionalGeneration`
  class import); see `tools/swaggifier/README.md` for the exact touch points.
