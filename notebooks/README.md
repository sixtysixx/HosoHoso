# Qwen4 benchmark fine-tuning notebooks

Two notebooks cover benchmark-derived fine-tuning:

| Notebook                                       | Trainer                                                                                                                  | Use                                                                                                                                                                                                   |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `finetune_qwen4_distillkit_kaggle_colab.ipynb` | **Arcee AI DistillKit** (`DistillationTrainer`, cross-entropy SFT) + PEFT QLoRA via `tools/HosoBench/benchmarks/distillkit_sft.py` | Primary end-to-end guide: data, DistillKit SFT, export, llama.cpp GGUF, HosoHoso quantization, `.hosohoso` conversion. Includes a `MODEL_FAMILY` switch for Qwen4 / NemoChonk Nano / NemoChonk Flash. |
| `finetune_qwen4_benchmarks.ipynb`              | Plain TRL/PEFT QLoRA (`Trainer`)                                                                                         | Minimal fallback if DistillKit is unavailable.                                                                                                                                                        |

Full guide: `docs/compression/finetune.md`. NemoChonk notes: `docs/guides/nemochonk.md`.

`finetune_qwen4_benchmarks.ipynb` QLoRA fine-tunes `Qwen/Qwen4-35B-A3B` on benchmark-derived SFT data built from [Kaggle Benchmarks](https://www.kaggle.com/benchmarks) and [Artificial Analysis Evaluations](https://artificialanalysis.ai/evaluations). It uses the repo's `tools/HosoBench/benchmarks/fetch_benchmarks.py`, `tools/HosoBench/benchmarks/make_finetune_data.py`, and the unified benchmark JSONL schema.

## Hardware

- Recommended: Kaggle Notebooks with 2x T4 (32 GB total) or Colab Pro with an L4 (24 GB) / A100 (40 GB).
- A free Colab T4 (16 GB) is likely too small for a 35B MoE model even in 4-bit; reduce `MAX_SEQ_LEN` and `MAX_STEPS` if you try.
- Enable a GPU before running: Colab `Runtime > Change runtime type > GPU`; Kaggle `Settings > Accelerator > GPU T4 x2`.
- Training uses 4-bit NF4 QLoRA (double quant, bf16/fp16 compute), gradient checkpointing, and `paged_adamw_8bit` when bitsandbytes is available.

## Run on Google Colab

1. Open `finetune_qwen4_benchmarks.ipynb` in Colab (upload or open from GitHub).
2. Select a GPU runtime (L4/A100 recommended).
3. Clone the repo into `/content/localAI`, or set `REPO_DIR` / `REPO_URL` in the config cell.
4. Run all cells. The adapter and tokenizer are written to `/content/qwen4-benchmark-lora`.

## Run on Kaggle Notebooks

1. Create a Notebook and pick `Settings > Accelerator > GPU T4 x2` (or a larger GPU).
2. Add the repo (for example as a Kaggle Dataset or cloned into `/kaggle/working/localAI`), then set `REPO_DIR`, or set `REPO_URL` and let the notebook clone it.
3. Run all cells. Outputs go to `/kaggle/working/qwen4-benchmark-lora`.

## Data modes

- `USE_SAMPLE_DATA=True` (default): uses committed `data/benchmarks/finetune/train.jsonl` and `val.jsonl`; if they are missing, builds them from `data/benchmarks/datasets` with `tools/HosoBench/benchmarks/make_finetune_data.py`.
- `USE_SAMPLE_DATA=False`: runs `tools/HosoBench/benchmarks/fetch_benchmarks.py --datasets --full --benchmarks ...` (needs network and the `datasets` package), then `make_finetune_data.py`. Gated benchmarks (GPQA, HLE, MMMU-Pro) are skipped by the fetcher with a message.
- `BENCHMARKS` defaults to `math500,mmlu_pro,aa_omniscience,global_mmlu_lite`; change it to any open adapter id from `data/benchmarks/catalog.json`.

## Outputs and next steps

- `OUTPUT_DIR` contains the PEFT LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`), tokenizer files, and training state.
- Merge/export with `python tools/HosoFinetune/train_knowledge.py --model Qwen/Qwen4-35B-A3B --train data/benchmarks/finetune/train.jsonl --val data/benchmarks/finetune/val.jsonl --out out/lora --export-dir out/merged`, or merge the saved adapter with PEFT `merge_and_unload()`.
- Evaluate with `python tools/HosoBench/benchmarks/run_benchmarks.py --base-url http://127.0.0.1:8099/v1 --model <served-model> --datasets math500,mmlu_pro --limit 20`.

## Requirements and caveats

- `requirements.txt` lists the minimal QLoRA stack (`transformers>=4.57` for Qwen4 MoE support, `peft`, `bitsandbytes`, `accelerate`, `datasets`, plus tokenizer helpers).
- Benchmark contamination: training on benchmark items inflates scores on those exact items. Keep a held-out split and report results on fresh or private splits.
- Licenses: benchmark datasets retain their upstream licenses; Qwen4 weights are Apache-2.0. Review dataset terms before redistributing data or adapters.
