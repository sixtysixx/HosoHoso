# HosoHoso Finetune

HosoHoso Finetune covers the fine-tuning and knowledge-injection workflow from benchmark-derived SFT data to a local HosoHoso pack. See the [HosoHoso component index](index.md) for the other components.

This guide covers the full path from benchmark-derived SFT data to a local HosoHoso pack:

1. Prepare `{"text": ...}` SFT data from [Kaggle Benchmarks](https://www.kaggle.com/benchmarks) and [Artificial Analysis Evaluations](https://artificialanalysis.ai/evaluations).
2. Fine-tune `Qwen/Qwen4-35B-A3B` with **Arcee AI DistillKit** (`DistillationTrainer`, cross-entropy SFT) and PEFT QLoRA on a Kaggle Notebook or Google Colab GPU.
3. Export the adapter / merged checkpoint, convert to BF16 GGUF with llama.cpp.
4. Quantize with **HosoHoso** (`tools/hosohoso/compression/auto_compress.py`).
5. Convert the GGUF to a `.hosohoso` pack and serve it with HosoHoso.

The companion notebook is [`notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb`](../../notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb). It also has a `MODEL_FAMILY` switch for NemoChonk Nano / Flash; see [NemoChonk](../guides/nemochonk.md) for that path.

## Hardware and model choices

| Model                                         | Parameters                     | Context | Recommended inference hardware   | Kaggle / Colab fine-tuning note                                                                                                  |
| --------------------------------------------- | ------------------------------ | ------- | -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `Qwen/Qwen4-35B-A3B`                          | 35B total, 3B active MoE       | 1M      | 1 GPU (HosoHoso pack)            | QLoRA 4-bit NF4 fits a Colab L4 (24 GB) / A100 (40+ GB) or Kaggle GPU with enough VRAM. Free Colab T4 16 GB is likely too small. |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview`    | 95.2B total, 6.7B active MoE   | 1M      | 1x H100 / H200 (MXFP4)           | Standard Transformers/DistillKit training is not available yet; see [NemoChonk](../guides/nemochonk.md).                         |
| `mistralai/NemoChonk-Flash-422B-A24B-Preview` | 422.1B total, 24.1B active MoE | 1M      | 8x H100, 4x H200, 2-4x Blackwell | Large-cluster training only; see [NemoChonk](../guides/nemochonk.md).                                                            |

Arcee AI's open-source training toolkit is [DistillKit](https://github.com/arcee-ai/DistillKit). It is built on Transformers, TRL and Accelerate and exposes `DistillationTrainer`, loss functions, and YAML-driven training. DistillKit's CLI always requires a teacher (online model or pre-captured logits), and its current config does not expose PEFT/LoRA directly. For benchmark SFT on a single Kaggle/Colab GPU, this repo adds `tools/benchmarks/distillkit_sft.py`, which instantiates DistillKit's `DistillationTrainer` with `CrossEntropyLoss` only and adds 4-bit NF4 QLoRA. For full fine-tuning or teacher distillation on a larger GPU, use DistillKit's native `distillkit config.yaml` CLI as shown below.

Arcee also publishes [Spectrum](https://github.com/arcee-ai/Spectrum), which ranks layers by signal-to-noise ratio for selective fine-tuning. It is optional: run it to produce an unfrozen-parameter list, then use that list with DistillKit's `frozen_res` / `frozen_modules` or with Axolotl.

## 1. Prepare the data

From the repository root:

```bash
# Small sample first (5 rows per open adapter, committed samples also work)
python tools/benchmarks/fetch_benchmarks.py --datasets --limit 5 --force

# Or fetch full open datasets (needs the `datasets` package)
python tools/benchmarks/fetch_benchmarks.py --datasets --full --benchmarks math500,mmlu_pro,aa_omniscience,global_mmlu_lite

# Build train/val JSONL with a "text" column
python tools/benchmarks/make_finetune_data.py \
  --in-dir data/benchmarks/datasets \
  --out-dir data/benchmarks/finetune \
  --benchmarks math500,mmlu_pro,aa_omniscience,global_mmlu_lite
```

Outputs are `data/benchmarks/finetune/train.jsonl` and `val.jsonl`. Each line is `{"text": "..."}`. The unified source schema and benchmark catalog are documented in [benchmarks](../benchmarks/index.md).

### Domain presets and mixtures

`configs/finetune_presets.json` defines Qwen4 fine-tuning recipes by work field. Each preset selects benchmark datasets with optional metadata filters, renders records with Qwen4's own chat/tool protocol, and recommends LoRA/training settings.

| Preset | Focus |
| --- | --- |
| `coding` | Python/code generation and software engineering |
| `tool_usage` | Function calling, argument extraction, parallel calls |
| `legal` | Legal reasoning, statutes, regulatory knowledge |
| `financial` | Finance, accounting, economics, business analysis |
| `reasoning` | In-depth chain-of-thought reasoning |
| `problem_solving` | Multi-step math, code, and applied STEM |
| `math` | Mathematics and quantitative reasoning |
| `science` | STEM knowledge and scientific reasoning |
| `medical` | Medical knowledge and clinical reasoning |
| `general` | Broad knowledge and general assistant behavior |

List, build, and mix presets:

```bash
python tools/benchmarks/finetune_presets.py --list

# Single domain
python tools/benchmarks/finetune_presets.py --presets coding \
  --out-dir data/benchmarks/finetune/coding

# Mix several domains with weights (smooth weighted round-robin)
python tools/benchmarks/finetune_presets.py --mix coding:0.6,tool_usage:0.4 \
  --max-records 2000 --out-dir data/benchmarks/finetune/coding_tools

# Config-only (no dataset build) for a custom recipe
python tools/benchmarks/finetune_presets.py --mix legal:0.5,financial:0.5 \
  --config-only --config-out configs/finetune_presets/qwen4_mixed_legal_financial.yaml
```

Each build writes `train.jsonl`, `val.jsonl`, `recipe.json` (source counts, skipped rows, weights), and `distillkit.yaml`. Run the generated config with:

```bash
python tools/benchmarks/distillkit_sft.py \
  --config data/benchmarks/finetune/coding/distillkit.yaml --dry-run
python tools/benchmarks/distillkit_sft.py \
  --config data/benchmarks/finetune/coding/distillkit.yaml
```

Ready-made single-domain configs and mixed examples are in `configs/finetune_presets/` (`qwen4_coding.yaml`, `qwen4_tool_usage.yaml`, `qwen4_mixed_coding_tool_usage.yaml`, and so on). They expect the corresponding `data/benchmarks/finetune/<preset>/` files, so run the builder first. Mixing takes the largest sequence length, LoRA rank/alpha, and step/accumulation counts; learning rate and dropout are weight-averaged. Override with `--sequence-length`, `--lora-r`, `--lora-alpha`, `--max-steps`, `--learning-rate`, `--model`, or `--output-dir`.

For legal, financial, and other domains missing from the local benchmark sample, fetch the full open datasets or drop domain JSONL files at `data/benchmarks/finetune_sources/<preset>.jsonl`. Both unified benchmark records and pre-rendered `{"text": ...}` rows are accepted. `tool_usage` renders tool schemas and Qwen4 `<tool_call>` blocks; `make_finetune_data.py --format qwen4` provides the same renderer for ad-hoc datasets.

## 2. Install Arcee DistillKit and QLoRA dependencies

On Colab or Kaggle, PyTorch is preinstalled; keep it and install the rest:

```bash
pip install -r notebooks/requirements.txt
git clone --depth 1 https://github.com/arcee-ai/DistillKit.git
pip install -e DistillKit
```

DistillKit's current `pyproject.toml` installs TRL, Accelerate, Transformers, Datasets, Pydantic, Click and Weights & Biases. Optional Spectrum:

```bash
git clone --depth 1 https://github.com/arcee-ai/Spectrum.git
pip install -r Spectrum/requirements.txt
```

## 3. Fine-tune Qwen4 with DistillKit

### Option A: QLoRA SFT on Kaggle / Colab (recommended)

The config is [`configs/finetune_qwen4_distillkit.yaml`](../../configs/finetune_qwen4_distillkit.yaml):

```yaml
model: Qwen/Qwen4-35B-A3B
output_dir: qwen4-distillkit-lora
train_file: data/benchmarks/finetune/train.jsonl
val_file: data/benchmarks/finetune/val.jsonl
sequence_length: 1024
load_in_4bit: true
lora:
  enabled: true
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: all-linear
training_args:
  max_steps: 200
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 2.0e-4
  gradient_checkpointing: true
  optim: paged_adamw_8bit
```

Validate the plan, then train:

```bash
python tools/benchmarks/distillkit_sft.py --config configs/finetune_qwen4_distillkit.yaml --dry-run
python tools/benchmarks/distillkit_sft.py --config configs/finetune_qwen4_distillkit.yaml
```

Useful overrides: `--model`, `--output-dir`, `--train-file`, `--val-file`. Set `merge_dir` in the YAML (or `MERGE_ADAPTER = True` in the notebook) to merge the LoRA adapter into a merged HF checkpoint after training; this needs extra RAM/VRAM.

What the launcher does:

- Loads the tokenizer and model in 4-bit NF4 with `BitsAndBytesConfig`, falling back across `AutoModelForCausalLM`, multimodal auto classes, and `Qwen4MoeForConditionalGeneration`.
- Unwraps `.language_model` for multimodal wrappers when `unwrap_language_model: true`.
- Attaches PEFT LoRA with `prepare_model_for_kbit_training` and `LoraConfig`.
- Builds a DistillKit `DistillationTrainer` with `LossFunctionConfig(function=CROSS_ENTROPY, weight=1.0)` and a null teacher signal (`CrossEntropyLoss` ignores the signal).
- Saves the adapter and tokenizer to `output_dir`; optionally merges and saves to `merge_dir`.

On OOM, lower `sequence_length` (for example 512), `max_steps`, or `per_device_train_batch_size`, close other GPU notebooks, or use a Colab L4/A100 or a larger Kaggle GPU.

### Option B: native DistillKit full fine-tune or distillation

On a larger GPU (or multi-GPU with Accelerate/DeepSpeed), use DistillKit's CLI directly. Example online-distillation config:

```yaml
project_name: qwen4-distill
model: Qwen/Qwen4-35B-A3B
output_path: ./qwen4-distilled
use_flash_attention: true
sequence_length: 4096
dataset:
  train_dataset:
    repo_id: allenai/tulu-3-sft-mixture
    split: train
  seed: 42
loss_functions:
  - function: cross_entropy
    weight: 0.5
  - function: kl
    weight: 0.5
    temperature: 2.0
    missing_probability_handling: zero
teacher:
  kind: hf
  path: <teacher-model-id-or-path>
  kwargs:
    attn_implementation: flash_attention_2
    torch_dtype: bfloat16
training_args:
  dataset_text_field: text
  num_train_epochs: 1
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 1.0e-5
  bf16: true
  optim: paged_adamw_8bit
  gradient_checkpointing: true
  report_to: none
```

Run `distillkit config.yaml`. For offline distillation, set `teacher.kind: dataset` and the matching logit-compression config; see the [DistillKit README](https://github.com/arcee-ai/DistillKit#readme). DistillKit's `frozen_modules` / `frozen_res` let you train only selected modules or layers; `frozen_modules` can freeze the vision tower when training a multimodal checkpoint.

### Notebook path

Open [`notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb`](../../notebooks/finetune_qwen4_distillkit_kaggle_colab.ipynb) in Colab or Kaggle:

1. Select a GPU runtime (Colab: Runtime > Change runtime type > GPU; Kaggle: Settings > Accelerator > GPU).
2. Set `REPO_DIR` or `REPO_URL` in the config cell.
3. Keep `MODEL_FAMILY = "qwen4"` and `DRY_RUN = False`, then run all cells. The notebook installs DistillKit, prepares data, writes the YAML config, runs the dry-run, trains, and prints the HosoHoso conversion commands.

## 4. Export the trained model

The adapter is in `qwen4-distillkit-lora/` (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files). To merge with PEFT on a machine with enough memory:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen4-35B-A3B", torch_dtype="auto", device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, "qwen4-distillkit-lora")
merged = model.merge_and_unload()
merged.save_pretrained("qwen4-distillkit-merged", safe_serialization=True)
AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True).save_pretrained("qwen4-distillkit-merged")
```

Alternatively set `merge_dir` in the YAML and let `distillkit_sft.py` merge after training. The repo also has a plain TRL/PEFT QLoRA fallback in `tools/hosohoso/finetune/train_knowledge.py` (`--model ... --train ... --out ... --export-dir ...`).

## 5. Convert to BF16 GGUF with llama.cpp

Build llama.cpp with the tools HosoHoso needs (`llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-bench`):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_UI=OFF
cmake --build llama.cpp/build --target llama-quantize llama-imatrix llama-perplexity llama-bench -j
```

Convert the merged HF checkpoint to BF16 GGUF:

```bash
python llama.cpp/convert_hf_to_gguf.py qwen4-distillkit-merged \
  --outfile qwen4-ft-BF16.gguf --outtype bf16
```

If llama.cpp emits a separate multimodal projector (`mmproj`), keep it next to the text GGUF. When building the `.hosohoso` pack, `--sections-from models/Qwen4-35B-A3B-NVFP4.hosohoso` copies the tokenizer, drafter and vision sections from an existing Qwen4 pack.

## 6. Quantize with HosoHoso

Build an importance matrix (required by `--speed`) from calibration text:

```bash
llama.cpp/build/bin/llama-imatrix -m qwen4-ft-BF16.gguf -f calibration.txt -o qwen4-ft-imatrix.gguf
```

`calibration.txt` is plain text used for perplexity evaluation; any representative text works (for example extracted from the validation split). Then run HosoHoso:

```bash
# Speed preset (requires --imatrix; ~2.6-2.7 bpw depending on model)
python tools/hosohoso/compression/auto_compress.py \
  --model qwen4-ft-BF16.gguf --out qwen4-ft-HosoHoso.gguf \
  --target-bpw 2.6 --speed \
  --imatrix qwen4-ft-imatrix.gguf --calibration calibration.txt \
  --llama-dir llama.cpp/build/bin

# Quality-first 4-bit preset (strict >= 4-bit floor, no imatrix needed)
python tools/hosohoso/compression/auto_compress.py \
  --model qwen4-ft-BF16.gguf --out qwen4-ft-4bit.gguf \
  --quality-4bit --calibration calibration.txt \
  --llama-dir llama.cpp/build/bin
```

Add `--dry-run` to inspect the tensor allocation first. Optional `--abliterate-direction <dirs.npy> --abliterate-layer 16 --abliterate-strength 1.5` runs refusal-direction ablation before quantization. The Wails GUI in `tools/hosohoso/gui` exposes the same options.

Note: in local measurements, the `--speed` preset produced repetitive long code/reasoning output compared with the NVFP4 pack, while `--quality-4bit` trades size for quality. Choose based on your deployment target and validate on held-out prompts.

## 7. Convert to `.hosohoso` and serve

```bash
python tools/convert/convert.py \
  --gguf qwen4-ft-HosoHoso.gguf \
  --sections-from models/Qwen4-35B-A3B-NVFP4.hosohoso \
  --compat-bf16 \
  --out models/Qwen4-35B-A3B-FT-HosoHoso.hosohoso \
  --name "Qwen4-35B-A3B-FT" --force
```

Add the pack to `hosohoso_config.json` with `"vision": "dynamic"` (and your desired sampling settings), then serve and verify:

```bash
bin/hosohoso serve --config hosohoso_config.json
python tools/benchmarks/run_benchmarks.py --base-url http://127.0.0.1:8099/v1 \
  --model Qwen4-35B-A3B-FT --datasets math500,mmlu_pro --limit 5
```

The `--sections-from` pack supplies the tokenizer, drafter and vision sections; `--compat-bf16` converts small control tensors that the engine expects in BF16.

## NemoChonk switch

To target Mistral's NemoChonk family instead of Qwen4, set `MODEL_FAMILY` in the notebook to `nemochonk-nano` or `nemochonk-flash`. Training is not yet supported by standard Transformers/DistillKit because NemoChonk uses Mistral's custom GDP + sparse-MQA + MXFP4 architecture and currently ships inference support through Mistral's vLLM fork and llama.cpp PR #35028. See [NemoChonk](../guides/nemochonk.md) for model specs, vLLM serving, GGUF conversion, HosoHoso notes, license terms, and the HosoHoso engine limitation.

## Caveats

- **Benchmark contamination:** training on benchmark items inflates exact-item scores. Keep a held-out split and report results on fresh or private data.
- **Licenses:** benchmark datasets retain their upstream licenses. Qwen4 weights are Apache-2.0. NemoChonk weights use the Mistral 5 Ecosystem Open-Weight License.
- **Memory:** merging a 35B model and converting to GGUF need substantial RAM/disk. Plan for tens of GB of free disk on Colab/Kaggle.
- **HosoHoso presets:** `--speed` requires `--imatrix`; always `--dry-run` first and compare PPL / held-out benchmark results against the NVFP4 baseline.

## Local exploration on RTX 4080 SUPER (16 GB, sm_89)

Validated locally without modifying the shipped pipeline:

- `tools/benchmarks/make_finetune_data.py --in-dir data/benchmarks/datasets --out-dir .omp/finetune-exp --val-frac 0.15 --format chatml` produced 324 train and 61 validation `{"text": ...}` records from the local benchmark JSONLs (eval-only tasks skipped, chain-of-thought preserved).
- `tools/benchmarks/distillkit_sft.py --config .omp/finetune-exp/distillkit_qwen4.json --dry-run` validated the QLoRA plan (`Qwen/Qwen4-35B-A3B`, 4-bit, LoRA `r=16`/`alpha=32`, `max_steps=200`, sequence length 1024, cosine schedule, warmup 0.03).
- `train_knowledge.py` and `knowledge_pipeline.py` now expose `--warmup-ratio`, `--lr-scheduler-type`, tokenizer saving, `--eval-steps` + `load_best_model_at_end`, and record `trainable_params`, `peak_cuda_mb`, `calibration_file`, and `imatrix` in their markers/summary.

Local QLoRA training was not executed here: this machine's `.venv` has CPU-only `torch 2.16.0+cpu` without `peft`, `bitsandbytes`, `accelerate`, or `datasets`, and `models/` contains `.hosohoso` packs rather than an HF BF16 Qwen4 checkpoint. Use the Colab/Kaggle path above (or a CUDA-enabled venv plus the HF checkpoint) for actual training.

For quality recovery at equal pack size, a domain-balanced calibration text was prepared by mixing the 324 reasoning/code/tool-call examples with 2 MB of the existing `artifacts/swaggifier/calibration.txt`; the existing `artifacts/swaggifier/imatrix*.gguf` files can seed an imatrix re-quantization experiment with `auto_compress.py --imatrix-sensitivity --speed`.
