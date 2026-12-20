# swaggifier tooling (GGUF compression + knowledge-injection training)

All scripts are self-contained CLI programs: run `python scripts/<name>.py --help`.
Heavy dependencies are imported lazily, so `--help` works on a bare interpreter.

## `auto_compress.py` — sensitivity-driven GGUF compression

```bash
python scripts/auto_compress.py --model Inkling-2-Mini-BF16.gguf --out out/Inkling-2.6bpw.gguf \
    --target-bpw 2.6 --llama-dir ./llama --imatrix imatrix.gguf \
    --imatrix-sensitivity --calibration calibration.txt
```

- Scores every tensor (streaming RMS + outlier ratio from the BF16 weights,
  optionally weighted by imatrix activations), greedily upgrades the
  best sensitivity-gain-per-byte tensor until the bpw budget is met, writes a
  `--tensor-type-file`, runs `llama-quantize`, then `llama-perplexity` (PPL) and
  `llama-bench` (pp/tg tps).
- Prints `DONE {"iter", "size_bytes", "bpw", "ppl", "pp_tps", "tg_tps"}` as the
  last line; the perplexity log is `<out>.log`.
- Presets: `--speed`, `--asymmetric`, `--quality-4bit`, `--safeguards`,
  `--decouple-ngram` (PLE shard via `split_ngram.py`), `--mtp-draft`,
  `--awq`, `--gptq-stats`, `--routing-stats`, `--max-iters/--target-ppl`
  feedback loop, `--dry-run`.
- `kind_of()` knows Inkling and Qwen4 tensor names (expert gate/up/down,
  shared experts, attention, MTP layer, PLE table, norms/bf16 keeps).

Helpers: `gguf_io.py` (GGUF read/write + imatrix loader), `scale_tuning.py`
(AWQ scale search), `awq_scale.py`, `gptq_feedback.py`, `gptq_lite.py`,
`split_ngram.py`, `mtp_tune.py`, `runtime_tune.py`.

## `knowledge_data.py` — corpus → train/val JSONL

```bash
python scripts/knowledge_data.py --out out/knowledge/data \
    --sft-root ../localAI/qwen4-stats-data \
    --wiki calibration.txt wiki.train.tokens \
    --max-per-source 5000 --val-frac 0.02 --seed 0
```

- Reads the three local SFT parquet sources (`aya`: `inputs`/`targets`,
  `sc2`: `prompt`/`response`, `smoltalk`: `messages`) plus chunked wiki text
  (`chunk_wiki`: paragraphs ≥ 200 chars, buffered to ≥ 1000 chars).
- Deduplicates exact texts, shuffles per source, splits `--val-frac` per source,
  writes `train.jsonl` / `val.jsonl` lines `{"text": ..., "source": ...}`.
- Last line: `DATA_DONE {"train": N, "val": M, "sources": {...}}`.
- Missing sources print `skip <kind>: <path> not found`; missing pyarrow prints
  `skip <kind>: pyarrow not installed` (wiki-only runs still work).

## `train_knowledge.py` — QLoRA fine-tune + merged bf16 export

```bash
uv run --with "torch==2.11.0+cu128" \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --with transformers --with peft --with bitsandbytes --with accelerate \
    --with safetensors --with numpy \
  python scripts/train_knowledge.py \
    --model <HF snapshot dir> --train data/train.jsonl --val data/val.jsonl \
    --out out/adapter --export-dir out/merged --max-steps 50 --seq-len 1024
```

- Loads the unsloth bnb-4bit Inkling-2-Mini snapshot (`Inkling2LoopForConditionalGeneration`),
  attaches LoRA to `q_proj.linear`, `k_proj.linear`, `v_proj.linear`,
  `o_proj.linear`, `o_proj.gate_proj`, trains with the HF `Trainer`
  (bf16, gradient/activation checkpointing, adamw_torch), reports mean val loss
  before and after training.
- Saves the adapter to `--out` and, with `--export-dir`, a merged bf16 HF
  checkpoint in the raw checkpoint key layout (`model.llm.*`,
  `model.visual.*`, `model.llm.middle_cycle_cross_pass_queries`, padded
  `model.llm.unembed.weight`, `experts.gate_up_proj`/`down_proj` in bf16) that
  llama.cpp's `convert_hf_to_gguf.py` accepts as-is.
- Last line: `TRAIN_DONE {"base_eval_loss": ..., "tuned_eval_loss": ..., "ok": bool}`.
- Flags: `--seq-len 1024 --max-steps 50 --lr 2e-4 --lora-r 16 --lora-alpha 32
--lora-dropout 0.05 --grad-accum 4 --eval-samples 16 --seed 0
--offload-experts 15`.

### Notes / model-specific touch points

The implementation is verified against
`unsloth/Inkling-2-Mini-unsloth-bnb-4bit` on a 16 GB GPU (RTX 4080 SUPER) and
contains workarounds for transformers 5.27.1 + bitsandbytes 0.51:

- **bnb-quantized MoE experts**: the routed experts are bare 3-D
  `nn.Parameter`s stored as NF4 (`uint8` + `quant_state`); transformers only
  deserializes bnb tensors inside `bnb.nn.Linear4bit`, so `patch_inkling2_experts()`
  replaces `Inkling2LoopExperts` with a version that keeps tiny placeholder
  params, loads the packed stacks itself (`load_q_experts`), and runs
  `bnb.matmul_4bit` per expert with per-expert `QuantState` slices.
- **16 GB VRAM budget**: `device_map={"": 0, "model.vision_tower": "cpu"}` (the
  vision tower is unused for text SFT), the embedding and `lm_head` are moved to
  CPU with device-shuttling wrappers (`offload_to_cpu`) and the 200k-vocab fp32
  logits + cross-entropy run on CPU; `--offload-experts N` keeps N layers' expert
  stacks in pinned host memory (single-pass layers first, then loop-core layers)
  and streams per-expert slices with a custom autograd function
  (`OffloadedExpertMatmul`) so no GPU memory is held between forward and
  backward; the fp32 logits + loss are computed on CPU and only the scalar loss
  is moved back to the GPU for the Trainer.
- **Checkpoint loading**: the snapshot's `config.json` `quantization_config`
  wins over the `from_pretrained` kwarg, so `llm_int8_enable_fp32_cpu_offload`
  and `llm_int8_skip_modules` are injected into `config.quantization_config`;
  `use_kernels=False` avoids the `dynamic-conv1d` hub kernel (needs triton).
- **Merged export**: `merge_and_unload()` folds LoRA into the 4-bit linears,
  which are dequantized to bf16; expert stacks are dequantized layer-by-layer
  and the ~53 GB checkpoint is streamed to `model-0000N-of-0000M.safetensors`
  shards with `revert_weight_conversion` (filtering the non-reversible bnb
  deserialize op) to restore raw keys.

To port to another architecture (e.g. a Qwen4-35B-A3B bnb-4bit checkpoint):
swap the model class import, `patch_inkling2_experts` / `load_q_experts`
(raw expert key prefix), the LoRA `target_modules`, and the `device_map` /
vision-tower handling; the dataset, Trainer, eval and streaming export parts are
architecture-agnostic.

## `knowledge_pipeline.py` — end-to-end orchestrator

```bash
uv run --with numpy python scripts/knowledge_pipeline.py \
    --out out/knowledge-run --model <snapshot dir> \
    --sft-root ./data/sft --wiki calibration.txt wiki.train.tokens \
    --llama-dir ./llama --convert-script ./llama-src/convert_hf_to_gguf.py \
    --imatrix imatrix.gguf --target-bpw 2.6 --max-per-source 5000 --max-steps 50 --seq-len 1024
```

Stages (each stage's marker line is parsed):

1. `knowledge_data.py` → `DATA_DONE {json}`
2. `train_knowledge.py` → `TRAIN_DONE {json}` (skipped with `--skip-train`)
3. `convert_hf_to_gguf.py <merged> --outfile <out>/Inkling-Knowledge-BF16.gguf --outtype bf16`
4. `auto_compress.py --model <bf16.gguf> --out <out>/Inkling-Knowledge-2.6bpw.gguf --target-bpw 2.6
--llama-dir … --imatrix … --imatrix-sensitivity --calibration calibration.txt` → `DONE {json}`

Writes `<out>/summary.json` (`{"data", "train", "compress"}`) and prints
`PIPELINE_DONE <out>/summary.json`. The interpreter for each stage is chosen
automatically: `sys.executable` when the needed modules are importable, else
`uv run --with …` (with the cu128 torch pin for the torch stages).

## Tests

```bash
python -m unittest discover tools/swaggifier/tests -v
```

17 tests, numpy-only at import time: GGUF round-trip, bf16 conversion,
`kind_of` classification, allocation budget, asymmetric ladders, split-ngram,
scale tuning / GPTQ MSE reduction, CLI `--help` flag checks for
`auto_compress.py`, `knowledge_data.py` and `train_knowledge.py`, wiki
chunking, and `knowledge_data.build()` JSONL output.
