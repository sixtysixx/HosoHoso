# HosoQuantize

HosoQuantize is the GGUF quantization and evaluation workflow in `tools/HosoCompress/auto_compress.py`. It compresses a BF16/F32 GGUF supported by llama.cpp to a target size or bits-per-weight (bpw) with sensitivity-scored per-tensor type allocation, quantizes with llama.cpp, and evaluates with perplexity and `llama-bench`.

The component map lives in [HosoHoso](hosohoso.md). See [measured results](results.md) for model-dependent presets and caveats, and [HosoFinetune](finetune.md) for producing a fine-tuned BF16 source before compression.

## CLI example

```bash
uv run --with numpy python tools/HosoCompress/auto_compress.py \
  --model path/to/model-BF16.gguf \
  --out model-hosoquantize-2.6bpw.gguf \
  --target-bpw 2.6 \
  --llama-dir /path/to/llama.cpp \
  --imatrix imatrix.gguf \
  --calibration calibration.txt
```

Key flags: `--target-bpw` / `--target-size` (budget), `--dry-run`
(allocation only, writes `<out>.types.txt`), `--no-sensitivity` (skip the
BF16 weight scan), `--imatrix-sensitivity` (weight scores by imatrix
activation RMS; requires `--imatrix`), `--alloc-search` (estimate each
tensor's quantization error from weights, then minimize predicted total
error under the budget with greedy plus exchange steps; combine with
`--imatrix-sensitivity` to weight by activation RMS), `--target-bpw-range
MIN,MAX` (warn when the allocation lands outside the range; suppress with
`--allow-bpw-outside-range`), `--max-iters` /
`--target-ppl` (PPL-feedback requantize loop). Allocation prints dual PLE
accounting (`total_bpw`, `non_ple_bpw`, `ple_total_bpw`, and
`accessed_ple_bpw`); see [PLE accounting](ple-accounting.md). `--alloc-search` is an
independent implementation of the publicly described OraQuant allocation
idea, not Ora code, and does not include pruning, QAT, or scale tuning.

Allocation presets (model-dependent, measured on the tested models):

- `--speed`: fast-type preset ladders (IQ1_S `ffn_gate_up_exps`, IQ4_NL
  `ffn_down_exps`, IQ2_XS attn, IQ4_XS embed, Q8_0 shared experts on Qwen4;
  requires `--imatrix`). On Inkling-2-Mini the preset output is PPL 8.4072
  (vs Auto 8.7271) at 2.643 bpw, tg 97.6 tok/s @2K (~4% below Auto). On
  Qwen4-35B-A3B the same preset is a speed-oriented tradeoff (PPL ~10.58 vs
  the 4-bit floor 6.80). See [measured results](results.md).
- `--quality-4bit`: strict >= 4-bit floor on all weights (Q4_K/IQ4_NL
  minimum).
- `--asymmetric`: asymmetric MoE preset (attn Q8_0/Q6_K, shexp Q8_0, down
  Q3_K/IQ3_S/IQ4_NL, gate/up Q2_K/IQ2_S/IQ3_XXS).
- `--nemochonk`: NemoChonk quality preset; auto-selected when `ssm_a.weight`
  and `ffn_up_exps.weight` are present, implies `--safeguards`, and keeps
  SSM state/gates, hyper-connections, router and biases/norms F32. See
  [NemoChonk precision](../precision/nemochonk.md).
- `--decouple-ngram`: split `per_layer_token_embd.weight` (PLE n-gram table)
  into a separate GGUF shard.
- `--mtp-draft` / `--mtp-draft-max`: keep the MTP layer at Q4_K and print
  speculative-decoding launch flags.

Evaluation and preprocessing options:

- `--bench-flash-attn on --bench-kv-quant q8_0`: passed only to the eval
  `llama-bench` (GUI: "Bench with flash-attention + q8_0 KV cache").
  Measured on Auto: tg +6.8% @64K, noise @2K/16K.
- `--safeguards`: precision safeguards: router weights stay F32, token
  embeddings BF16, output head Q6_K (passed to `llama-quantize` as
  `--output-tensor-type Q6_K --token-embedding-type BF16`). The type file lists
  longer tensor names first so `per_layer_token_embd.weight` keeps its own
  type instead of matching `token_embd.weight`. GUI: "Precision safeguards"
  toggle.
- `--routing-stats <NPZ>`: weight expert sensitivity by per-layer routing
  counts (`n_l`); prioritizes high-activity expert layers for higher precision
  under the budget. GUI: "Routing stats (.npz)" picker.
- `--ple-quant {IQ4_NL,Q8_0}`: PLE n-gram table granularity. GUI: "PLE
  quantization" selector.
- `--awq`: run `tools/HosoCompress/awq_scale.py` to patch model weights with AWQ
  per-channel scaling before quantization. GUI: "AWQ per-channel scaling"
  toggle + "AWQ alpha" field (default 0.25).
- `--gptq-stats <NPZ>`: run `tools/HosoCompress/gptq_feedback.py` for GPTQ
  column-by-column error-feedback pre-quantization patching using
  `cx_l`/`ch_l`/`hh_l` covariance stats (for Qwen4 checkpoints these are
  produced by `tools/HosoCompress/qwen4_expert_stats_gguf.py`). GUI: "GPTQ stats
  (.npz)" picker.
- `--abliterate-direction <FILE>`: run `tools/HosoNuke/abliterate.py` to
  remove a refusal direction from the BF16 source before allocation and
  quantization. Paired with `--abliterate-layer` (default 16),
  `--abliterate-strength` (default 1.5), and `--abliterate-out` (default
  `<out stem>.abliterated.gguf`). See [HosoNuke](abliteration.md).
- **Optional automatic uncensoring:** `tools/HosoNuke/oathburn_stage.py`
  runs [Oathburn](https://github.com/Oathbreaker-AI/oathburn) on a Hugging Face
  checkpoint to save an abliterated checkpoint (used directly by
  `tools/HosoBuild/convert.py --uncensor oathburn`, or converted to BF16 GGUF
  before this compression pipeline). See [HosoNuke](abliteration.md#optional-automatic-uncensoring-with-oathburn).
- `--skip-bench`: skip the post-quantization `llama-bench` run (useful for
  large models or VRAM-limited hosts).

## Pipeline

1. **Parse** the GGUF header manually (no gguf-py dependency).
2. **Score** per-tensor sensitivity: streaming RMS x (1 + log outlier ratio)
   from BF16 weights, optionally x imatrix activation RMS (mean-normalized).
3. **Abliterate** (optional): when `--abliterate-direction` is set, remove the
   refusal direction from supported writer tensors and `token_embd.weight`
   into the abliterated GGUF before allocation and quantization. See
   [HosoNuke](abliteration.md).
4. **Allocate**: greedy upgrade from each tensor-kind ladder minimum by
   sensitivity-gain-per-byte until the bpw/size budget is met. Norms, gates,
   and small tensors stay F32; sink/conv projections stay BF16.
5. **Quantize** with `llama-quantize --tensor-type-file` (+ `--imatrix`).
6. **Evaluate**: `llama-perplexity` on the first 200 kB of calibration text
   (23 chunks x 2048) and `llama-bench` @2K. Results land in `<out>.log`.

## Other compression tools

- `tools/HosoCompress/awq_scale.py`: AWQ-style per-channel scaling folded through
  RMSNorm weights (exact in exact arithmetic), patched in place into a BF16
  copy before quantize. Consumer sets are model-specific; equivalence
  self-check (`EQUIV_OK`) runs before any write.
- `tools/HosoCompress/gptq_lite.py`: diagonal-Hessian GPTQ-lite prototype
  measurement on `blk.0.attn_q.weight` (gguf-py quantize/dequantize vs
  H-weighted rounding). Gated out of integration: AWQ gain was 0.74%
  (< 1% gate). See [measured results](results.md).
- `tools/HosoCompress/qwen4_expert_stats_gguf.py`: computes expert covariance
  stats for `--gptq-stats` on Qwen4 GGUFs.
- `tools/HosoNuke/abliterate.py`: refusal-direction ablation on a BF16/F16/F32
  GGUF, copying the source byte-for-byte and patching only target tensor
  payloads. See [HosoNuke](abliteration.md).
- `tools/HosoHelper/gguf_io.py`: standalone GGUF reader/writer helpers.
- `tools/HosoCompress/split_ngram.py`: split the PLE n-gram table into a separate
  GGUF shard.
- `tools/HosoTune/mtp_tune.py`, `runtime_tune.py`, `scale_tuning.py`: tuning
  helpers for MTP drafting, runtime flags, and scale search.

## Requirements / notes

- GPU: benches/PPL assume a free GPU (no co-resident inference server);
  imatrix generation must be CPU-only (`-dev none`) on this llama.cpp build.
- Disk: BF16 sources and scaled-BF16 AWQ intermediates are large (tens of GB
  each); reserve room for the output GGUF and pack.
- Measured presets are model-dependent; re-measure PPL and throughput for any
  new model before treating a preset as a quality target.
- Honest gaps (no BFCL/GPQA/AIME/IFEval, no Ora scale tuning, imatrix sample
  size): see [measured results](results.md) "Honest gaps".
