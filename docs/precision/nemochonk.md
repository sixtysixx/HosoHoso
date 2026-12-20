# NemoChonk precision

Quantization format characteristics, memory footprint, and numerical behavior for NemoChonk-Nano-95B-A7B-Preview. Model guide: [NemoChonk](../models/nemochonk.md). Pack layout: [NemoChonk pack](../model-file/nemochonk.md). Method: [quality suite](quality-suite.md).

## Summary

- **Architecture:** 40 layers, hidden dimension 3,072, 512 routed experts per layer (top-10 active selection) plus 1 shared expert. Hybrid Gated DeltaNet linear attention with sparse MLA/DSA attention layers.
- **Trunk and expert formats:** Pretrained weights use native Microscaling formats: `MXFP8` trunk projections with `MXFP4` routed experts (`GGML_TYPE_MXFP4 = 39`, 17 bytes per 32 values using UE8M0 block scales and E2M1 nibbles).
- **KV cache:** Supports `--kv int8` (recommended default for long contexts) and `--kv fp16`. At full 1M context (`1,048,576` tokens), `int8` KV reduces memory pressure by half compared to FP16, allowing long-context multi-turn serving on single 16 GB to 24 GB GPUs when routed experts tier to host RAM.
- **Pixtral vision integration:** Vision inputs pass through the companion Pixtral vision encoder (BF16 `mmproj` artifact) into dynamic image tokens.

## Tensor format mapping

| Tensor Group                                                       | Stored Format       | Execution Arithmetic                                        | Notes                                                      |
| ------------------------------------------------------------------ | ------------------- | ----------------------------------------------------------- | ---------------------------------------------------------- |
| Routed experts (40 layers, 512/layer)                              | MXFP4 (`type 39`)   | GPU: `q8_1` MMVQ Tensor-Core; CPU: AVX2/AVX-VNNI `vpdpbusd` | Bit for bit identical to release bits (17 bytes/32 values) |
| Shared experts                                                     | MXFP8 / Q8_0        | F32 accumulation, SiLU activation                           | Active on every token                                      |
| Gated DeltaNet SSM matrices (`ssm_a`, `ssm_b`, `ssm_dt`, `conv1d`) | MXFP8 / FP16        | F32 state space accumulation                                | Fused DeltaNet scan kernel                                 |
| Sparse MLA/DSA attention projections                               | MXFP8 / Q8_0 / BF16 | Tensor-Core GEMM / FP16                                     | Key/value compression and indexer                          |
| `token_embd.weight`, `output.weight`                               | BF16 / Q8_0         | F32 logits                                                  | Embeddings memory-mapped                                   |
| Normalization scales & biases                                      | F32                 | F32                                                         | RMSNorm eps = `1e-6`                                       |
| Router                                                             | BF16 / F32          | F32 softmax, bitonic top-10                                 | Lower expert id tie-breaking                               |
| Pixtral vision projector (`mmproj`)                                | BF16                | FP16 / F32                                                  | Loaded dynamically via `--vision dynamic`                  |

## KV cache options and context scaling

NemoChonk supports context windows up to 1,048,576 tokens. Memory consumption for the attention and SSM states depends on the chosen `--kv` mode:

| Mode        | Bytes / token / layer | Context 32k | Context 262k | Context 1M (1,048,576) | Recommended Usage                              |
| ----------- | --------------------- | ----------- | ------------ | ---------------------- | ---------------------------------------------- |
| `--kv int8` | ~512 B                | ~0.64 GiB   | ~5.2 GiB     | ~21.0 GiB              | Recommended for >= 256k and 16 GB - 24 GB GPUs |
| `--kv fp16` | ~1,024 B              | ~1.28 GiB   | ~10.5 GiB    | ~42.0 GiB              | High-VRAM clusters or short contexts (<= 32k)  |

Gated DeltaNet SSM layers maintain a fixed-size recurrent state independent of sequence length, so the per-token KV growth is driven primarily by the sparse MLA/DSA attention layers.

## Calibration and HosoHoso quantization

HosoHoso (`tools/hosohoso/compression/auto_compress.py`) has a NemoChonk preset (`--nemochonk`, auto-selected when `ssm_a.weight` and `ffn_up_exps.weight` are present). It applies the same precision-preserving principle used by `abayb`'s post-training cards:

- **SSM and router tensors stay high precision:** `ssm_a`, `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_dt`, `ssm_norm`, `ffn_gate_inp`, `exp_probs_b.bias`, norms, and hyper-connection `*_mix/*_read/*_write` tensors remain F32.
- **Shared-expert latent projections:** `ffn_latent_up/down` use the `shexp` ladder (Q4_K→Q8_0).
- **Sparse indexer and dense FFN:** `indexer.attn_*`, `indexer.proj`, and `ffn_up/down` use the attention ladder; `--safeguards` pins edge-layer projections to Q8_0 and `indexer.*` projections to Q8_0.
- **Embeddings and output:** the preset defaults `embed` to Q6_K→Q8_0; `--safeguards` pins `token_embd.weight` to BF16 and `output.weight` to Q6_K.
- **Routed experts:** `ffn_up_exps` / `ffn_down_exps` use the IQ2_XXS→Q2_0→MXFP4→Q4_K ladder; this is the main memory lever.

When re-quantizing or compressing NemoChonk weights using HosoHoso (`tools/hosohoso/compression/auto_compress.py`) or `llama-quantize`:

1. **Importance matrix calibration (`llama-imatrix`):**
   - Use high-quality multi-turn dialogue and reasoning text chunks.
   - Set chunk size to 2,048 tokens or higher to accurately calibrate DeltaNet state scales and sparse attention indexer projections.
   - Pass `--imatrix-sensitivity` to weight the greedy allocator by activation RMS, and `--calibration`/`--target-ppl` with `--max-iters` for the perplexity feedback loop.
2. **Layer-wise quantization budget:**
   - Keep shared experts and SSM projections at higher precision (Q8_0 or MXFP8).
   - Routed experts can be safely preserved in MXFP4 or quantized down to `IQ2_XXS` / `IQ1_S` for aggressive memory savings.
   - Router gate matrices must remain uncompressed in BF16 or FP32; quantizing router weights results in severe routing degradation and perplexity spikes.
3. **Drafting parity:**
   - When running speculative decoding with the built-in 3-token MTP drafter, draft verification uses the verified trunk path; drafter precision does not affect greedy output validity.
