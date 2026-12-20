# NemoChonk pack

The `.swaggifier` pack (`NemoChonk-Nano-95B-A7B-Preview.swaggifier`) packages Mistral AI's NemoChonk Nano 95B-A7B Preview weights into Swaggifier's unified container format.

## Overview and architecture

- **Architecture ID:** `nemochonk`
- **Layers:** 40 transformer / hybrid SSM layers
- **Hidden dimension:** 3,072
- **Attention & SSM:** Gated DeltaNet (linear attention) hybrid with sparse MLA/DSA attention layers
- **Routed experts:** 512 routed experts per MoE layer (top-10 active selection) plus 1 shared expert
- **Tokenizer:** `tekken-num3` (~262k vocabulary, `tekken.json`)
- **Chat protocol:** Mistral 5 chat/tool calling protocol with `[THINK]...[/THINK]` reasoning blocks
- **Vision:** Pixtral vision encoder companion `mmproj` artifact

## Conversion

Build the pack from the official Hugging Face release (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) or converted GGUF shards:

```sh
# From checkpoint shards and companion mmproj
python3 tools/convert/convert.py \
    --checkpoint /path/to/NemoChonk-Nano-95B-A7B-Preview \
    --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
    --out models/NemoChonk-Nano-95B-A7B-Preview.swaggifier \
    --workers 16
```

Or from a GGUF checkpoint:

```sh
python3 tools/convert/convert.py \
    --gguf models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf \
    --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
    --out models/NemoChonk-Nano-95B-A7B-Preview.swaggifier
```

## Geometry and metadata keys

The pack metadata header stores geometry configuration parsed by `swaggifier::models::nemochonk::make_adapter()`:

| Key | Value | Description |
| --- | ----- | ----------- |
| `general.architecture` | `"nemochonk"` | Architecture identifier |
| `nemochonk.block_count` | `40` | Total layer count |
| `nemochonk.embedding_length` | `3072` | Hidden dimension ($d_{model}$) |
| `nemochonk.expert_count` | `512` | Total routed experts per MoE layer |
| `nemochonk.expert_used_count` | `10` | Active routed experts per token |
| `nemochonk.expert_shared_count` | `1` | Shared expert count |
| `nemochonk.context_length` | `1048576` | Full trained context window (1M tokens) |
| `nemochonk.attention.head_count` | `32` | Attention query heads |
| `nemochonk.attention.head_count_kv` | `8` | Key/value heads |
| `tokenizer.ggml.model` | `"tekken"` | Tekken tokenizer type (`tekken-num3`) |

## Pack sections and tensor layout

A NemoChonk `.swaggifier` pack contains the following sections aligned to 2 MiB boundaries:

1. **`meta` and `tokenizer/*`:**
   - JSON metadata describing model shapes, expert routing parameters, hyper-parameters, and sampling defaults (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`).
   - Tekken tokenizer vocabulary, merges, and special tokens (`[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`, tool call tokens).
2. **`experts` and `experts.layout`:**
   - Contiguous MXFP4 (`type 39`: E2M1 nibbles + UE8M0 block scales, 17 bytes per 32 values) expert weights for all 40 MoE layers.
   - Expert blocks packed in `[w1 (gate) | w3 (up) | w2 (down)]` ordering.
   - `experts.layout` provides an index table specifying layer, tensor type, byte offset, and byte length for every expert blob.
3. **`gguf` (Dense trunk & SSM layers):**
   - Dense linear projections and DeltaNet SSM matrices: `ssm_a`, `ssm_b`, `ssm_dt`, and `ssm_conv1d`.
   - Sparse MLA/DSA projection matrices: compressed latent key/value projections and lightning indexer weights.
   - Shared expert projections (`shared_expert.w1`, `.w2`, `.w3`).
   - Normalization parameters (`attn_norm`, `ffn_norm`) in F32.
   - Embeddings (`token_embd.weight`) and language model output head (`output.weight`).
4. **`mmproj` (Vision projector):**
   - Pixtral visual projector weights embedded directly into the pack or loaded from a companion `mmproj-*.gguf` file. Enabled when `--vision dynamic` is configured.
5. **Speculative drafting:**
   - Built-in 3-token MTP (multi-token prediction) drafter tensors indexed under the `mtp` section.

## Precision and runtime memory

For detailed analysis of quantization formats, KV cache scaling (`int8` vs. `fp16`), and expert residency, see [NemoChonk precision](../precision/nemochonk.md).
