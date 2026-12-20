# NemoChonk-Nano-95B-A7B-Preview

Architecture id `nemochonk`. 40 layers, hidden 3,072, 512 routed experts per layer (10 active, 1 shared), Gated DeltaNet (linear attention) hybrid with sparse MLA/DSA attention layers and Pixtral vision encoder.

This page covers serving NemoChonk under Swaggifier across its two operating modes: GGUF serving via the embedded llama.cpp backend, and the native C++/.swaggifier architecture.

For general background on the NemoChonk family, upstream vLLM serving, and community quantization, see the [NemoChonk guide](../guides/nemochonk.md). For pack specifications, see the [NemoChonk model file](../model-file/nemochonk.md), and for quantization details, see [NemoChonk precision](../precision/nemochonk.md).

## Serving modes

Swaggifier provides two paths for running NemoChonk:

### 1. GGUF serving via llama-server backend

Swaggifier's server supports running GGUF checkpoints directly via an internal `llama-server` process driven over its token-level `/completion` API (`serve/engine/llama_server.py`). The OpenAI/Anthropic APIs, chat formatting, tokenizer, and streaming parser remain Swaggifier's.

The repository default `swaggifier_config.json` is preconfigured for NemoChonk Nano GGUF serving:

```json
{
  "version": 2,
  "server": { "host": "127.0.0.1", "port": 8099 },
  "engine": { "max-context": 1048576, "kv": "int8" },
  "models": [
    {
      "model": "models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf",
      "alias": "NemoChonk-Nano-95B-A7B-Preview",
      "vision": "dynamic",
      "mmproj": "models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf",
      "reasoning-effort": "high",
      "temperature": 1.0,
      "top-p": 1.0,
      "min-p": 0.005
    }
  ]
}
```

Start the server using `serve_ada.cmd` or directly:

```sh
bin/swaggifier serve --config swaggifier_config.json
```

Key runtime parameters:
- `--max-context`: supports full trained 1M context (`1048576`). Requires `tools/patches/llama_nemochonk_full_context.patch` when using custom builds of `llama-server`.
- `--kv`: accepts `int8` (recommended for memory savings over long context) and `fp16`.
- `--vision dynamic`: resolves companion `mmproj` (e.g., `models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`) to enable Pixtral image token processing.

### 2. Native C++/.swaggifier architecture (`nemochonk`)

The native Swaggifier engine registers the `nemochonk` architecture (`swaggifier::models::nemochonk`) in `src/models/registry_table.cpp` with geometry:
- 40 layers
- Hidden dimension 3,072
- 512 routed experts per layer (top-10 active selection) plus 1 shared expert
- Gated DeltaNet state-space recurrence fused with sparse MLA/DSA attention kernels
- Native MXFP4 routed experts execution with 3-tier VRAM/RAM/NVMe expert offload

Serve a converted `.swaggifier` pack directly with the native engine:

```sh
bin/swaggifier serve --model models/NemoChonk-Nano-95B-A7B-Preview.swaggifier --max-context 1048576 --kv int8 --vision dynamic
```

## Pack

Convert from GGUF or official Hugging Face safetensors shards using `tools/convert/convert.py`:

```sh
# Convert from GGUF with companion Pixtral mmproj
python3 tools/convert/convert.py \
    --gguf models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf \
    --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
    --out models/NemoChonk-Nano-95B-A7B-Preview.swaggifier

# Or convert directly from Hugging Face checkpoint shards
python3 tools/convert/convert.py \
    --checkpoint /path/to/NemoChonk-Nano-95B-A7B-Preview \
    --mmproj models/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
    --out models/NemoChonk-Nano-95B-A7B-Preview.swaggifier \
    --workers 16
```

See [NemoChonk model file](../model-file/nemochonk.md) for full section and tensor layout specifications.

## Context handling and memory

NemoChonk is trained for 1,048,576 tokens. Context handling differs by component:
- **Gated DeltaNet SSM:** Maintains fixed-size hidden states across time steps, keeping memory overhead $O(1)$ relative to sequence length for linear attention layers.
- **Sparse MLA/DSA Attention:** Utilizes top-K lightning indexing to bound key-value token evaluations.
- **KV cache:** Setting `--kv int8` saves approximately 50% KV memory compared to `--kv fp16`, enabling long multi-turn contexts to fit within consumer Ada GPUs (e.g. RTX 4080/4090) while routed experts spill cleanly to system RAM.

## Vision integration

NemoChonk uses Mistral's Pixtral vision encoder architecture:
- Enabled with `--vision dynamic`.
- The server loads the companion vision projector (`mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` or embedded `mmproj` pack section).
- High-resolution images are broken into 16x16 patch embeddings and passed directly as dynamic image token sequences to the language trunk.

## Reasoning and chat protocol

- **Chat & tool dialect:** Mistral 5 chat template with structured tool calling.
- **Reasoning tags:** Emits reasoning thought traces wrapped in `[THINK]` and `[/THINK]` tags. The server parses these into `reasoning_content` in OpenAI/Anthropic compatible responses.
- **Reasoning effort:** Configurable via `reasoning_effort` (`low`, `high`, `max`; defaults to `high`).
