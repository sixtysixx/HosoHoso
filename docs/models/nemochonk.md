# NemoChonk-Nano-95B-A7B-Preview

Architecture id `nemochonk`. 40 layers, hidden 3,072, 512 routed experts per layer (10 active, 1 shared), Gated DeltaNet (linear attention) hybrid with sparse MLA/DSA attention layers and Pixtral vision encoder.

This page covers serving NemoChonk under HosoHoso across its two operating modes: GGUF serving via the llama.cpp backend, and the native `.hosohoso` adapter. For general background on the NemoChonk family, upstream vLLM serving, and community quantization, see the [NemoChonk guide](../guides/nemochonk.md). For pack specifications, see the [NemoChonk model file](../model-file/nemochonk.md), and for quantization details, see [NemoChonk precision](../precision/nemochonk.md).

## Serving modes

HosoHoso provides two paths for running NemoChonk:

### 1. Native `.hosohoso` adapter

The native `nemochonk` architecture (`hosohoso::models::nemochonk` in `engine/src/models/nemochonk/` and `engine/src/models/registry_table.cpp`) loads a `.hosohoso` pack and runs its embedded GGUF through llama.cpp in-process (`gguf.source`). The Python server, tokenizer, chat template, and streaming parser remain HosoHoso's; no separate `llama-server` process is started.

The NemoChonk Nano `.hosohoso` pack uses this v2 config (the local `hosohoso_config.json` is gitignored; `hosohoso_config.example.json` is the tracked Qwen4 NVFP4 template):

```json
{
  "version": 2,

  "server": { "host": "127.0.0.1", "port": 8099 },

  "engine": { "max-context": 262144, "kv": "int8" },

  "models": [
    {
      "model": "models/NemoChonk-Nano-HosoHoso-fixed.hosohoso",

      "alias": "NemoChonk-Nano-95B-A7B-Preview",

      "vision": "off",

      "reasoning-effort": "high",

      "temperature": 0.2,

      "top-p": 0.95,

      "min-p": 0.05,

      "top-k": 40,

      "repetition-penalty": 1.05,

      "fit-max-tokens": true
    }
  ]
}
```

Start the server directly, or pass the config through the launcher:

```sh
bin/hosohoso serve --config hosohoso_config.json
serve_hoso.cmd --config hosohoso_config.json
```

Key runtime parameters:

- `--max-context`: the model is trained for 1,048,576 tokens; the local config uses 262,144. Contexts above 2,048 with the current llama.cpp NemoChonk graph require `tools/HosoVerify/patches/llama_nemochonk_full_context.patch` (dense-attention fallback; see [NemoChonk guide](../guides/nemochonk.md#full-context-llamacpp-patch)).

- `--kv`: accepts `int8` (recommended for memory savings over long context) and `fp16`.

- `--vision dynamic`: enables the Pixtral image path when a compatible projector is available. The native `.hosohoso` adapter does not yet read images; use the GGUF backend with a companion `mmproj-*.gguf` for vision.

### 2. GGUF serving via `llama-server` backend

The Python server can also serve a NemoChonk `.gguf` directly through `server/engine/gguf_model.py` and `server/engine/llama_server.py`, which drives a private `llama-server` over its token-level `/completion` API. Set a model entry to a GGUF path (for example `models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf`) and make `llama-server` available under `bin/llama/llama-server.exe` or `bin/llama-server.exe`.

## Pack

Build a `.hosohoso` pack from a NemoChonk GGUF (for example, converted from the Hugging Face checkpoint with llama.cpp PR #35028):

```sh

python3 tools/HosoBuild/nemochonk_pack.py \

    --gguf models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf \

    --out models/NemoChonk-Nano-95B-A7B-Preview.hosohoso \

    --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \

    --name "NemoChonk-Nano-95B-A7B-Preview"
```

Pass `--mmproj` to embed the Pixtral projector as the `vision/mmproj` section. Serve the companion GGUF with `--vision dynamic` (or a generated `hosohoso_nemochonk_config.json`) to use images now.

`tools/HosoBuild/convert.py` does not implement the `nemochonk` architecture. See [NemoChonk model file](../model-file/nemochonk.md) for the pack layout.

## Context handling and memory

NemoChonk is trained for 1,048,576 tokens. Context handling differs by component:

- **Gated DeltaNet SSM:** Maintains fixed-size hidden states across time steps, keeping memory overhead $O(1)$ relative to sequence length for linear attention layers.

- **Sparse MLA/DSA Attention:** Utilizes top-K lightning indexing to bound key-value token evaluations.

- **KV cache:** Setting `--kv int8` saves approximately 50% KV memory compared to `--kv fp16`, enabling long multi-turn contexts to fit within consumer GPUs while routed experts spill cleanly to system RAM.

## Vision integration

NemoChonk uses Mistral's Pixtral vision encoder architecture:

- Enabled with `--vision dynamic` where a compatible projector is available.

- The GGUF backend loads a companion `mmproj-*.gguf` projector beside the model. The native `.hosohoso` adapter does not read images yet, even when the pack embeds `vision/mmproj`.

- High-resolution images are broken into 16x16 patch embeddings and passed as dynamic image token sequences to the language trunk.

## Reasoning and chat protocol

- **Chat & tool dialect:** Mistral 5 chat template with structured tool calling.

- **Reasoning tags:** Emits reasoning thought traces wrapped in `[THINK]` and `[/THINK]` tags. The server parses these into `reasoning_content` in OpenAI/Anthropic compatible responses.

- **Reasoning effort:** Configurable via `reasoning_effort` (`low`, `high`, `max`; defaults to `high`).
