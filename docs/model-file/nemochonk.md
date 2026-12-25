# NemoChonk pack

The `.hosohoso` pack (`NemoChonk-Nano-95B-A7B-Preview.hosohoso`) packages Mistral AI's NemoChonk Nano 95B-A7B Preview weights into HosoHoso's container format. The native `nemochonk` adapter runs the pack's embedded GGUF through llama.cpp in-process (`engine/src/models/nemochonk/model.cpp`).

## Overview and architecture

- **Architecture ID:** `nemochonk`
- **Layers:** 40 transformer / hybrid SSM layers
- **Hidden dimension:** 3,072
- **Attention & SSM:** Gated DeltaNet (linear attention) hybrid with sparse MLA/DSA attention layers
- **Routed experts:** 512 routed experts per MoE layer (top-10 active selection) plus 1 shared expert
- **Tokenizer:** `tekken-num3` (~262k vocabulary, `tekken.json`)
- **Chat protocol:** Mistral 5 chat/tool calling protocol with `[THINK]...[/THINK]` reasoning blocks
- **Vision:** Pixtral vision encoder companion `mmproj` artifact. Pass `--mmproj` to the pack builder to embed it as `vision/mmproj`; without `--mmproj` the pack stores `vision: null`.

## Conversion

The pack builder is [`tools/HosoBuild/nemochonk_pack.py`](../../tools/HosoBuild/nemochonk_pack.py), which accepts a NemoChonk GGUF and stores it verbatim:

```sh
python3 tools/HosoBuild/nemochonk_pack.py \
    --gguf models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf \
    --out models/NemoChonk-Nano-95B-A7B-Preview.hosohoso \
    --mmproj mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
    --name "NemoChonk-Nano-95B-A7B-Preview"
```

Convert the official Hugging Face release (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) to a NemoChonk GGUF first with llama.cpp PR #35028 (`convert_hf_to_gguf.py`), then run `nemochonk_pack.py`. `tools/HosoBuild/convert.py` does not implement the `nemochonk` architecture.

## Pack sections

`nemochonk_pack.py` writes these sections:

1. **`meta`**: JSON metadata with:
   - `format` (`"hosohoso"`), `version` (`2`), `name`, `arch` (`"nemochonk"`).
   - `converter` (`{"tool": "tools/HosoBuild/nemochonk_pack.py"}`) and `sources` (source path, size, SHA-256).
   - `gguf_kv`: the source GGUF metadata map (geometry, tokenizer, chat template, sampling keys).
   - `gguf_source`: `{"section": "gguf.source", "size": ...}`.
   - `tensors` and `conversions` (empty for this pass-through pack), `license` (name and text when available).
   - `vision`: `null` without `--mmproj`, or `{"projector": "pixtral", "mmproj": "vision/mmproj", "mmproj_bytes": ..., "source": ...}` with it; `mtp: null`.
2. **`gguf.source`**: the source GGUF file bytes, verbatim. The native session loads this through llama.cpp in-process.
3. **`gguf`**: an empty placeholder section.
4. **`tokenizer/*`**: tokenizer files extracted from the GGUF (Tekken vocabulary, merges, special tokens).
5. **`vision/mmproj`**: the Pixtral projector GGUF, verbatim. Present only when `--mmproj` is passed.

The native adapter uses the GGUF metadata for geometry: 40 layers, embedding length 3,072, 512 routed experts per layer with top-10 active selection plus one shared expert, 1,048,576-token trained context, and the Mistral 5 chat/tool dialect. See the [NemoChonk model](../models/nemochonk.md) and [NemoChonk precision](../precision/nemochonk.md) pages for serving and memory details.
