# Muse-Glimmer-1.5-30B

Architecture id `muse-glimmer` (Hugging Face `MuseGlimmerForConditionalGeneration`, `model_type: muse_glimmer`).
Meta Superintelligence Labs' 30B dense causal model with a perception encoder: 52 text layers, hidden width
6,656, 32 query / 2 KV heads, head dimension 128, SwiGLU FFN width 19,968, sliding-window 2,048 on 39 layers and
full attention on 13, vocabulary 202,048 and a 1,048,576-token context. Input supports text, image and video;
output is text.

The release is [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
under Apache 2.0.

## Serving

### GGUF via the llama.cpp backend

Swaggifier's server runs a `muse-glimmer` GGUF through its llama.cpp backend:

```sh
bin/swaggifier serve --model models/Muse-Glimmer-1.5-30B.gguf --max-context 1048576 --kv int8
```

The backend reads `muse-glimmer.context_length`, uses `--jinja`, `-fa on`, `--moe-cache-fit` and the disk prompt
cache, and resolves a companion `mmproj-*.gguf` with projector type `muse-glimmer` when vision is enabled. The
Muse tokenizer uses the GPT-4o/o200k pre-tokenizer; Swaggifier maps its GGUF tokenizer to the `inkling2` pre-pattern
when the GGUF's pre-tokenizer name is not one of its own.

The chat template is block-structured: `<|start|>role<|message|>...<|eot|>`, with
`<|start|>assistant to=self<|message|>...<|eom|>` reasoning, `to=user` / `to=commentary` visible text and
`to=tool` ATEM `<atem:function_calls>` tool calls. Reasoning effort accepts `low`, `medium`, `high` and `xhigh`
(default `xhigh`).

### Native `.swaggifier` pack

The native `muse-glimmer` adapter loads the source GGUF through `llama.dll` in-process (the same bridge used by
NemoChonk and NemotronH). Build a self-contained pack:

```sh
python tools/convert/muse_glimmer_pack.py \
    --gguf models/Muse-Glimmer-1.5-30B.gguf \
    --out models/Muse-Glimmer-1.5-30B.swaggifier --force

bin/swaggifier serve --model models/Muse-Glimmer-1.5-30B.swaggifier --max-context 1048576 --kv int8
```

The pack stores the GGUF verbatim in `gguf.source`, with `meta`, `gguf` and `tokenizer/*` sections. Build with
`-DSWAGGIFIER_MODELS=muse_glimmer` (or `all`). The bridge is text-only: image/video spans return `NotImplemented`;
use the GGUF/llama.cpp path with a `muse-glimmer` mmproj for vision.

## Converting from Hugging Face

Convert the safetensors checkpoint to GGUF with llama.cpp's converter, then build the `.swaggifier` pack with
`tools/convert/muse_glimmer_pack.py`:

```sh
python artifacts/llama.cpp/convert_hf_to_gguf.py \
    models/Muse-Glimmer-1.5-30B \
    --outtype bf16 \
    --outfile models/Muse-Glimmer-1.5-30B.gguf
```

## Limits

- No published `.swaggifier` pack; no quality/KLD numbers are claimed until a converted pack is measured against the
  BF16 reference.
- No Swaggifier-native CUDA kernels for the Muse sliding/full attention layers; the native pack uses the in-process
  llama.cpp bridge.
- The native pack path is text-only; GGUF vision depends on llama.cpp's Muse mmproj support.
