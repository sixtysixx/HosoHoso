# Nemotron-Labs-Cascade-3-30B-A3B

Architecture id `nemotron_h_moe` (Hugging Face `NemotronHForCausalLM`, `model_type: nemotron_h`). A 30B
mixture-of-experts model with about 3B activated parameters: 52 layers made of 23 Mamba2 layers, 23 MoE layers
and 6 attention layers, hidden width 2,688, 128 routed experts with top-6 selection plus one shared expert,
32 query / 2 KV heads, vocabulary 131,072 and a 1,048,576-token context limit. Text only.

The release is [nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
under the [OpenMDW License Agreement, version 1.1](https://openmdw.ai/license/1-1/).

## Serving

### GGUF via the llama.cpp backend

Swaggifier's server can run a NemotronH GGUF through its llama.cpp backend:

```sh
bin/swaggifier serve --model models/Nemotron-Labs-Cascade-3-30B-A3B.gguf --max-context 1048576 --kv int8
```

The GGUF backend accepts `general.architecture` `nemotron_h_moe` (and the dense `nemotron_h`), reads
`nemotron_h_moe.context_length`, and passes `--jinja`, `-fa on`, `--moe-cache-fit` and the disk prompt cache to
`llama-server`. `int8` / `fp8` map to `q8_0` K/V cache; `fp16` keeps F16. The GGUF must carry a GPT-2 byte-level
BPE tokenizer; Swaggifier maps the Nemotron tokenizer to the Tekken pre-tokenizer when the GGUF's pre-tokenizer name is
not one of its own.

The chat template is ChatML (`<|im_start|>` / `<|im_end|>`) with `<think>...</think>` reasoning and
`<tool_call><function=...>` / `<tool_response>` tool blocks. Thinking is on by default; `enable_thinking=false`
turns it off. Earlier assistant reasoning is kept unless `truncate_history_thinking=true` is passed. The server
accepts the standard OpenAI/Anthropic APIs and tool-call loop.

### Native `.swaggifier` pack

The native `nemotron_h_moe` adapter loads the source GGUF through `llama.dll` in-process (the same bridge used by
NemoChonk). Build a self-contained pack from a GGUF:

```sh
python tools/convert/nemotronh_pack.py \
    --gguf models/Nemotron-Labs-Cascade-3-30B-A3B.gguf \
    --out models/Nemotron-Labs-Cascade-3-30B-A3B.swaggifier --force

bin/swaggifier serve --model models/Nemotron-Labs-Cascade-3-30B-A3B.swaggifier --max-context 1048576 --kv int8
```

The pack stores the GGUF verbatim in `gguf.source`, with `meta`, `gguf` and `tokenizer/*` sections for the server
and model registry. The adapter is registered as architecture `nemotron_h_moe`; build it with
`-DSWAGGIFIER_MODELS=nemotron_h_moe` (or `all`). It has one slot, supports text only and reports unimplemented for
image/embedding spans.

## Converting from Hugging Face

The upstream checkpoint is available as safetensors shards. Convert to GGUF with llama.cpp's converter first:

```sh
python artifacts/llama.cpp/convert_hf_to_gguf.py \
    models/Nemotron-Labs-Cascade-3-30B-A3B \
    --outtype bf16 \
    --outfile models/Nemotron-Labs-Cascade-3-30B-A3B.gguf
```

Then build the `.swaggifier` pack with `tools/convert/nemotronh_pack.py` as above. The model is not quantized by
Swaggifier's converter; use llama.cpp's quantizer or Swaggifier on the GGUF.

## Related Nemotron releases

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` uses the same `nemotron_h_moe` architecture and 52-layer /
2,688-wide / 128-expert geometry as Cascade 3, with a 262,144-token configured context. It runs through the same
GGUF backend and `.swaggifier` pack builder; the pack's own `nemotron_h_moe.context_length` limits `--max-context`.
The registry shape identifies both as `Nemotron-Labs-Cascade-3-30B-A3B` because they share one architecture and
geometry; use the model's own metadata for its context limit.

`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` and `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` are Gemma 4 models (35 layers,
1,536 wide and 42 layers, 2,560 wide, dense) and use Swaggifier's `gemma4` architecture.

## Verification and limits

- Registry shape: 52 layers, 2,688 hidden width, 128 routed experts (`nemotron_h_moe` prefix).
- Context: 1,048,576 tokens; `--max-context` cannot exceed the GGUF's metadata.
- No vision projector, no MTP drafter in this integration, and no Swaggifier-native CUDA kernels for the Mamba2/MoE
  layers; the native pack uses the in-process llama.cpp bridge.
- No published `.swaggifier` pack yet; no quality/KLD numbers are claimed until a converted pack is measured against
  the BF16 reference.
