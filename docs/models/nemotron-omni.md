# Nemotron-3.5-Bolt-74B-A9B / Super-VL-120B-A12B (`nemotron_h_omni`)

NVIDIA's Nemotron 3.5 Omni family uses the `nemotron_h_omni` Hugging Face model type
(`NemotronH_Omni_Reasoning_V3`): a NemotronH Mamba2 / MoE / attention language trunk paired with a RADIO vision
encoder and a Nemotron Omni projector. The text trunk is converted by llama.cpp as `nemotron_h_moe` (with
`nemotron_h_moe` metadata); the vision encoder is a companion `mmproj` with projector type `nemotron_omni`.

- `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`: 88 layers, hidden 4,096, heterogeneous routed experts per layer
  (240 to 496, top-9), 262,144-token context.
- `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`: 88 layers, hidden 4,096, 512 routed experts (top-22),
  1,048,576-token context.

Both are image/video/text inputs and text output, under NVIDIA's OpenMDW license.

## Serving

### GGUF via the llama.cpp backend

Swaggifier accepts `nemotron_h_moe` and `nemotron_h_omni` GGUF architecture names. The text GGUF is served with the
Nemotron ChatML dialect (`<|im_start|>` / `<|im_end|>`, `<think>...</think>`, Qwen-style
`<tool_call><function=...>` calls), and a companion `mmproj-*.gguf` with projector type `nemotron_omni` is passed
to `llama-server` when vision is enabled:

```sh
bin/swaggifier serve --model models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.gguf \
    --max-context 262144 --kv int8 --vision dynamic
```

The GGUF backend reads `<arch>.context_length`, passes `--jinja`, `-fa on`, `--moe-cache-fit` and the disk prompt
cache, and maps `int8` / `fp8` to `q8_0` K/V cache. The Nemotron tokenizer is mapped to the Tekken pre-tokenizer
when the GGUF's pre-tokenizer name is not one of Swaggifier's own.

### Native `.swaggifier` pack

The text trunk of an Omni model uses the existing `nemotron_h_moe` bridge (the same pack builder as Cascade 3):

```sh
python tools/convert/nemotronh_pack.py \
    --gguf models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.gguf \
    --out models/Nemotron-3.5-Bolt-74B-A9B.swaggifier --force

bin/swaggifier serve --model models/Nemotron-3.5-Bolt-74B-A9B.swaggifier --max-context 262144 --kv int8
```

Build with `-DSWAGGIFIER_MODELS=nemotron_h_moe` (or `all`). The native bridge is text-only: image/video spans return
`NotImplemented`; use the GGUF/llama.cpp path with the `nemotron_omni` mmproj for vision.

The registry entry `Nemotron-3.5-Bolt-74B-A9B` covers the 88-layer / 4,096-wide `nemotron_h_moe` Omni geometry;
the `Super-VL-120B-A12B` shares that layer count and width with a different expert count and context limit.

## Limits

- No published `.swaggifier` pack; no quality/KLD numbers are claimed until a converted pack is measured against the
  BF16 reference.
- No Swaggifier-native CUDA kernels for the Omni Mamba2/MoE layers; the native pack uses the in-process llama.cpp
  bridge.
- Vision is available only through the GGUF/llama.cpp path with a compatible `nemotron_omni` mmproj.
