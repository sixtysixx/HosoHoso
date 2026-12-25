# NemoChonk (Mistral 5 Nano / Flash) guide

NemoChonk is Mistral AI's Mistral 5 open-weight family, jointly pretrained with NVIDIA through the Nemotron Coalition. This page covers the preview checkpoints, how to serve them, how to convert and quantize them with llama.cpp and HosoHoso, and what the HosoHoso engine currently supports.

Sources:

- [Mistral 5 collection](https://huggingface.co/collections/mistralai/mistral-5)

- [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)

- [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

- [Mistral5-NemoChonk-Preview vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)

- [llama.cpp PR #35028](https://github.com/ggml-org/llama.cpp/pull/35028) (NemoChonk Nano and Flash support, merged 2026-12-17)

- [AtomicChat NemoChonk Nano GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF)

## Model specifications

| Specification             | NemoChonk Nano 95B-A7B Preview                                                                           | NemoChonk Flash 422B-A24B Preview             |
| ------------------------- | -------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| Total / active parameters | 95.2B / 6.7B (marketing: 95B-A7B)                                                                        | 422.1B / 24.1B (marketing: 422B-A24B)         |
| Architecture              | Mixture-of-experts, 512 routed experts (top-10) + shared expert, GDP linear-attention hybrid, sparse MQA | Same family, wider dimensions and more layers |
| Precision                 | MXFP4 routed experts, MXFP8 trunk                                                                        | MXFP4 routed experts, BF16 trunk              |
| Checkpoint size           | ~58 GiB MXFP4                                                                                            | ~241 GiB MXFP4                                |
| Context window            | 1,048,576 tokens                                                                                         | 1,048,576 tokens                              |
| Modalities                | Text and image in, text out (Pixtral vision encoder)                                                     | Text and image in, text out                   |
| Reasoning effort          | `low`, `high`, `max` (default `high`; Mistral vLLM docs note `low` when omitted)                         | `low`, `high`, `max`                          |
| Tokenizer                 | `n4-v6` (~262k vocabulary, Tekken)                                                                       | `n4-v6` (~262k vocabulary)                    |
| Inference hardware        | 1x H100 / H200 (or 1x Blackwell)                                                                         | 8x H100, 4x H200, 2-4x Blackwell              |
| MTP speculative decoding  | 3-token MTP built in                                                                                     | 3-token MTP built in                          |
| License                   | Mistral 5 Ecosystem Open-Weight License                                                                  | Mistral 5 Ecosystem Open-Weight License       |

Both checkpoints include `params.json`, `tekken.json`, `consolidated.safetensors.index.json`, and sharded `consolidated-*.safetensors`. They do not ship a `config.json`; Mistral's vLLM fork reads `params.json` (harmless "Error parsing config ... model_type" lines appear during startup before the fallback).

## HosoHoso serving: native `.hosohoso` and GGUF backends

HosoHoso supports NemoChonk in two ways:

1. **Native `nemochonk` adapter (`.hosohoso` pack):** the C++/CUDA engine registers `nemochonk` (`engine/src/models/nemochonk/`, `engine/src/models/registry_table.cpp`) and runs the pack's embedded GGUF through llama.cpp in-process (`gguf.source`). Build the pack with `python tools/HosoBuild/nemochonk_pack.py --gguf <GGUF> --out <PACK.hosohoso>` from a NemoChonk GGUF (see [GGUF conversion and llama.cpp](#gguf-conversion-and-llamacpp)).

2. **GGUF backend (`llama-server`):** the Python server can also serve a `.gguf` directly through `server/engine/gguf_model.py` and `server/engine/llama_server.py`, which drives a private `llama-server` over its token-level `/completion` API. The OpenAI and Anthropic APIs, tokenizer, chat template and streaming parser stay HosoHoso's.

To serve the NemoChonk Nano `.hosohoso` pack, use a v2 config with these values (the local `hosohoso_config.json` is gitignored; `hosohoso_config.example.json` is the tracked Qwen4 NVFP4 template):

| Setting          | Value                                                                                        |
| ---------------- | -------------------------------------------------------------------------------------------- |
| Model            | `models/NemoChonk-Nano-HosoHoso-fixed.hosohoso`                                              |
| Alias            | `NemoChonk-Nano-95B-A7B-Preview`                                                             |
| Host / port      | `127.0.0.1:8099`                                                                             |
| Context          | `262144` (`--max-context`; the model is trained for 1,048,576)                               |
| KV cache         | `int8`                                                                                       |
| Reasoning effort | `high` (`low`, `high`, `max`)                                                                |
| Sampling         | `temperature=0.2`, `top_p=0.95`, `min_p=0.05`, `top_k=40`, `repetition_penalty=1.05`         |
| Vision           | off for the native adapter (it does not read images yet); the GGUF backend serves images with `vision: dynamic` and a companion `mmproj-*.gguf`. The pack embeds `vision/mmproj` when built with `--mmproj`. |

Run it directly, or pass the config through the launcher:

```cmd
bin\hosohoso.exe serve --config hosohoso_config.json
serve_hoso.cmd --config hosohoso_config.json
```

`serve_hoso.cmd` defaults to `hosohoso_config.json` (create it from `hosohoso_config.example.json`; the example serves Qwen4-35B-A3B-NVFP4, 262,144-token context, dynamic vision); `--hosohoso` is an alias for the same local config. `tools/serve_hoso.py --print-command` prints the resolved command without starting.

To use the GGUF backend instead, point a model entry in `hosohoso_config.json` at a `.gguf` file (for example
`models/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf`) and make `llama-server` available (`bin/llama/llama-server.exe`

or `bin/llama-server.exe`).

### Full-context llama.cpp patch

llama.cpp PR #35028 (commit `56489a5`) rejects NemoChonk contexts above `indexer_top_k` (2,048) with "sparse attention
is not implemented, use -c 2048 or less". HosoHoso ships a one-hunk patch at
`tools/HosoVerify/patches/llama_nemochonk_full_context.patch` that removes that guard so the full 1,048,576-token context can load.

`bin/llama/` holds the `sm_89` build of `llama-server.exe` and `llama.dll` with the patch applied. Build it with:

```cmd

git clone https://github.com/ggml-org/llama.cpp.git

cd llama.cpp

git fetch origin 56489a569ded577e5420cedb839c47f0b338a17a

git checkout --detach 56489a569ded577e5420cedb839c47f0b338a17a

git apply C:\path\to\tools\HosoVerify\patches\llama_nemochonk_full_context.patch

cmake -S . -B build-hoso -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF

cmake --build build-hoso --target llama-server -j 8

```

Copy `llama-server.exe` and its DLLs to `bin/llama/`. The native NemoChonk CMake target also links a llama.cpp build
(`HOSOHOSO_LLAMA_BUILD`, default `artifacts/llama.cpp/build-hoso`), so point it at a patched build for contexts above
2,048.

This is a **dense-attention fallback**: llama.cpp's NemoChonk graph does not yet use the sparse DSA indexer. The full
1,048,576-token context is allocated and reported by `/v1/models`, and short prompts work at normal speed, but a very
long prompt uses quadratic attention and will be slow. Native sparse attention in HosoHoso (or upstream llama.cpp) is the
next step for long-context throughput.

### Verified

On this machine (RTX 4080 SUPER 16 GB, 64 GB RAM) the GGUF backend loaded the IQ2_XXS model in about 45 s with
`ctx=1048576` and answered `/v1/chat/completions`. HosoHoso's NemoChonk dialect parses the model's `[THINK]...[/THINK]`

reasoning into `reasoning_content`; the answer itself is in `message.content`. Decode speed is about 5 tokens/s on this
hardware. The GGUF is the AtomicChat text-only IQ2_XXS build (28.95 GB, SHA-256 verified against
`NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.sha256`); it does not include vision, MTP, or sparse-attention kernels.

## Serve with Mistral's vLLM fork

Clone and install the [Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) fork. Blackwell users can build from source for SM100 FlashMLA sparse-MQA kernels; Hopper users can use the precompiled wheel path from the model card:

```bash

git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git

cd Mistral5-NemoChonk-Preview

pip install 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14'

VLLM_USE_PRECOMPILED=1 \

VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 \

  pip install -e '.[runai]' --no-build-isolation

```

Serve Nano on one GPU:

```bash

vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview \

  --tokenizer-mode mistral \

  --config-format mistral \

  --load-format mistral \

  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \

  --reasoning-parser mistral \

  --tool-call-parser mistral \

  --enable-auto-tool-choice \

  --max-model-len 1048576

```

Serve Flash with tensor parallelism (`TP=4` on 4x H200 or 4x Blackwell; `TP=8` on 8x H100; `TP=2` on 2x Blackwell):

```bash

vllm serve mistralai/NemoChonk-Flash-422B-A24B-Preview \

  --tokenizer-mode mistral \

  --config-format mistral \

  --load-format runai_streamer \

  --model-loader-extra-config '{"distributed": true}' \

  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \

  --reasoning-parser mistral \

  --tool-call-parser mistral \

  --enable-auto-tool-choice \

  --tensor-parallel-size 4 \

  --max-model-len 1048576

```

If the `[runai]` extra is not installed, replace `--load-format runai_streamer --model-loader-extra-config '{"distributed": true}'` with `--load-format mistral`.

Sampling recommended by Mistral: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`. Lower `top_p` values such as `0.95` increase the chance of endless generations. Set `reasoning_effort` to `low`, `high`, or `max`.

## GGUF conversion and llama.cpp

llama.cpp PR #35028 adds NemoChonk Nano and Flash support, including conversion (`conversion/nemochonk.py`), the Pixtral vision path, DSA, and MTP. Until the PR commit is in your checkout, pin the tested commit:

```bash

git clone https://github.com/ggml-org/llama.cpp.git

cd llama.cpp

git fetch origin refs/pull/35028/head

git checkout --detach 56489a569ded577e5420cedb839c47f0b338a17a

cmake -S . -B build -DGGML_CUDA=ON -DLLAMA_BUILD_UI=OFF

cmake --build build --target llama-server llama-quantize llama-imatrix llama-perplexity llama-bench -j 8

```

Convert the HF checkpoint:

```bash

python convert_hf_to_gguf.py /path/to/NemoChonk-Nano-95B-A7B-Preview \

  --outfile NemoChonk-Nano-BF16.gguf --outtype bf16

```

Notes from the [AtomicChat GGUF build](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF):

- The Nano checkpoint stores BF16 weights alongside `qscale_weight` scales for optional MXFP8 quantization. Their `nemochonk-bf16.patch` drops those scales for BF16 inputs; apply it only if reproducing conversion at the pinned commit.

- Their published GGUF builds are text-only and do not include vision, MTP, or sparse-attention kernels. Upstream PR #35028 also rejects sequences above 2,048 tokens; HosoHoso's `tools/HosoVerify/patches/llama_nemochonk_full_context.patch` removes that guard so a patched llama.cpp build can load the full 1,048,576-token context (dense-attention fallback; see above). Sizes range from IQ1_S (23.91 GB) through Q4_K_M (59.05 GB); MXFP4_MOE is 53.38 GB.

- A 24 GB GPU (for example A10) ran IQ1_S with `-ngl 99 -c 2048 -np 1 -b 128 -ub 128`, peaking at about 22.4 GB. On this machine `bin/llama/llama-server.exe` loaded the IQ2_XXS build with `-c 1048576` using the patch.

Example llama.cpp server launch:

```bash

./build/bin/llama-server -m NemoChonk-Nano-BF16.gguf -c 2048 -np 1 --jinja

```

## HosoHoso quantization for NemoChonk

HosoHoso (`tools/HosoCompress/auto_compress.py`) now recognizes NemoChonk tensor names and has a quality-focused preset, `--nemochonk`, modeled on the precision-preserving post-training approach used for the `abayb` model cards:

- `ssm_a`, `ssm_alpha`, `ssm_beta`, `ssm_conv1d`, `ssm_dt`, `ssm_norm` stay F32

- router (`ffn_gate_inp`), `exp_probs_b.bias`, norms, and hyper-connection `*_mix/*_read/*_write` tensors stay F32

- `ffn_latent_up/down` shared-expert latent projections are `shexp` (Q4_K→Q8_0)

- sparse indexer projections (`indexer.attn_*`, `indexer.proj`) and dense FFN (`ffn_up/down`) use the attention ladder

- embeddings default to Q6_K; `--nemochonk` implies `--safeguards` (BF16 `token_embd`, Q6_K `output`, Q8_0 edge-layer projections)

- routed experts keep the IQ2/Q3/MXFP4/Q4_K ladder; shared experts and attention are Q4_K→Q8_0

```bash

# After converting to a BF16 GGUF with llama.cpp PR #35028

./llama.cpp/build/bin/llama-imatrix -m NemoChonk-Nano-BF16.gguf \

  -f calibration.txt -o NemoChonk-Nano-imatrix.gguf

python tools/HosoCompress/auto_compress.py \

  --model NemoChonk-Nano-BF16.gguf \

  --out NemoChonk-Nano-HosoHoso.gguf \

  --nemochonk --target-bpw 2.6 \

  --imatrix NemoChonk-Nano-imatrix.gguf \

  --imatrix-sensitivity \

  --calibration calibration.txt --target-ppl 7.5 --max-iters 2 \

  --llama-dir llama.cpp/build/bin \

  --dry-run

```

The preset is also auto-selected when the GGUF contains `ssm_a.weight` and `ffn_up_exps.weight`. Check the `--dry-run` tensor allocation first: `small` must be F32, `ffn_latent_*`/`shexp` must not fall back to F32, and routed experts must use IQ2/Q3/MXFP4/Q4_K. For quality validation, compare the compressed GGUF against the BF16 reference with `llama-perplexity` and the benchmark/KLD tooling; do not claim quality from allocation alone. The AtomicChat repo publishes reference IQ1_S, IQ2_XXS/S/M, Q3_K_M, MXFP4_MOE, and Q4_K_M builds for cross-checking. Build a `.hosohoso` pack for the native adapter with `tools/HosoBuild/nemochonk_pack.py --gguf <GGUF> --out <PACK.hosohoso> [--mmproj mmproj.gguf]`; `convert.py` does not implement the `nemochonk` architecture.

## Fine-tuning NemoChonk

Mistral's model cards document inference through their vLLM fork, not fine-tuning. Standard Transformers does not yet ship a NemoChonk implementation, so Arcee DistillKit / PEFT QLoRA cannot load it through the usual `AutoModelForCausalLM` path today. For the Qwen4 fine-tuning workflow with DistillKit and HosoHoso, see [HosoHoso Finetune](../compression/finetune.md). If you fine-tune NemoChonk on Mistral's fork or a future Transformers implementation, keep the same benchmark-derived data pipeline (`tools/HosoBench/benchmarks/`) and export a merged checkpoint before converting to GGUF.

Hardware expectations for NemoChonk fine-tuning are much larger than inference: Nano is a 95B-parameter MXFP4 MoE and Flash is 422B. Kaggle Notebooks and free Colab GPUs are not sufficient; use a multi-GPU Hopper/Blackwell cluster.

## License

Both checkpoints are released under the **Mistral 5 Ecosystem Open-Weight License** (a modified MIT license). Key points from the model card:

- Use, copy, modify, merge, publish, distribute, sublicense, and sell are permitted with attribution.

- If you operate a Model-as-a-Service business or the aggregate revenue of you and your affiliates exceeds 1 billion USD over any consecutive 12 months, you must obtain a separate commercial license from Mistral before using the model or derivatives for any purpose.

- Internal testing, evaluation, and benchmarking that does not make the model available to third parties is exempt from the commercial-license requirement.

- The model is provided "as is" without warranty.

Read the full `LICENSE.md` on each model card before training, redistributing, or serving derivatives.
