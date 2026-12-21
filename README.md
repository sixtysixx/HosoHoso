<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/hosohoso-lockup-dark.png"><img src="assets/hosohoso-lockup-light.png" alt="HosoHoso" width="460"></picture></p>

**HosoHoso** (short name **Hoso**; 細 / ほそ) is a local compression and inference toolkit for large language models on NVIDIA GPUs (Linux and Windows, x64 and Arm64). It combines a C++/CUDA engine with VRAM, system RAM, and SSD tiers, native `.hosohoso` packs, a GGUF compression pipeline, abliteration and optional Oathburn uncensoring, fine-tuning, a benchmark suite, a GGUF/llama.cpp backend, an OpenAI/Anthropic-compatible Python server, and a Wails3 desktop GUI.

Lineage, attribution, and licences: [credits.md](credits.md). Issues and PRs: [sixtysixx/HosoHoso](https://github.com/sixtysixx/HosoHoso).

<p align="center"><img src="docs/img/frontend.gif" alt="The HosoHoso web UI while a reply streams" width="720"></p>

## Requirements

- **OS/CPU:** Linux x86-64 (AVX2, AVX-512 when present) or Arm64 (NEON); Windows 10 1903+ x64 or Windows 11 Arm64.
- **GPU:** NVIDIA Blackwell by default (`sm_120` x86-64, `sm_121` Arm64). Ada (`sm_89`) needs an explicit build (`-DCMAKE_CUDA_ARCHITECTURES=89` or `build_hoso.cmd`). One compute capability per build; no ROCm/AMD/Intel/Apple/CPU-only main path.
- **Build:** CUDA 13+, CMake 3.24+, Ninja, GCC 13+ (Linux) or Visual Studio 2022+/MSVC 19.44+ (Windows).
- **Python:** 3.12+; `uv` is preferred for running tools.
- **Optional:** llama.cpp build dir with `llama-quantize`, `llama-perplexity`, `llama-bench`, `llama-imatrix` for GGUF compression; FFmpeg 6-9 for video; Go 1.27+, Wails3, Bun/Node for the GUI.
- **Disk/RAM:** enough for the model, intermediates, and output packs; 96 GB+ VRAM or multi-GPU helps most.

## Installation

### From source (Linux)

```sh
git clone https://github.com/sixtysixx/HosoHoso && cd HosoHoso
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHOSOHOSO_MODELS=all   # Blackwell default
cmake --build build
# Ada Lovelace (sm_89):
# cmake -S . -B build-hoso -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHOSOHOSO_MODELS=all && cmake --build build-hoso
pip install -r requirements.txt
```

### From source (Windows)

```bat
build_hoso.cmd              rem configure build-hoso (Ada sm_89; models default to nemochonk;qwen4exp)
build_hoso.cmd build        rem cmake --build build-hoso -j %BUILD_JOBS%
build_hoso.cmd clean        rem remove build-hoso
set HOSOHOSO_MODELS=all     rem build every model before configuring
```

From a Developer command prompt, direct CMake works too:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DHOSOHOSO_MODELS=all
cmake --build build
```

### Model selection, GPU targets, and peers

`-DHOSOHOSO_MODELS` is required: `all`, or a semicolon list from `cmake/models.cmake` (quote lists: `"-DHOSOHOSO_MODELS=qwen4exp;deepseek41"`). Builtin ids: `qwen4exp`, `deepseek41`, `qwen35`, `qwen35moe`, `hy4flash`, `inkling2`, `ernie55`, `gemma4`, `glm5next`, `nemochonk`, `nemotron_h_moe`, `muse_glimmer`. Models left out are not compiled, linked, or registered.

`CMAKE_CUDA_ARCHITECTURES` accepts only `89`, `120`, or `121`. Add older peer cards to a Blackwell build with `-DPEER_HOSO=ON` (sm_89) or `-DPEER_AMPERE=ON` (sm_86); peers hold and compute experts but no model layers. Outputs land in `bin/`: `hosohoso`, `hosohoso-bench`, `hosohoso-probe`, `hosohoso-vision` (`.exe` on Windows).

### From release archives

Releases ship `hosohoso-vX.Y.Z-{linux-x64,linux-arm64}.tar.gz` and `{windows-x64,windows-arm64}.zip` containing `bin/`, `serve/`, `tools/`, `data/`, `docs/`, `requirements.txt`, and licences, but no CUDA libraries or Python environment. Needs driver R580+ (Windows Arm64: R616+), CUDA 13 runtime libs on the library path, glibc 2.38 + `GLIBCXX_3.4.32` on Linux, and Python 3.12+.

```sh
cd hosohoso-vX.Y.Z-linux-x64
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/hosohoso serve --config hosohoso_config.json
```

On Windows: `py -3.12 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`.

### Docker

```sh
docker build -t hosohoso .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/hosohoso:/data" -v "$PWD/models:/models" -p 8080:8080 hosohoso
```

Entrypoint: `bin/hosohoso serve --config /data/hosohoso_config.json --host 0.0.0.0`; extra args follow the image name. Packs live under `/models` and are referenced as `/models/<pack>.hosohoso`.

### Verify the build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DHOSOHOSO_MODELS=all && cmake --build build
ctest --test-dir build -L cpu -j 8 --output-on-failure   # CPU tests; GPU tests need a card
pip install -r requirements-test.txt && python -m unittest discover -s serve/tests -t .
```

## Quick start

Create `hosohoso_config.json` (template: `hosohoso_config.example.json`; the local file is gitignored). Paths are relative to the config file.

```json
{
  "version": 2,
  "server": { "host": "127.0.0.1", "port": 8080 },
  "engine": { "max-context": 262144, "kv": "int8" },
  "models": [
    {
      "model": "models/model.hosohoso",
      "alias": "local-model",
      "gpu": "0",
      "vision": "dynamic",
      "fit-max-tokens": true,
      "temperature": 0.7,
      "top-p": 0.95
    }
  ]
}
```

Use a KV format the model supports (`fp16`, `int8`, `nvfp4`, `q4_0`, `fp8`, `k8v4`, `k8v5`; see [models](docs/models/index.md)). Start the server:

```sh
bin/hosohoso serve --config hosohoso_config.json
bin/hosohoso serve models/model.hosohoso --max-context 262144 --kv int8 --vision dynamic   # no config
```

On Windows, `serve_hoso.cmd` runs `tools/serve_hoso.py` over `hosohoso_config.json` (create it from `hosohoso_config.example.json`; the example serves Qwen4-35B-A3B-NVFP4, 262,144-token context, dynamic vision); `serve_hoso.cmd --hosohoso` is an alias for the same local config, and `serve_hoso.cmd --config FILE` selects another v2 config. `tools/serve_hoso.py --print-command` prints the resolved command. The server listens on the config's address (default `127.0.0.1:8099`); `GET /` is the live stats page. Settings: [configuration](docs/configuration/index.md); multi-model router: [models and the router](docs/configuration/models.md); multi-GPU (`peer`, `split`, `pool`): [GPUs](docs/configuration/gpus.md).

## Usage examples

### OpenAI Chat Completions

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "local-model",
  "messages": [{"role": "user", "content": "Explain how a B-tree differs from an LSM tree."}],
  "max_tokens": 512, "temperature": 0.7 }'
```

Add `"stream": true` for SSE (use `curl -N`). With one model, `model` may be omitted or `null`; with several, it must be the alias or file name. `max_tokens`/`max_completion_tokens` accept `0` or `-1` for the rest of the context. `"return_progress": true` adds `prompt_progress` chunks to a stream.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
reply = client.chat.completions.create(model="local-model",
                                       messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

### Anthropic Messages and Responses

```sh
curl http://127.0.0.1:8080/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model": "local-model", "max_tokens": 256, "messages": [{"role": "user", "content": "Hello"}]}'
curl http://127.0.0.1:8080/v1/responses -H 'Content-Type: application/json' \
  -d '{"model": "local-model", "input": "Hello"}'
```

### Tools, structured output, and logprobs

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "local-model", "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
  "tool_choice": "auto" }'
```

`response_format` supports `json_object` and `json_schema`; tool calls and JSON formats are constrained in the engine (`--grammar on` by default). Custom `grammar` (GBNF) or `grammar_schema` needs `--gbnf-grammar on`. Optional samplers (`tfs`, `typical`, `top_a`, `xtc_*`, `dynatemp_*`, `smoothing_*`) need `--more-samplers on`. Logprobs: `"logprobs": true, "top_logprobs": 5` (0-20) on Chat Completions; Responses uses `include: ["message.output_text.logprobs"]`; Anthropic Messages accepts the same extension. Full reference: [sampling](docs/configuration/sampling.md).

### Documents, images, and video

Messages carry PDF, Office, and text documents on all three APIs:

```sh
curl -s http://127.0.0.1:8080/v1/messages -H 'content-type: application/json' -d @- <<EOF
{"model": "local-model", "max_tokens": 1024, "messages": [{"role": "user", "content": [
  {"type": "document", "title": "paper.pdf",
   "source": {"type": "base64", "media_type": "application/pdf", "data": "$(base64 -w0 paper.pdf)"}},
  {"type": "text", "text": "What does section 3 measure?"}]}]}
EOF
```

Images accept `data:` URLs, `http(s)` URLs, `file:` URLs, or paths; remote requests need `--image-url-host` or `--image-dir`. Enable the vision encoder with `--vision dynamic` (or a GPU number / `cpu`). Video also needs FFmpeg and `--vision`. Details: [documents](docs/configuration/documents.md), [image sources](docs/configuration/image-sources.md), [running](docs/running.md).

### Server control and diagnostics

| Endpoint                                      | Purpose                                                                                  |
| --------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `GET /v1/models`, `/v1/models/{id}`           | Configured/loaded models, context, reasoning efforts                                     |
| `GET /health`, `/v1/status`                   | Load/swap state, startup progress, elastic KV, VRAM controls                             |
| `GET /metrics`, `/slots`                      | Metrics (JSON; Prometheus with `Accept: text/plain` or `?format=prometheus`), slot state |
| `POST /v1/load`                               | Swap/load a model ahead of requests: `{"model": "NAME"}`                                 |
| `POST /v1/answer_now`                         | End a running reply's thinking: `{"request_id": "..."}` or `{"session_id": "..."}`       |
| `POST /sleep`, `/wake`                        | Release/restore GPU state for an external owner (Linux)                                  |
| `POST /v1/vram`                               | Resize the expert cache: `{"reserve_mib": N}` (needs `--vram-elastic`)                   |
| `POST /v1/trim`                               | Give RAM back without reload: `{}`                                                       |
| `POST /v1/trace`                              | Dump the flight recorder to Perfetto JSON (needs `--trace-ring`)                         |
| `POST /tokenize`, `/detokenize`; `GET /props` | Tokenizer helpers and model metadata                                                     |

Set an API key with `--api-key KEY` or `--api-key-file FILE` (CLI only; never in the config); clients send `Authorization: Bearer KEY` or `x-api-key: KEY`. `POST /v1/*` control routes need `Content-Type: application/json`. Session headers (`x-session-id`, `x-claude-code-session-id`, etc.) pin a conversation to its slot: [running](docs/running.md#session-affinity).

### Engine CLI and native packs

```sh
bin/hosohoso --version
bin/hosohoso --help                         # engine flags; --list-flags touches no GPU
bin/hosohoso --gpu-plan --gpu 0,1 --gpu-mode peer
bin/hosohoso generate --model MODEL.hosohoso --tokens "1,2,3" --max-new 16   # token ids, not text
bin/hosohoso-bench --model MODEL.hosohoso                                    # decode + 16K prefill
bin/hosohoso-bench --model MODEL.hosohoso --community --submitter YourName
bin/hosohoso-bench --model MODEL.hosohoso --quality REF.safetensors          # KLD/top-1/PPL suite
bin/hosohoso-probe --model MODEL.hosohoso                                    # measure rates, suggest flags
```

Build, verify, and edit `.hosohoso` packs:

```sh
python3 tools/convert/convert.py --gguf MODEL.gguf --mmproj MMPROJ.gguf --out MODEL.hosohoso --name NAME
python3 tools/convert/convert.py --checkpoint path/to/hf-checkpoint --out MODEL.hosohoso --force
python3 tools/convert/convert.py --verify PACK.hosohoso --gguf MODEL.gguf
python3 tools/convert/convert.py --drafter DIR --into PACK.hosohoso --undo-dir UNDO
python3 tools/convert/nemochonk_pack.py --gguf MODEL.gguf --out MODEL.hosohoso
python3 tools/convert/nemotronh_pack.py --gguf MODEL.gguf --out MODEL.hosohoso --force
```

`convert.py` also supports `--uncensor oathburn`, `--splice`, `--compat-bf16`, `--draft-vocab`, `--mtp-source`, and `--requant-dense-q6k`; see `--help`. Format: [the `.hosohoso` file](docs/model-file.md), [native packs](docs/compression/hosohoso-packs.md).

### Compression pipeline (GGUF)

```sh
uv run --with numpy python tools/hosohoso/compression/auto_compress.py \
  --model path/to/model-BF16.gguf --out model-HosoHoso-2.6bpw.gguf --target-bpw 2.6 \
  --llama-dir /path/to/llama.cpp --imatrix imatrix.gguf --calibration calibration.txt
```

`auto_compress.py` scores per-tensor sensitivity, allocates quantization types, quantizes with llama.cpp, and evaluates with perplexity and `llama-bench`. Presets: `--speed` (needs `--imatrix`), `--quality-4bit`, `--asymmetric`, `--nemochonk` (auto-selected for NemoChonk tensors), `--safeguards`, `--mtp-draft`, `--decouple-ngram`, `--awq`, `--gptq-stats`, `--abliterate-direction`, `--skip-bench`. Use `--dry-run` to inspect allocation first. Full flags and caveats: [compression](docs/compression/compression.md), [measured results](docs/compression/results.md).

### Abliteration and Oathburn uncensoring

```sh
uv run --with numpy python tools/hosohoso/abliteration/abliterate.py \
  --model path/to/model-BF16.gguf --out path/to/model-abliterated.gguf \
  --direction data/abliteration/qwen4_refusal_dirs.npy --layer 16 --strength 1.5
```

Pass `--abliterate-direction`, `--abliterate-layer`, and `--abliterate-strength` to `auto_compress.py` to ablate before quantization. Optional automatic uncensoring with [Oathburn](https://github.com/Oathbreaker-AI/oathburn) (AGPL-3.0, not vendored, invoked only with `--uncensor oathburn`):

```sh
python tools/hosohoso/abliteration/oathburn_stage.py --model path/to/hf-checkpoint \
  --out-dir path/to/uncensored-hf-checkpoint --trials 20 --quantization bnb_4bit
python3 tools/convert/convert.py --checkpoint path/to/hf-checkpoint --uncensor oathburn --out model-uncensored.hosohoso
```

Abliteration removes refusal behavior; you are responsible for the output and licence compliance. Details: [abliteration](docs/compression/abliteration.md).

### Fine-tuning and benchmarks

```sh
python tools/hosohoso/finetune/train_knowledge.py --model path/to/hf-snapshot \
  --train data/train.jsonl --val data/val.jsonl --out out/adapter --export-dir out/merged --max-steps 50
python tools/benchmarks/fetch_benchmarks.py --datasets --limit 5
python tools/benchmarks/make_finetune_data.py --in-dir data/benchmarks/datasets \
  --out-dir data/benchmarks/finetune --benchmarks math500,mmlu_pro,aa_omniscience,global_mmlu_lite
python tools/benchmarks/run_benchmarks.py --base-url http://127.0.0.1:8080/v1 \
  --model local-model --datasets math500,mmlu_pro --limit 5
python scripts/eval_suite.py --bench ifeval --limit 20 --tag smoke --model local-model --base-url http://127.0.0.1:8080
```

`eval_suite.py` also runs `ifbench`, `mmlu_pro`, `arc_agi_2`, `ifeval_jsonl`, and `humaneval`. DistillKit QLoRA and notebook flow: [fine-tuning](docs/compression/finetune.md), `notebooks/`. Benchmark catalog and scoring: [benchmarks](docs/benchmarks/index.md). Community rows: `hosohoso-bench --community --model PACK --submitter YourName`, then `python3 tools/check_benchmarks.py --fix docs/community` and open a PR ([community runs](docs/community.md)).

### Desktop GUI

The Wails3 app in `tools/hosohoso/gui/` drives GGUF compression and `.hosohoso` build/convert/serve/bench workflows. Needs Go 1.27+, Wails3 (`go install github.com/wailsapp/wails/v3/cmd/wails3@latest`), Bun/Node, `uv`, and for native builds Visual Studio 2022+, CUDA, CMake, Ninja.

```sh
cd tools/hosohoso/gui/frontend && bun install
cd .. && wails3 dev                       # development
cd tools/hosohoso/gui && wails3 build     # -> bin/hosohoso.exe
```

Details: [GUI](docs/compression/gui.md).

## Models

| Model                                                  | Context                | Drafter                | Images          | Pack                                                                                                                                 | Precision                                                               |
| ------------------------------------------------------ | ---------------------- | ---------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP                    | yes             | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt)                                                              | [precision](docs/precision/qwen38-flash-next.md)                        |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md)       | 1M                     | DSpark                 | yes             | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md)                               |
| [Qwen3.8-27B](docs/models/qwen38-27b.md)               | 262K                   | DFlash 2               | yes             | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt)                                                                     | [precision](docs/precision/qwen38-27b.md)                               |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)          | 1M                     | DFlash 2, MTP          | yes             | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)                                                                   | [precision](docs/precision/qwen4-35b-a3b.md)                            |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md)       | 262K                   | MTP                    | yes             | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt)                                                                 | [precision](docs/precision/qwen36-35b-a3b.md)                           |
| [Hy4-flash](docs/models/hy4-flash.md)                  | 1M                     | DFly2                  | yes             | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs))          | [precision](docs/precision/hy4-flash.md)                                |
| [Inkling 2 Mini](docs/models/inkling2.md)              | 1M                     | DSpark                 | yes             | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt)                                                                  | [precision](docs/precision/inkling2.md)                                 |
| [ERNIE-5.5-Flash](docs/models/ernie55.md)              | 1M                     | DSpark                 | no              | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt)                                                 | [precision](docs/precision/ernie55.md)                                  |
| [Gemma 4](docs/models/gemma4.md)                       | 262K                   | assistant drafter      | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt)                                                                         | [precision](docs/precision/gemma4.md)                                   |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md)          | the pack's own         | next-n, off by default | no              | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack)                                                                    | [precision](docs/precision/glm-5-3-flash.md#against-the-bf16-reference) |
| [NemoChonk Nano](docs/models/nemochonk.md)             | 1M                     | 3-token MTP built in   | yes (Pixtral)   | [convert from GGUF / HF](docs/models/nemochonk.md#pack)                                                                              | [precision](docs/precision/nemochonk.md)                                |

Every model reads documents, and its drafter is on by default unless the table says otherwise. Nemotron-Labs-Cascade-3 (`nemotron_h_moe`) and Muse-Glimmer 1.5 run through the GGUF/llama.cpp backend and in-process `.hosohoso` bridges; see [models](docs/models/index.md) for all models, context limits, flags, and cards. Video input (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B) needs `--vision` and FFmpeg: [video](docs/running.md#video).

## Tools and scripts map

| Area                    | Path                           | What it does                                                                 |
| ----------------------- | ------------------------------ | ---------------------------------------------------------------------------- |
| Compression             | `tools/hosohoso/compression/`  | GGUF presets, allocation, imatrix, AWQ/GPTQ, PPL/bench                       |
| Abliteration / Oathburn | `tools/hosohoso/abliteration/` | Direction ablation and optional Oathburn stage                               |
| Finetune                | `tools/hosohoso/finetune/`     | Knowledge data, QLoRA training, pipeline                                     |
| Tuning                  | `tools/hosohoso/tuning/`       | Runtime, MTP, and scale tuning helpers                                       |
| GUI                     | `tools/hosohoso/gui/`          | Wails3 desktop app (Go backend + web frontend)                               |
| Benchmarks              | `tools/benchmarks/`            | Adapters, fetcher, runner, matrix, SFT data, DistillKit launcher, Lean facts |
| Convert                 | `tools/convert/`               | `.hosohoso` conversion, verification, checkpoint/pack builders               |
| Quality suite           | `tools/quality_suite/`         | KLD/top-1 scoring, extraction, reference helpers                             |
| Migrations              | `tools/migrations/`            | `.hosohoso` and config v1-to-v2 converters                                   |
| Eval runners            | `scripts/`                     | `eval_suite.py`, `run_benchmarks.py`, `summarize.py`                         |
| Shared helpers          | `tools/hosohoso/common/`       | GGUF I/O and Hugging Face resolution helpers                                 |

## Documentation

- **Compression and tools:** [component index](docs/compression/index.md), [HosoHoso](docs/compression/hosohoso.md), [compression](docs/compression/compression.md), [measured results](docs/compression/results.md), [abliteration](docs/compression/abliteration.md), [fine-tuning](docs/compression/finetune.md), [Qwen4 fine-tune guide](docs/guides/finetune_qwen4_hosohoso.md), [native packs](docs/compression/hosohoso-packs.md), [GUI](docs/compression/gui.md).
- **Benchmarks:** [benchmarks and fine-tuning](docs/benchmarks/index.md), [matrix results](docs/benchmarks/results.md), [results.pdf](docs/benchmarks/results.pdf), [index.pdf](docs/benchmarks/index.pdf).
- **Engine and models:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models](docs/models/index.md), [the `.hosohoso` file](docs/model-file.md), [file format changes](docs/hosohoso-file-changelog.md), [precision](docs/precision/index.md), [quality suite](docs/precision/quality-suite.md), [platforms](docs/platforms.md), [Arm64](docs/arm64.md), [probe](docs/probe.md), [NemoChonk guide](docs/guides/nemochonk.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [serving architecture](docs/architecture/serving.md), [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits and license

HosoHoso is derived from Basalt and Basalt Ada, and includes code from Strata and other projects. Full attribution, contributor lists, model credits, and third-party licences are in [credits.md](credits.md) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

MIT, see [LICENSE](LICENSE).
