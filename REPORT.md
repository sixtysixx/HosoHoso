# Inkling-2-Mini Local Ora-Style Calibration & Compression (RTX 4080 SUPER 16 GB)

Status: compression pipeline complete and verified; full evaluation chain running at the
262,144-token target (`scripts/eval_chain.sh`: baseline 256K → IQ4_XS 256K, all four benchmarks
each). The compression run is merged into the Basalt repo root (`configs/`, `scripts/`,
`artifacts/`, `results/`, `data/compression/`); paths below are relative to it unless absolute.
Numbers below are measured on this machine unless marked otherwise.

## Hardware and toolchain

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4080 SUPER, 16,376 MiB, driver 617.42, `sm_89` |
| CPU / RAM | AMD Ryzen 9 7900X (12C/24T), 63.1 GiB |
| Disk | 1.9 TiB free at start |
| CUDA | 13.5 (nvcc 13.5.37), MSVC 19.52 |
| llama.cpp | `ggml-org/llama.cpp` at `9aeaa88`, built `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CCACHE=OFF` |
| Basalt-Ada | `BasaltAda_local_ai`, `bin/basalt.exe` (existing build, `-DBASALT_MODELS=inkling2`) |
| Python | `inkling2mini-lora/.venv` (torch 2.6.0+cu126, transformers 5.27.0, gguf 0.19.0) |

## Source state

`models/hf/Inkling-2-Mini-pi-adapted-abliterated` — 26.4B total / 5.4B active, 24 layers with layers
6–17 looped three times, 128 experts top-8, released as NVFP4 (layers 0–19) and MXFP8 (layers 20–23).
The baseline pack `models/Inkling-2-Mini-pi-adapted-abliterated.basalt` (19,591,697,854 B = 18.25 GiB)
holds the release's expert bits, so it is the reference for both quality and size.

## Pipeline

### 1. Unpack to BF16 GGUF

```
python third_party/llama.cpp/convert_hf_to_gguf.py <hf_dir> --outtype bf16 \
    --outfile artifacts/inkling2-abliterated-bf16.gguf
```

Result: 52,226,510,560 B (48.64 GiB), 704 tensors, 9 min 52 s. Routed experts dequantized from
NVFP4/MXFP8 to BF16.

### 2. Importance matrix — BLOCKED

```
llama-imatrix -m artifacts/inkling2-abliterated-bf16.gguf -f data/calibration.txt \
    -o artifacts/inkling2-abliterated.imatrix -ngl 6 -b 512 -ub 512 --no-ppl
```

Fails in the first chunk:

```
collect_imatrix: inconsistent size for CUDA0 (294912 vs 147456)
```

The two sizes differ by exactly 2×. The looped blocks (layers 6–17 run three times) are visited twice
with a different expert-matrix count, and `collect_imatrix` aborts on the mismatch
(`tools/imatrix/imatrix.cpp:711`). The same failure occurs with `-ngl 0`, so it is not a device-split
artefact; it is an upstream incompatibility with `inkling2_loop`. No imatrix was produced. No patched
or synthetic matrix was substituted.

Calibration corpus that was built for it: `data/calibration.txt`, 568,141 B, 450 rows, 86,410 words,
seed 0, from `data/train.jsonl` (English instruction-following and replay rows).

Contamination check (`scripts/check_data.py`, 13-word shingles): 0 overlapping shingles against
IFEval (541 prompts), IFBench (300), MMLU-Pro first 1000, ARC-AGI-2 (479 prompt fragments).
Terminal-Bench 2.1 has no local prompt set and is recorded `blocked`.

### 3. Quantization

Because the imatrix is unavailable, the candidate is the imatrix-free `IQ4_XS`. `IQ3_XS` was attempted
and is BLOCKED by the same defect: its `IQ3_XXS` tensors refuse to quantize without an imatrix
(`llama_model_quantize: failed to quantize: this quantization requires an imatrix!`, offending tensor
`blk.0.attn_k.weight`).

Basalt's GGUF pack path constrains the type map: dense tensors accept only F32/F16/BF16/Q4_K, and
embedding/head only BF16/Q4_K/Q5_K/Q6_K. The working recipe is therefore a mixed map rather than a
uniform `IQ4_XS` file:

```
llama-quantize --token-embedding-type q6_k --output-tensor-type q6_k \
  --tensor-type ffn_gate_up_exps=iq4_xs --tensor-type ffn_down_exps=iq4_nl \
  --tensor-type .*=q4_k <bf16.gguf> <out.gguf> IQ4_XS 16
```

(llama-quantize parses only a leading `--` block; flags after the positional arguments are ignored,
which produced two rejected attempts before this was found.)

Result: 14,532,556,768 B (13,847.90 MiB, 4.4558 BPW), 0 fallback tensors, 3 min 2 s.

### 4. Pack into `.basalt`

`tools/convert/convert.py --gguf` does not handle Inkling's fused `ffn_gate_up_exps`; the model's
packer is `tools/convert/gguf_inkling2.py`:

```
python tools/convert/gguf_inkling2.py --gguf artifacts/inkling2-abliterated-IQ4_XS.gguf \
    --out artifacts/inkling2-abliterated-IQ4_XS.basalt --name "..."
```

Result: 15,904,891,852 B (14.813 GiB), 9 sections — experts 12.340 GiB, gguf 2.442 GiB, tokenizer and
meta. The pack loads in `basalt.exe serve` and generates.

The DSpark drafter is not in the pack: llama.cpp's `--dspark` export writes no `inkling2_dspark.*`
metadata, which the packer requires (`KeyError: 'inkling2_dspark.block_count'`). Both models are
served with `--spec 0`, so drafting is not a variable in the comparison.

## Artifacts

| Artifact | Bytes | GiB | Notes |
| --- | ---: | ---: | --- |
| baseline `.basalt` | 19,591,697,854 | 18.25 | release NVFP4/MXFP8 expert bits |
| BF16 GGUF | 52,226,510,560 | 48.64 | intermediate; deleted after packing |
| IQ4_XS GGUF | 14,532,556,768 | 13.53 | 4.4558 BPW; deleted after packing |
| DSpark GGUF | 749,373,152 | 0.70 | unattachable; deleted |
| IQ4_XS `.basalt` | 15,904,891,852 | 14.81 | 9 sections |

Compression against the baseline pack: 18.25 → 14.81 GiB, 1.23× smaller (18.8%). This is far from
Ora's published 2.4–2.6 bpw artifacts (7.76–8.45 GB): those need the IQ3/IQ2 families, which require
the imatrix this architecture cannot produce.

## Evaluation

Server: `bin/basalt.exe serve`, `--kv nvfp4 --expert-cache 900 --spec 0 --vram-reserve-mib 512`;
sampler `scripts/sampler_http.py` (temperature 1.0, `reasoning_effort high`, fixed seed).
Context: 262,144 tokens for every benchmark (`configs/serve_*_256k.json`, `kv: nvfp4`).
The 256K target is reachable on this card only with nvfp4 KV, whose compressed-attention layout costs
7,162 MiB for the whole pool (measured on the IQ4_XS pack) — the same pool at 4,096 positions with
`kv: fp8` already cost 6,906 MiB. With the pool paid for, 2,172 of 3,072 experts stay on the card
(4.15 GiB) and the rest in RAM. `--kv-resident` (KV streaming) is not available for Inkling 2 Mini:
the configuration reference lists it for Flash-Next and Qwen3.8-27B only, and the engine rejects it
with `unknown argument`. Decode at 256K measured 38.9–41.4 tok/s against 44.9 tok/s at 4K.

ARC prompts, measured with the model tokenizer: min 1,826, median 6,711, p90 11,949, max 24,656
tokens. A 4,096-token context rejects 95 of the 120 (the first ARC attempt returned HTTP 400 on
them), which is why the target was raised.

VRAM free with everything loaded: 7,567 MiB (baseline), 8,255 MiB (IQ4_XS) at 4K.

Decode throughput observed: 44.4 tok/s (baseline) and 44.9 tok/s (IQ4_XS) on the same flags.

Screen (seed 0, fixed subsets: 100 IFEval / 100 IFBench / 200 MMLU-Pro / 40 ARC-AGI-2):

| Benchmark | IQ4_XS screen | Wilson 95% |
| --- | ---: | --- |
| IFEval (100) | 79/100 (0.790) | 0.700–0.858 |
| IFBench (100) | 42/100 loose (0.420), 38/100 strict | 0.328–0.518 |
| MMLU-Pro (200) | 156/200 (0.780) | 0.718–0.832 |
| ARC-AGI-2 (40×2) | queued at 32K (covered by the full run) | |

MMLU-Pro: all 200 answers parsed to a letter (0 unparsed); the 44 misses spread across every option
letter, so there is no parse bias. IFEval per-constraint accuracy: language 1.00 (5), startend 0.91
(11), change_case 0.88 (17), combination 0.83 (12), punctuation 0.73 (11), detectable_content 0.69
(16), detectable_format 0.64 (28), keywords 0.62 (29), length_constraints 0.62 (24).

One IFEval item returned an empty `content` with the whole answer in the reasoning channel (model
ended its turn inside thinking); it is scored wrong by the plan's extraction rule.

| Benchmark | Baseline | IQ4_XS | Delta |
| --- | ---: | ---: | ---: |
| IFEval (541) | 440/541 (0.813) | pending | |
| IFBench (300) | pending | pending | |
| MMLU-Pro (1000) | pending | pending | |
| ARC-AGI-2 (120×2) | pending | pending | |
| Terminal-Bench 2.1 | blocked | blocked | no local tool-calling endpoint at usable speed |

Smoke checks: IFEval 20-prompt subset on the baseline scored 18/20 (0.90, Wilson 95% 0.699–0.972), so
the extraction and the official checker are wired correctly.

## Verdict

Pending the full runs. The 4-benchmark aggregate is the unweighted mean of IFEval, IFBench, MMLU-Pro
and ARC-AGI-2, labelled "4-benchmark aggregate; TB2.1 blocked".

## Limitations

- This replicates Ora's *principles* (sensitivity-aware mixed precision on a fixed budget, quality
  measured against the source), not OraQuant: no proprietary allocator, no scale tuning, and no
  importance matrix, because the only available implementation cannot run on this architecture.
- The 4-bit experts are quantized post-training from dequantized BF16 values; no compression-aware
  recovery training was run.
- Evaluation runs at 262,144 tokens with nvfp4 KV; the engine's RAM guard had to be lowered from
  8,192 MiB to 2,048 MiB (`ram-reserve-mib`) because an 8 GiB floor aborted requests with HTTP 500
  while the machine held page cache from the 48.64 GiB BF16 intermediate.
