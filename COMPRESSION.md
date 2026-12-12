# Inkling-2-Mini: local Ora-style compression

A local replication of Ora Computing's compression *principles* on
`Inkling-2-Mini-pi-adapted-abliterated` (26.4B total / 5.4B active, 24 layers with 6–17 looped
three times, 128 experts top-8): unpack the release's NVFP4/MXFP8 experts to BF16, quantize
sensitivity-aware, pack into a Basalt `.basalt` file, and measure what the compression cost against
the source on IFEval, IFBench, MMLU-Pro and ARC-AGI-2.

This is not OraQuant: no proprietary allocator, no scale tuning, and **no importance matrix** — the
only available implementation (`llama-imatrix`) cannot run on this architecture (see Blockers).

## Headline

| Artifact | Size | Note |
| --- | ---: | --- |
| baseline `.basalt` (release expert bits) | 18.25 GiB | reference |
| `IQ4_XS` `.basalt` | **14.81 GiB** | 1.23× smaller, 4.4558 bpw, loads and generates |
| `IQ4_XS` `.gguf` | 13.53 GiB | source of the pack; deleted after verification |
| BF16 intermediate `.gguf` | 48.64 GiB | deleted after packing (63.7 GB freed) |

Baseline IFEval at the 262,144-token target: **440/541 = 0.813** (Wilson 95% 0.778–0.844).

## Layout

```
README.md                     this map
REPORT.md                     full report: commands, sizes, evaluation, verdict, limitations
configs/
  ora_compress.yaml           the exact recipe (every command and flag)
  serve_baseline_256k.json    baseline pack, 262144 context, nvfp4 KV
  serve_iq4xs_256k.json       IQ4_XS pack, same
  serve_baseline.json         same packs at 4096 context (faster short-prompt runs)
  serve_iq4xs.json
data/compression/
  calibration.txt             imatrix corpus (568 KB, 0 13-gram overlap with the benchmarks)
  train.jsonl                 source rows for the corpus
  contamination.json          the overlap check's result
  plan.json                   corpus manifest (bytes, rows, words)
scripts/
  build_llamacpp.cmd          llama.cpp with CUDA sm_89 (quantize/imatrix binaries)
  build_calibration.py        build data/calibration.txt
  check_data.py               13-gram contamination assertion
  sampler_http.py             the locked sampler (OpenAI endpoint, temp 1.0, effort high)
  eval_suite.py               the four benchmark runners + official graders
  run_benchmarks.py           runs several benchmarks for one tag
  eval_chain.sh               full run: baseline then IQ4_XS, 256K, server start/stop per phase
  finalize.sh                 folds phase tags, builds the summary + verdict
  summarize.py                Wilson CIs, paired bootstrap deltas, verdict rule
  legacy/                     the earlier 4-bit QLoRA pilot's scripts (kept for provenance)
artifacts/                    packs and intermediates (see Headline)
results/                      one JSON per tag+benchmark, with every prompt and response
logs/                         chain, server and conversion logs
third_party/                  llama.cpp, IFEval/IFBench graders, ARC-AGI-2 data
docs/legacy-lora.md           the prior LoRA pilot's report

Everything above lives at the Basalt repo root (this file is `COMPRESSION.md`); the engine
(`src/`, `serve/`, `bin/basalt.exe`) is the same tree.
```

## Reproduce

```bash
# 1. BF16 unpack (llama.cpp converter, torch venv)
python third_party/llama.cpp/convert_hf_to_gguf.py <hf_dir> --outtype bf16 \
    --outfile artifacts/inkling2-abliterated-bf16.gguf

# 2. quantize with the Basalt-compatible type map (flags BEFORE positionals)
llama-quantize --token-embedding-type q6_k --output-tensor-type q6_k \
  --tensor-type ffn_gate_up_exps=iq4_xs --tensor-type ffn_down_exps=iq4_nl \
  --tensor-type .*=q4_k <bf16.gguf> <out.gguf> IQ4_XS 16

# 3. pack (Inkling GGUF packs use gguf_inkling2.py, not convert.py)
python tools/convert/gguf_inkling2.py --gguf <out.gguf> --out <out.basalt> --name "..."

# 4. evaluate (starts/stops its own server per phase)
bash scripts/eval_chain.sh && bash scripts/finalize.sh
```

## Evaluation setup

- Server: `bin/basalt.exe serve`, `--kv nvfp4 --max-context 262144 --expert-cache 900 --spec 0
  --vram-reserve-mib 512`; the 256K KV pool costs 7,162 MiB with nvfp4 compressed attention.
- Sampler: temperature 1.0, `reasoning_effort high`, fixed seed, one sampler for every model.
- Benchmarks: IFEval (541, official strict checker), IFBench (300, official loose/strict), MMLU-Pro
  (first 1000, single letter), ARC-AGI-2 (120 tasks, 2 attempts, exact grid match).
- Terminal-Bench 2.1: **blocked** — no local tool-calling endpoint at usable speed.

## Blockers

1. `llama-imatrix` aborts on `inkling2_loop`: `inconsistent size for CUDA0 (294912 vs 147456)` — the
   looped blocks are visited twice with different expert-matrix counts. Same failure at `-ngl 0`.
2. Because there is no imatrix, `IQ3_XS` refuses to quantize (`this quantization requires an
   imatrix!`), so the compact candidate does not exist and the compression stays at 1.23×.
3. The DSpark drafter cannot be attached: llama.cpp's `--dspark` export writes no
   `inkling2_dspark.*` metadata, which the packer requires. Both models run `--spec 0`.

## Status

Compression complete and verified. The evaluation chain is running at 262,144 context; results land
in `results/` and the summary is produced by `scripts/finalize.sh`.
