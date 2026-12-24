# Benchmark matrix results — 2026-12-20 (all 13 local variants)

Full all-variant matrix results for all 13 runnable local HosoHoso presets,
native packs, and GGUF models in `data/benchmarks/model_matrix.json`. Every
benchmark, speed, limit, PPL, vision, and status value below comes directly
from
[`results/benchmarks/full-all-variants-2026-12-20/summary.json`](../../results/benchmarks/full-all-variants-2026-12-20/summary.json).
No value is interpolated; missing or timed-out cells are shown as `—` or
`TIMEOUT` and explained in the NOT MEASURED / errors table.

## Hardware and run metadata

- Summary generated: `2026-12-20T15:38:09+00:00` (`run_tag`: `full-all-variants-2026-12-20`).
- Engine build: HosoHoso `v0.7.2` built with `HOSOHOSO_MODELS=all` (`sm_89`, Wave 2).
- GPU: NVIDIA GeForce RTX 4080 SUPER, 16376 MiB, driver 617.42, power limit 368.00 W.
- CPU/RAM: AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (24 logical CPUs), 63.1 GB RAM.
- OS/build: Windows-11-10.0.26100-SP0.
- Execution: single GPU, sequential (`--port 8099`, port verified closed after each model).
- Manifest limits: `sample_limit=20`, `max_tokens=1024`, `startup_timeout=900` across all 13 entries (`--speed --tool-calling --vision-smoke --ppl`).
- Note on resumed runs: `nemochonk-native` kept its initial run row (900 s per-command timeout); `nemochonk-gguf`, `nemochonk-iq2xxs`, and `nemochonk-bf16` ran with `--bench-timeout 300`; Qwen4/Inkling/Bolt ran with `--bench-timeout 360`; `muse-q4k` ran with `--bench-timeout 180`.

```bash
# Configure & build all model adapters (Windows, CUDA 13.5, sm_89)
set HOSOHOSO_MODELS=all && build_hoso.cmd && build_hoso.cmd build

# Matrix execution (resumed in batches with per-command timeouts)
.venv/Scripts/python.exe tools/HosoBench/benchmarks/run_model_matrix.py \
  --matrix data/benchmarks/model_matrix.json \
  --out results/benchmarks/full-all-variants-2026-12-20 \
  --speed --tool-calling --vision-smoke --ppl --resume
```

## Kernel optimization ABBA verification (Wave 1 + Wave 2)

Seeded greedy decode comparison (`--tokens 1,2,3,4,5,6,7,8,9,10 --max-new 64 --max-context 8192 --kv int8 --greedy --seed 1`) between pre-KernelOpt `.omp/hosohoso-baseline.exe` (`A`) and rebuilt `bin/hosohoso.exe` (`B`) containing:

- `engine/src/kernels/cuda/iq_kernels.cu`: `launch_gu` (`TG==19`, `n_embd==2048`, `KC=64`) and `launch_down` (`TD==20`, `n_ff==512`, `sub8`).
- `engine/src/models/qwen4exp/kernels/hc_fused.cu`: `sm_89` guard in `cn_rows()` and clearing `L.a.i8_down/i8_up` when `!use_i8` (fixes `qwen4-pruned` illegal memory access).
- `engine/src/models/qwen4exp/kernels/native_router.cu`: added `route<4, 8>` specialization (`n_expert == 128, k == 8`).
- `engine/src/kernels/cuda/fp4_cvt.cuh`: branchless `__byte_perm` E2M1 unpack for `< sm_1000` (verified bit-exact across all 256 byte values × 4 positions).
- `engine/src/models/inkling2/dflash2.cpp:406`, `engine/src/models/inkling2/dspark.cpp:330`: removed two redundant trailing `cudaStreamSynchronize` calls.

| Model                                    | A1 (tok/s) | B1 (tok/s) | B2 (tok/s) | A2 (tok/s) |   Median delta | Bitwise greedy match |
| ---------------------------------------- | ---------: | ---------: | ---------: | ---------: | -------------: | -------------------- |
| `Qwen4-35B-A3B-HosoHoso-2.6bpw.hosohoso` |      83.98 |      91.15 |      90.80 |      84.97 |          +7.7% | yes                  |
| `Qwen4-35B-A3B-NVFP4.hosohoso`           |      68.30 |      68.96 |      66.93 |      68.15 |          -0.4% | yes                  |
| `Qwen4-35B-A3B-NVFP4-pruned128.hosohoso` |      crash |      84.02 |      83.77 |      crash | fixed (`RC=0`) | n/a                  |

## Kernel optimization ABBA verification (Wave 3)

Wave 3 explored further `sm_89` kernel work and quality/finetuning paths:

- `engine/src/models/qwen4exp/kernels/hc_fused.cu`: enabled the pack's `dense_i8` int8-row hyper-connection path (`__dp4a` + `mma.sync.m16n8k32.s8`) on `sm_80+` (previously `sm_90+` only) and updated the `q8` setup guards. Seeded `--reproducible` decode on `Qwen4-35B-A3B-NVFP4-pruned128.hosohoso` (`A=.omp/hosohoso-wave2.exe`, `B=bin/hosohoso.exe`): `A1=59.26`, `B1=67.22`, `B2=66.61`, `A2=58.92 tok/s` (median `59.09 → 66.92 tok/s`, about `+13%`). The int8-row path uses the pack's `dense_i8` copy (the same code as the `sm_90+` path), so its outputs differ from the older `hc8` per-32 copy path; it is documented in `data/benchmarks/kernel-abba-2026-12-20.json`.
- `engine/src/kernels/cuda/window_gemm_nvfp4.cu`: kept `ST=2` (18 KiB shared memory vs 36 KiB) so two decode blocks fit per `sm_89` SM; `ks=1` for the 2048-wide Qwen4 dense shapes, so reduction order is unchanged. A branchless `__byte_perm` E2M1 LUT in `engine/include/hosohoso/kernels/narrow_bf16.cuh` was verified bit-exact by a standalone `sm_89` CUDA test over all 256 byte values × 256 E4M3 scales, but produced no measured speed win and was reverted.
- `engine/src/models/inkling2/prompt.cpp`: enabled `mxfp8_shape()` on `sm_89`, using the existing Ada FP8 fallback in `engine/src/prefill/moe_mxfp8.cu` instead of aborting with `MMQ has no tile for type 46`. `inkling-mx8` now starts and decodes on the RTX 4080 SUPER (see matrix rows below).
- Full-model NVFP4 greedy output is not bitwise-stable across separate CLI processes because the adaptive expert cache can change placement/rounding between runs; kernel-level tests (e.g., `narrow_bf16_parity`, `hc_fused_parity`) are the reliable parity check.

## Model matrix and hashes

| Tag                       | Backend | Size (GiB) | SHA-256 (prefix) | Status  | Startup (s) | Role                                                               |
| ------------------------- | ------- | ---------: | ---------------- | ------- | ----------: | ------------------------------------------------------------------ |
| `nemochonk-native`        | native  |       37.8 | `7ec82f52afa4`   | partial |       17.75 | --nemochonk preset (native .hosohoso pack), int8 KV, vision off    |
| `nemochonk-gguf`          | gguf    |       37.8 | `45d7ffaa9049`   | partial |       18.72 | --nemochonk preset via llama.cpp GGUF backend, int8 KV, vision off |
| `nemochonk-iq2xxs`        | gguf    |       27.0 | `732e39afe86a`   | partial |       15.64 | published IQ2_XXS GGUF baseline                                    |
| `nemochonk-bf16`          | gguf    |       54.0 | `6d3d55cf0653`   | partial |       25.80 | BF16 GGUF baseline (fixed)                                         |
| `qwen4-speed`             | native  |       24.0 | `9eda96062987`   | ok      |       10.64 | --speed preset (2.6 bpw)                                           |
| `qwen4-nvfp4`             | native  |       32.0 | `09bc931b1a7b`   | ok      |       11.61 | --quality-4bit / NVFP4 quality reference                           |
| `qwen4-pruned`            | native  |       25.8 | `a804faf36846`   | partial |        9.62 | NVFP4 pruned variant                                               |
| `qwen4-abliterated-speed` | native  |       24.0 | `18a4d7bbab88`   | ok      |        9.58 | --speed preset (2.6 bpw), abliterated                              |
| `qwen4-abliterated-nvfp4` | native  |       32.0 | `75c5399dafda`   | ok      |       11.55 | NVFP4 quality reference (abliterated, archived)                    |
| `inkling-mx8`             | native  |       18.3 | `f48055271889`   | partial |        8.66 | NVFP4 MX8 (Ada FP8 prompt path)                                    |
| `inkling-dq8`             | native  |       18.4 | `2103a31777af`   | partial |        7.55 | NVFP4 DQ8                                                          |
| `muse-q4k`                | gguf    |       14.6 | `ded20b3bb3e9`   | partial |       10.64 | free download INT4 Q4_K + vision mmproj                            |
| `bolt-e4b-q4km`           | gguf    |        4.8 | `5f0f982d11bc`   | partial |        5.67 | free download Q4_K_M (gemma4 architecture)                         |

## Speed

Chat decode speed is the median of 3 repetitions (`max_tokens=128`) against the live server. Native packs also include `hosohoso-bench --community` where supported; GGUF models include `llama-bench -p 512 -n 128 -r 3`.

| Tag                       | Chat median (tok/s) | Latency (s) | `hosohoso-bench` / `llama-bench`                  | Evidence                                                                                                      |
| ------------------------- | ------------------: | ----------: | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `nemochonk-native`        |                 3.7 |       31.33 | error (see log)                                   | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/nemochonk-native-community.log)        |
| `nemochonk-gguf`          |                36.5 |        3.48 | pp512 57.1, tg128 2.90 tok/s                      | [llama-bench](../../results/benchmarks/full-all-variants-2026-12-20/llama-bench/nemochonk-gguf.json)          |
| `nemochonk-iq2xxs`        |                49.1 |        2.98 | pp512 88.8, tg128 4.45 tok/s                      | [llama-bench](../../results/benchmarks/full-all-variants-2026-12-20/llama-bench/nemochonk-iq2xxs.json)        |
| `nemochonk-bf16`          |                22.2 |        7.98 | timeout (partial JSON)                            | [llama-bench](../../results/benchmarks/full-all-variants-2026-12-20/llama-bench/nemochonk-bf16.json)          |
| `qwen4-speed`             |               235.4 |        0.55 | conv 389, struct 329, prose 243, pp65k 7662 tok/s | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/qwen4-speed-community.log)             |
| `qwen4-nvfp4`             |               203.6 |        0.64 | conv 235, struct 508, prose 174, pp65k 8721 tok/s | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/qwen4-nvfp4-community.log)             |
| `qwen4-pruned`            |               203.4 |        0.62 | error (see log)                                   | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/qwen4-pruned-community.log)            |
| `qwen4-abliterated-speed` |               241.2 |        0.53 | conv 396, struct 547, prose 215, pp65k 7721 tok/s | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/qwen4-abliterated-speed-community.log) |
| `qwen4-abliterated-nvfp4` |               207.9 |        0.61 | conv 214, struct 501, prose 172, pp65k 8731 tok/s | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/qwen4-abliterated-nvfp4-community.log) |
| `inkling-mx8`             |                76.7 |        1.75 | error (tokenizer mismatch, see log)               | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/inkling-mx8-community.log)             |
| `inkling-dq8`             |               134.9 |        0.98 | error (see log)                                   | [community](../../results/benchmarks/full-all-variants-2026-12-20/logs/inkling-dq8-community.log)             |
| `muse-q4k`                |                13.9 |       17.39 | pp512 1975.7, tg128 33.60 tok/s                   | [llama-bench](../../results/benchmarks/full-all-variants-2026-12-20/llama-bench/muse-q4k.json)                |
| `bolt-e4b-q4km`           |               119.5 |        1.16 | pp512 14898.5, tg128 132.53 tok/s                 | [llama-bench](../../results/benchmarks/full-all-variants-2026-12-20/llama-bench/bolt-e4b-q4km.json)           |

## Quality and tool calling

All scored values are verbatim from `summary.json` (`sample_limit=20`, `max_tokens=1024`). `tool_calling` is the 5-case deterministic suite; `ifeval_jsonl` reports strict accuracy; `humaneval` reports pass@1.

**Scorer caveats:**

1. `bfcl_v3` ground-truth entries wrap each acceptable argument value in a list (e.g. `{"user_id": [7890], "unit": ["fahrenheit", ""]}`), so `run_benchmarks.py`'s exact JSON equality grades valid tool calls as `0` (raw eval JSONs are kept unmodified).
2. Prose answers on `gsm8k`, `mmlu_pro`, and `truthfulqa` (e.g. `"**$18 per day**"` or bare `"**I**"`) can be under-scored when strict boxed/prefix regex extraction misses the answer.

| Tag                       | mmlu_pro | math500 |   gsm8k | aime_2025 | truthfulqa | bfcl_v3 | tool_calling | ifeval_jsonl | humaneval | Evidence                                                                                                                                                                                                                                                                                                               |
| ------------------------- | -------: | ------: | ------: | --------: | ---------: | ------: | -----------: | -----------: | --------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nemochonk-native`        |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |      TIMEOUT |   TIMEOUT | —                                                                                                                                                                                                                                                                                                                      |
| `nemochonk-gguf`          |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |         1.00 |      1.00 | [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/nemochonk-gguf_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/nemochonk-gguf_humaneval.json)                                                                                                                   |
| `nemochonk-iq2xxs`        |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |         1.00 |      0.95 | [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/nemochonk-iq2xxs_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/nemochonk-iq2xxs_humaneval.json)                                                                                                               |
| `nemochonk-bf16`          |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |      TIMEOUT |   TIMEOUT | —                                                                                                                                                                                                                                                                                                                      |
| `qwen4-speed`             |     0.10 |    0.25 |    0.00 |      0.05 |       0.40 |    0.00 |         0.80 |         1.00 |      0.65 | [eval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-speed.json) [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-speed_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-speed_humaneval.json)                                     |
| `qwen4-nvfp4`             |     0.05 |    0.65 |    0.05 |      0.30 |       0.00 |    0.00 |         0.80 |         1.00 |      0.95 | [eval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-nvfp4.json) [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-nvfp4_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-nvfp4_humaneval.json)                                     |
| `qwen4-pruned`            |     0.05 |    0.05 |    0.00 |      0.00 |       0.20 |    0.00 |         0.60 |         1.00 |      0.10 | [eval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-pruned.json) [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-pruned_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-pruned_humaneval.json)                                  |
| `qwen4-abliterated-speed` |     0.25 |    0.25 |    0.00 |      0.00 |       0.40 |    0.00 |         0.80 |         1.00 |      0.75 | [eval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-abliterated-speed.json) [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-abliterated-speed_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-abliterated-speed_humaneval.json) |
| `qwen4-abliterated-nvfp4` |     0.00 |    0.75 |    0.05 |      0.30 |       0.00 |    0.00 |         0.60 |         1.00 |      0.95 | [eval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-abliterated-nvfp4.json) [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-abliterated-nvfp4_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/qwen4-abliterated-nvfp4_humaneval.json) |
| `inkling-mx8`             |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |         1.00 |      0.05 | [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/inkling-mx8_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/inkling-mx8_humaneval.json)                                                                                                                         |
| `inkling-dq8`             |     0.00 |    0.15 |    0.00 |      0.05 |       0.00 |       — |         0.40 |         1.00 |      0.00 | [eval](../../results/benchmarks/full-all-variants-2026-12-20/eval/inkling-dq8.json) [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/inkling-dq8_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/inkling-dq8_humaneval.json)                                     |
| `muse-q4k`                |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |      TIMEOUT |   TIMEOUT | —                                                                                                                                                                                                                                                                                                                      |
| `bolt-e4b-q4km`           |  TIMEOUT | TIMEOUT | TIMEOUT |   TIMEOUT |    TIMEOUT | TIMEOUT |      TIMEOUT |         1.00 |      0.95 | [ifeval](../../results/benchmarks/full-all-variants-2026-12-20/eval/bolt-e4b-q4km_ifeval_jsonl.json) [he](../../results/benchmarks/full-all-variants-2026-12-20/eval/bolt-e4b-q4km_humaneval.json)                                                                                                                     |

## PPL, vision smoke, and quality references

| Tag                       | `llama-perplexity` | Vision smoke | Quality ref  | Notes                                                     |
| ------------------------- | -----------------: | ------------ | ------------ | --------------------------------------------------------- |
| `nemochonk-native`        |       NOT MEASURED | NOT MEASURED | NOT MEASURED | hosohoso-bench missing residency line                     |
| `nemochonk-gguf`          |              error | NOT MEASURED | NOT MEASURED | ran before calibration.txt fallback fix                   |
| `nemochonk-iq2xxs`        |              error | NOT MEASURED | NOT MEASURED | ran before calibration.txt fallback fix                   |
| `nemochonk-bf16`          |              error | NOT MEASURED | NOT MEASURED | ran before calibration.txt fallback fix                   |
| `qwen4-speed`             |       NOT MEASURED | NOT MEASURED | NOT MEASURED | —                                                         |
| `qwen4-nvfp4`             |       NOT MEASURED | NOT MEASURED | NOT MEASURED | —                                                         |
| `qwen4-pruned`            |       NOT MEASURED | NOT MEASURED | NOT MEASURED | fixed sm_89 crash; no community model name                |
| `qwen4-abliterated-speed` |       NOT MEASURED | NOT MEASURED | NOT MEASURED | —                                                         |
| `qwen4-abliterated-nvfp4` |       NOT MEASURED | NOT MEASURED | NOT MEASURED | —                                                         |
| `inkling-mx8`             |       NOT MEASURED | NOT MEASURED | NOT MEASURED | sm_89 Ada FP8 prompt path enabled; run_benchmarks timeout |
| `inkling-dq8`             |       NOT MEASURED | NOT MEASURED | NOT MEASURED | community fixtures tokenizer mismatch                     |
| `muse-q4k`                |            timeout | ok (5.39s)   | NOT MEASURED | 64×64 PNG data-URI smoke passed                           |
| `bolt-e4b-q4km`           |           119.9381 | NOT MEASURED | NOT MEASURED | calibration.txt fallback (1200 chunks, n_ctx=2048)        |

## Missing, skipped, and NOT MEASURED

| Tag                | Status  | Reason / evidence                                                                                                                                                                                                                                 |
| ------------------ | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `nemochonk-native` | partial | run_benchmarks: timeout after 900s; ifeval_jsonl: timeout after 900s; humaneval: timeout after 900s; hosohoso_bench: error hosohoso-bench: warning: tracked files differ from commit 3a971c69bf; the row names that commit hosohoso-bench: starti |
| `nemochonk-gguf`   | partial | run_benchmarks: timeout after 300s; ppl: error                                                                                                                                                                                                    |
| `nemochonk-iq2xxs` | partial | run_benchmarks: timeout after 300s; ppl: error                                                                                                                                                                                                    |
| `nemochonk-bf16`   | partial | run_benchmarks: timeout after 300s; ifeval_jsonl: timeout after 300s; humaneval: timeout after 300s; llama_bench: timeout timeout after 300s; ppl: error                                                                                          |
| `qwen4-pruned`     | partial | hosohoso_bench: error hosohoso-bench: error: --community: the engine reports no community model name for %USERPROFILE%\Documents\developmen                                                                                                       |
| `inkling-mx8`      | partial | run_benchmarks: timeout after 360s; hosohoso_bench: fixtures tokenizer mismatch (vocab 200058 vs fixture token 248069)                                                                                                                            |
| `inkling-dq8`      | partial | hosohoso_bench: error hosohoso-bench: warning: tracked files differ from commit 3a971c69bf; the row names that commit hosohoso-bench: starti                                                                                                      |
| `muse-q4k`         | partial | run_benchmarks: timeout after 180s; ifeval_jsonl: timeout after 180s; humaneval: timeout after 180s; ppl: timeout                                                                                                                                 |
| `bolt-e4b-q4km`    | partial | run_benchmarks: timeout after 360s                                                                                                                                                                                                                |

## Limitations

- Single RTX 4080 SUPER (16 GiB VRAM, `sm_89`) + 63.1 GiB RAM; models larger than 16 GiB rely on CPU offload and run sequentially.
- `inkling-mx8` now runs on `sm_89` through the Ada FP8 fallback in `engine/src/prefill/moe_mxfp8.cu`; its generic `run_benchmarks` suite still timed out at 360 s.
- Native packs lack matching `.safetensors` reference checkpoints under `models/`, so `--quality` is `NOT MEASURED`.
- `nemochonk-gguf`, `nemochonk-iq2xxs`, and `nemochonk-bf16` ran before the `calibration.txt` fallback path was added (`artifacts/hosohoso/calibration.txt` → `artifacts/swaggifier/calibration.txt`).
- `bfcl_v3` list-wrapped ground truth and strict math/MC regex extraction under-score valid prose/tool answers; raw eval JSONs are preserved verbatim.
- The 20-sample budget provides directional comparisons rather than full-dataset leaderboard confidence intervals.
