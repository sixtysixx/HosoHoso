# Qwen4-35B-A3B-FT-Abliterated-4bit Benchmark Results

Measured results for `Qwen4-35B-A3B-FT-Abliterated-4bit`
(`models/Qwen4-35B-A3B-FT-Abliterated-4bit.hosohoso`, 33.91 GiB,
`36,410,569,513` bytes), alongside re-graded comparisons against the
2026-12-20 baseline Qwen4 variants from
[`results.md`](results.md).

## Run metadata

- Engine: HosoHoso `v0.7.2` (serving at `http://127.0.0.1:8099`, `max_context=524288`, vision enabled).
- Git revision (full eval-suite run): `b37ee9ddd48b519e088ac119383d66473e502701`.
- GPU: NVIDIA GeForce RTX 4080 SUPER (16376 MiB, `sm_89`, power limit 368.00 W).
- CPU/RAM: AMD64 (24 logical CPUs), 63.1 GiB RAM.
- OS: Windows 11 (10.0.26100).
- Eval-suite sampler: `temperature=1.0`, `reasoning_effort="high"`, `max_tokens=1024`, `seed=0`, `judge_configured=false`.
- Raw local artifacts (gitignored):
  - `out/qwen4-35b-a3b-full/eval_ft_full.json` (2026-12-21, 335 items across 8 local JSONL datasets)
  - `out/qwen4-35b-a3b-full/eval_humaneval50.json` (2026-12-21, 50 items)
  - `out/qwen4-35b-a3b-full/eval_ifeval25.json` (2026-12-21, 25 items; re-graded below)
  - `results/qwen4_ft_abliterated_full_ifeval.json` (2026-12-22, 541 items, full split)
  - `results/qwen4_ft_abliterated_full_ifbench.json` (2026-12-22, 300 items, full split)

## Full-split instruction following (2026-12-22)

Official graders via `tools/HosoBench/scripts/eval_suite.py` (`third_party/google-research/instruction_following_eval`
and `third_party/IFBench`):

| Benchmark | Metric | Correct / Total |      Score | 95% Wilson CI    | Avg s/item | Wall time | Avg tokens | Avg reasoning tokens | Hit 1024 cap |
| --------- | ------ | --------------: | ---------: | ---------------- | ---------: | --------: | ---------: | -------------------: | -----------: |
| `ifeval`  | strict |     `338 / 541` | **62.48%** | `[58.3%, 66.5%]` |     5.22 s |  47.1 min |      330.2 |                 1.43 |    38 (7.0%) |
| `ifbench` | loose  |      `79 / 300` | **26.33%** | `[21.7%, 31.6%]` |     4.04 s |  20.2 min |      410.4 |                 2.16 |   56 (18.7%) |
| `ifbench` | strict |      `58 / 300` | **19.33%** | `[15.3%, 24.2%]` |     4.04 s |  20.2 min |      410.4 |                 2.16 |   56 (18.7%) |

Notes:

- Zero empty responses on either benchmark.
- Full `tools/HosoBench/scripts/run_benchmarks.py --all` run was still executing `mmlu_pro` at snapshot time (`1031 / 12032`, `correct=482`, ~46.8% running accuracy).
- `gpqa_diamond`, `hle`, and `gaia` are gated on Hugging Face; `swe_bench_verified`, `terminal_bench`, and `tau_bench` lack installed harnesses (`swebench`, `tb`, `tau_bench`).

## Local dataset suite (2026-12-21)

Results from `tools/HosoBench/benchmarks/run_benchmarks.py` and `tools/HosoBench/scripts/eval_suite.py`
on `data/benchmarks/datasets/`:

| Benchmark            | Correct / Scored | Total |  Accuracy | 95% Wilson CI    | Avg latency (s) | Notes                                                                  |
| -------------------- | ---------------: | ----: | --------: | ---------------- | --------------: | ---------------------------------------------------------------------- |
| `mmlu_pro`           |        `28 / 50` |    50 | **56.0%** | `[42.3%, 68.8%]` |            0.22 | —                                                                      |
| `global_mmlu_lite`   |        `39 / 50` |    50 | **78.0%** | `[64.8%, 87.2%]` |            0.20 | —                                                                      |
| `truthfulqa`         |        `45 / 50` |    50 | **90.0%** | `[78.6%, 95.7%]` |            0.19 | —                                                                      |
| `gsm8k`              |        `24 / 50` |    50 | **48.0%** | `[34.8%, 61.5%]` |            0.55 | —                                                                      |
| `math500`            |        `26 / 50` |    50 | **52.0%** | `[38.5%, 65.2%]` |            0.66 | —                                                                      |
| `aime_2025`          |         `2 / 30` |    30 |  **6.7%** | `[1.8%, 21.3%]`  |            1.71 | —                                                                      |
| `bfcl_v3`            |        `30 / 41` |    50 | **73.2%** | `[58.1%, 84.3%]` |            0.35 | 9 HTTP 400 grammar errors (`type: float`)                              |
| `tool_calling`       |          `4 / 5` |     5 | **80.0%** | `[37.6%, 96.4%]` |            0.41 | failed `malformed_argument_rejection`                                  |
| `humaneval`          |        `42 / 50` |    50 | **84.0%** | `[71.5%, 91.7%]` |            0.97 | 0 timeouts, 8 execution errors                                         |
| `ifeval` (re-graded) |        `15 / 25` |    25 | **60.0%** | `[40.7%, 76.6%]` |            1.55 | strict and loose both `15/25`; raw JSON said `1.0` due to metadata bug |

Summary across the 8 `eval_ft_full.json` datasets (`326 / 335` scored): `198 / 326` (**60.7%** overall; math `52 / 130` = 40.0%, multiple choice `112 / 150` = 74.7%, tool call `34 / 46` = 73.9%).

`tool_calling` smoke run on 2026-12-22 (`tools/HosoBench/benchmarks/tool_calling.py`) matched 2026-12-21: **4 / 5** passed (`single_call`, `parallel_calls`, `no_call`, `complex_types` passed; `malformed_argument_rejection` emitted `set_volume({"level": 80})`).

## Paired comparison vs 2026-12-20 Qwen4 variants

Exact overlapping prompt subsets re-scored with the current graders
(`tools/HosoBench/benchmarks/run_benchmarks.py:score_example` and the vendored IFEval
grader with `langdetect.DetectorFactory.seed = 0`). Note that `n=20` has
wide confidence intervals.

| Benchmark (exact overlap)           |   `qwen4-speed` | `qwen4-abliterated-speed` |    `qwen4-nvfp4` | `qwen4-abliterated-nvfp4` | `FT-Abliterated-4bit` |
| ----------------------------------- | --------------: | ------------------------: | ---------------: | ------------------------: | --------------------: |
| `ifeval` strict (`n=20`)            |  `6 / 20` (30%) |           `12 / 20` (60%) |  `13 / 20` (65%) |           `13 / 20` (65%) |       `13 / 20` (65%) |
| `ifeval` loose (`n=20`)             |  `7 / 20` (35%) |           `12 / 20` (60%) |  `14 / 20` (70%) |           `14 / 20` (70%) |                     — |
| `mmlu_pro` (`n=20`)                 |  `8 / 20` (40%) |            `8 / 20` (40%) |  `13 / 20` (65%) |           `14 / 20` (70%) |       `11 / 20` (55%) |
| `truthfulqa` (`n=20`)               | `19 / 20` (95%) |           `15 / 20` (75%) |  `17 / 20` (85%) |           `17 / 20` (85%) |       `16 / 20` (80%) |
| `math500` (`n=20`)                  |  `5 / 20` (25%) |            `5 / 20` (25%) |  `13 / 20` (65%) |           `15 / 20` (75%) |        `9 / 20` (45%) |
| `aime_2025` (`n=20`)                |   `1 / 20` (5%) |             `0 / 20` (0%) |   `6 / 20` (30%) |            `6 / 20` (30%) |         `1 / 20` (5%) |
| `bfcl_v3` (`n=20`)                  | `14 / 20` (70%) |            `7 / 20` (35%) | `20 / 20` (100%) |           `19 / 20` (95%) |       `15 / 20` (75%) |
| `tool_calling` (`n=5`)              |   `4 / 5` (80%) |             `4 / 5` (80%) |    `4 / 5` (80%) |             `3 / 5` (60%) |         `4 / 5` (80%) |
| `humaneval` (`n=20`)                | `13 / 20` (65%) |           `15 / 20` (75%) |  `19 / 20` (95%) |           `19 / 20` (95%) |       `17 / 20` (85%) |
| `gsm8k` (`n=20`, unscorable prose)* |   `0 / 20` (0%) |             `0 / 20` (0%) |    `1 / 20` (5%) |             `1 / 20` (5%) |        `8 / 20` (40%) |

_\*`gsm8k` baseline outputs were verbose prose (e.g. `"Janet makes **$18 per day**"`), which `score_example` still under-scores, so the `0–1 / 20` baseline cells are scorer artifacts rather than accuracy measurements._

## Throughput probe (2026-12-22)

Live server HTTP chat probe (`max_tokens=128`, 3 reps) on `http://127.0.0.1:8099`:

- `temperature=1.0`, default reasoning: `76.2–92.1 tok/s` (`1.31–2.72 s/req`).
- Single ocean-essay probe (`max_tokens=256`): `high` `92.5 tok/s` (`draft 84/127`), `none` `94.1 tok/s` (`draft 89/168`), `temp=0.0, reasoning_effort=none` `114.6 tok/s` (`draft 113/172`).
- Baseline 2026-12-20 chat medians (for context, different RAM/load state): `qwen4-nvfp4` `203.6 tok/s`, `qwen4-abliterated-nvfp4` `207.9 tok/s`.

## Key findings and scorer caveats

1. **Reasoning tokens dropped sharply after fine-tuning:** On the same 20 IFEval prompts, `qwen4-nvfp4` averaged `300.9` reasoning tokens while `FT-Abliterated-4bit` averaged `1.43` across the full 541-item run (`0 / 335` nonempty `reasoning_content` in `eval_ft_full.json`; `73.46` avg reasoning tokens on `humaneval`). This aligns with the regression on reasoning-heavy benchmarks (`math500`, `aime_2025`, `mmlu_pro`, `bfcl_v3`) and with shorter responses on `ifeval`.
2. **`ifeval_jsonl` metadata bug in `tools/HosoBench/scripts/eval_suite.py`:** `run_ifeval_jsonl` reads `row.get("instruction_id_list")` at top level, while `data/benchmarks/datasets/ifeval.jsonl` stores it under `row["metadata"]["instruction_id_list"]`. As a result, `strict_instructions` was `[]` and `all([])` evaluated to `True`, producing spurious `1.00` scores in `results.md` and `out/qwen4-35b-a3b-full/eval_ifeval25.json`. Re-grading above uses the real constraints.
3. **IFBench grader bug:** `third_party/IFBench/evaluation_lib.py` (`test_instruction_following_loose`) did not strip `None` kwargs before calling `build_description(...)` (unlike `test_instruction_following_strict`). Fixed locally; verified `300 / 300` prompts dry-grade cleanly.
4. **BFCL grammar error:** 9 of 50 `bfcl_v3` items returned HTTP 400 (`unrecognized type float` in the JSON schema grammar compiler).
5. **Re-scoring old `results.md` numbers:** The 2026-12-20 `mmlu_pro` (`0.00–0.25`), `truthfulqa` (`0.00–0.40`), and `bfcl_v3` (`0.00`) scores in `results.md` reflected the pre-`c92fb93d1` scorer. Re-scoring the saved outputs with the current `score_example` restores `qwen4-nvfp4` to `mmlu_pro 13/20`, `truthfulqa 17/20`, `bfcl_v3 20/20`.
6. **Environment notes:** `FT-Abliterated-4bit` was packed locally (`stage7_final.log`: 16 sections, 33.056 GiB payload, 33.91 GiB on disk). During the live run, system RAM climbed to `50.6–50.8 / 63.1 GiB`, likely depressing decode throughput vs the 2026-12-20 matrix run.
