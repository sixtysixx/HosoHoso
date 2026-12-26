# Qwen4-35B-A3B Enhancement Ablation — RTX 4080 SUPER

Measured ablation results for the HosoHoso Qwen4-35B-A3B enhancement plan on
`Qwen4-35B-A3B-FT-DARE-4bit`
(`models/Qwen4-35B-A3B-FT-DARE-4bit.hosohoso`, 33.91 GiB,
`36,410,569,519` bytes): baseline `hosohoso-bench` + `draft.log` timing,
8-run ABBA KV-format sweep (`nvfp4`, `k8v4`, `k8v5`, `int8`),
`hosohoso-probe --json` cold/adapt checks, historical
`dare-4bit-2026-12-23` quality breakdown, Phase 0 live-eval bypass status,
and the Phase 4 negative self-draft feasibility gate.

Related docs: [`qwen4-enhance-32gb-target.md`](qwen4-enhance-32gb-target.md)
(32 GB target profile and 512K vision smoke),
[`qwen4-ft-abliterated.md`](qwen4-ft-abliterated.md), and
[`results.md`](results.md).

## Run metadata

- Engine: HosoHoso `v0.7.2` (`Release`, `sm_89`).
- Git revision: `d4d545f03ae2e2ea8ec2b0ec24c857474f787b72` (`d4d545f03a-dirty` in engine/bench logs; unstaged Phase 2 C++ edits).
- GPU: NVIDIA GeForce RTX 4080 SUPER (`16376 MiB` nvidia-smi / `16375 MiB` CUDA, `sm_89`, power limit `368.00 W`).
- Drivers / CUDA: driver `617.42`, CUDA driver `13.4`, toolkit `13.5.37`.
- CPU/RAM: AMD64 (24 logical CPUs), `63.1 GiB` RAM (`64,598 MiB`).
- OS: Windows 11 (`10.0.26100`).
- Common ABBA flags: `--kv <fmt> --max-context 262144 --reproducible --gpu 0 --draft-log <run>/draft.log` (`pcie=28.4 GB/s`, `pcie_frac=0.55`, `17.23 GiB` page-locked cache complement, `11` pool workers).
- Note on `draft.log`: records `R temp=0.6 S=8` followed by `W` lines; true speculative acceptance rate is `a / (T - 1)` (excluding the bonus token), not `a / T`.
- Raw local artifacts (not committed): `C:/tmp/bench_base_nvfp4/`, `C:/tmp/abba_{A1,B1,B2,A2,C1,D1,D2,C2}_*/`, `C:/tmp/probe_{k8v4,k8v5,int8}.out`, `C:/tmp/probe_nvfp4/engine.log`, `C:/tmp/phase0_math_aime_eval.json`, and `results/benchmarks/dare-4bit-2026-12-23`.

## Baseline (`bench_base_nvfp4`)

Single baseline run under `C:/tmp/bench_base_nvfp4/` (contains `draft.log` and `engine.log`, no `bench.json`):

- `engine.log` serve lines:
  - `conv`: `227.3 tok/s` (`1133` tok in `4985 ms`, prompt `38` tok, drafts `715 / 1055`, cache hit `97.1%`, `457859 / 471680`)
  - `struct`: `416.2 tok/s` (`7230` tok in `17370 ms`, prompt `98` tok, drafts `6250 / 6774`, cache hit `99.4%`, `2468815 / 2482560`)
  - `prose`: `190.4 tok/s` (`1200` tok in `6302 ms`, prompt `19` tok, drafts `614 / 1114`, cache hit `98.3%`, `535089 / 544320`)
  - `pp16384`: `5586.7 tok/s` (`16676` tok in `2985 ms`, trailing `31` gen tok, cache hit `79.7%`, `8417 / 10560`)
- `draft.log`: `W=2002`, `a / (T - 1) = 7595 / 8960 = 84.77%`, `tok=9597`, `mtw=4.794`.
- Placement & memory: `12.52 GiB` free before expert cache; `expert cache auto: 11.73 GiB free, 700 MiB reserved (+125 MiB draft head, +316 MiB start loads after) -> 6439 slots` (`10.61 GiB` VRAM, 63% of `16.9 GiB` total experts); `17.23 GiB` page-locked cache complement (`216` free places / `364 MiB`, `18.12 GB` read, pinned in `7 s`); `RAM 29.94 GiB free`; `681 MiB` VRAM free with everything loaded (`672 MiB` in reproducible elastic-KV startup budget).

## ABBA KV-format sweep (`max-context=262144`)

Run order: `A1 (nvfp4)`, `B1 (k8v4)`, `B2 (k8v4)`, `A2 (nvfp4)`, `C1 (k8v5)`, `D1 (int8)`, `D2 (int8)`, `C2 (k8v5)`. All runs held `pcie=28.4 GB/s`, `comp_gib=17.23`, `kv_max=262144`, and `ram_free_gib=29.30–29.35`.

### Per-run results

| Run | KV | `conv` tok/s (acc%) | `struct` tok/s (acc%) | `prose` tok/s (acc%) | `pp16k` tok/s | `draft.log` `a/(T-1)` | `mtw` (`tok/W`) | Slots (`GiB`) | Free MiB (loaded / `ei`) |
| --- | --- | ------------------: | --------------------: | -------------------: | ------------: | --------------------: | --------------: | ------------: | ------------------------: |
| `A1` | `nvfp4` | `220.55` (`67.67%`) | `420.45` (`94.12%`) | `188.71` (`54.68%`) | `5631.88` | `7439/8607` (`86.43%`) | `4.723` (`9437/1998`) | `6438` (`10.61`) | `677` / `613` |
| `B1` | `k8v4` | `205.62` (`63.83%`) | `402.57` (`91.92%`) | `186.45` (`59.06%`) | `4927.90` | `7475/8793` (`85.01%`) | `4.670` (`9512/2037`) | `6362` (`10.48`) | `671` / `607` |
| `B2` | `k8v4` | `225.21` (`68.31%`) | `401.73` (`92.02%`) | `176.15` (`54.44%`) | `4939.57` | `7479/8799` (`85.00%`) | `4.690` (`9506/2027`) | `6361` (`10.48`) | `675` / `611` |
| `A2` | `nvfp4` | `214.59` (`65.99%`) | `423.26` (`94.19%`) | `192.45` (`56.65%`) | `5703.15` | `7369/8464` (`87.06%`) | `4.818` (`9299/1930`) | `6437` (`10.61`) | `679` / `679` |
| `C1` | `k8v5` | `209.59` (`65.16%`) | `401.96` (`93.71%`) | `179.37` (`56.45%`) | `4910.48` | `7516/8750` (`85.90%`) | `4.605` (`9601/2085`) | `6358` (`10.48`) | `679` / `615` |
| `D1` | `int8` | `207.35` (`61.18%`) | `429.84` (`94.53%`) | `187.62` (`55.50%`) | `6046.41` | `7287/8396` (`86.79%`) | `4.662` (`9277/1990`) | `6355` (`10.47`) | `690` / `626` |
| `D2` | `int8` | `218.73` (`63.22%`) | `432.79` (`94.49%`) | `189.30` (`56.38%`) | `5618.60` | `7424/8583` (`86.50%`) | `4.699` (`9431/2007`) | `6362` (`10.48`) | `681` / `617` |
| `C2` | `k8v5` | `208.44` (`63.74%`) | `402.28` (`93.93%`) | `185.05` (`58.21%`) | `4913.38` | `7545/8775` (`85.98%`) | `4.668` (`9602/2057`) | `6359` (`10.48`) | `683` / `619` |

### Paired means by KV format

| KV | `conv` | `struct` | `prose` | `pp16k` | `accept` (`draft.log`) | `mtw` | Slots (`ec_gib`) | `kv_room` bytes (`262144` cells) | Free MiB (loaded / `ei`) | RAM free (`GiB`) |
| --- | -----: | -------: | ------: | ------: | ---------------------: | ----: | ---------------: | --------------------------------: | ------------------------: | ---------------: |
| `nvfp4` | **217.57** | `421.86` | **190.58** | `5667.52` | **86.75%** | **4.771** | **6437.5** (`10.61`) | `1,933,574,144` (`1.80 GiB`) | `678.0` / `646.0` | `29.33` |
| `k8v4` | `215.41` | `402.15` | `181.30` | `4933.74` | `85.00%` | `4.680` | `6361.5` (`10.48`) | `2,596,274,176` (`2.42 GiB`) | `673.0` / `609.0` | `29.35` |
| `k8v5` | `209.02` | `402.12` | `182.21` | `4911.93` | `85.94%` | `4.636` | `6358.5` (`10.48`) | `2,885,681,152` (`2.69 GiB`) | `681.0` / `617.0` | `29.32` |
| `int8` | `213.04` | **431.31** | `188.46` | **5832.51** | `86.64%` | `4.680` | `6358.5` (`10.48`) | `3,217,031,168` (`3.00 GiB`) | `685.5` / `621.5` | `29.32` |

### Decision: keep `--kv nvfp4` default

- **Expert residency**: `nvfp4` keeps `+76.0` to `+79.0` more VRAM expert slots (`6437.5` vs `6358.5–6361.5`) because its 262K KV room is `1.80 GiB` vs `2.42–3.00 GiB`.
- **Throughput & acceptance**: `nvfp4` leads `conv` (`217.57`), `prose` (`190.58`), overall speculative acceptance (`86.75%`), and mean tokens per verify window (`4.771`). `int8` is `+2.2%` faster on `struct` (`431.31` vs `421.86`) and `+2.9%` faster on `pp16k` (`5832.51` vs `5667.52`, with large run-to-run spread `6046.41` vs `5618.60`), while `k8v4`/`k8v5` regress `pp16k` by `-13.0%` to `-13.3%` and `struct` by `-4.7%`.
- **Cache hit rates (all 4 KV formats)**: `conv` `97.3–97.8%`, `struct` `99.4–99.5%`, `prose` `98.1–98.4%`, `pp16k` `78.7–82.0%` (`min_chunk_slots=373` for `nvfp4`/`k8v4`/`k8v5`, `359` for `int8`).
- **Oddity noted**: `A2` reported `free_mib_ei=679` (matching loaded `vram_free_mib=679`) whereas all other 7 runs reported `free_mib_ei` ~64 MiB lower (`607–626 MiB`) than loaded free VRAM (`671–690 MiB`).

## `hosohoso-probe --json` cold & adaptive checks

Only `k8v4`, `k8v5`, and `int8` produced standalone `.out` JSON captures (`C:/tmp/probe_nvfp4/` holds only `engine.log`, whose serve lines ran with `pcie=26.8 GB/s`, `6438` slots, `685 MiB` free loaded, and `conv 205.1` / `struct 376.3` / `prose 187.4` tok/s before its sweep):

| Probe | Cold `conv` | Cold `struct` | Cold `prose` | Best adapt (`tok/s`) | `prefill share` delta | `vram_free_mib` | `ram_avail_mib` | `experts` |
| --- | ----------: | ------------: | -----------: | -------------------: | --------------------: | --------------: | --------------: | --------- |
| `k8v4` | `209.7` | `339.2` | `184.7` | `212.9` (`1/96/0.85`) | `0.50` (`-1.9%` vs `0.60`) | `608` | `50656` | `4080 SUPER 6362 / RAM rest` |
| `k8v5` | `222.9` | `370.9` | `173.8` | `215.7` (`1/96/0.85`) | `0.50` (`+0.8%` vs `0.60`) | `617` | `50637` | `4080 SUPER 6356 / RAM rest` |
| `int8` | `216.3` | `398.0` | `180.4` | `230.5` (`1/96/0.85`) | `0.50` (`+1.1%` vs `0.60`) | `627` | `50661` | `4080 SUPER 6356 / RAM rest` |

All three JSON summaries report `vram_total_mib=16375`, `ram_total_mib=64598`, `cuda_arch="8.9"`, `context=262144`, and `nvme_bw_note="direct_decode_supported"`.

## Quality baselines (`math500` / `aime_2025` live + `dare-4bit-2026-12-23`)

### Live Phase 0 reasoning baseline (`hosohoso_qwen_config.json`, `:8099`)

Executed against `bin/hosohoso.exe serve --config hosohoso_qwen_config.json` (`ctx=262144`, `kv=nvfp4`, `vram-reserve-mib=512`, `ram-reserve-mib=2048`, `spec=8`, `temperature=0.0`, `answer-room=256`):

- **`max_tokens=1024` run (superseded)**: Qwen4 is a thinking model, and the server's `fit-max-tokens` reduced the thinking budget to `752` tokens (`reasoning-budget-tokens=752` in the log). Responses were cut mid-derivation, so this cap explains most of the low score. `math500` `35 / 50` (`70.00%`), `aime_2025` `5 / 29` (`17.24%`, 1 error on `AIME2025-II:13`: `HTTP 503`, `verify: timed out at layer 12`), overall `40 / 79` (`50.63%`, avg latency `4.33 s`). Artifact: `C:/tmp/phase0_math_aime_eval.json`.
- **`max_tokens=8192` run**: `math500` `37 / 50` (`74.00%`), `aime_2025` `16 / 30` (`53.33%`, **`14` responses truncated** at the cap), overall `53 / 80` (`66.25%`, `0` errors, avg latency `9.52 s`). Artifact: `C:/tmp/phase0_math_aime_eval_8192.json`.
- **`max_tokens=16384` run (current)**: `0` truncated responses, `0` errors. Artifact: `C:/tmp/phase0_math_aime_eval_16384.json`.

| Benchmark | Correct / Scored | Total | Errors | Truncated | Accuracy | 95% Wilson CI | Avg lat (s) |
| --- | ---------------: | ----: | -----: | --------: | -------: | ------------- | ----------: |
| `math500` | `40 / 50` | `50` | `0` | `0` | **80.00%** | `[67.0%, 88.8%]` | `3.87` |
| `aime_2025` | `18 / 30` | `30` | `0` | `0` | **60.00%** | `[42.3%, 75.4%]` | `25.45` |

Overall: `58 / 80` (**72.50%**, 95% Wilson CI `[61.9%, 81.1%]`, `avg_latency_s=11.97`).

`tools/HosoBench/benchmarks/run_benchmarks.py` now records `finish_reason` / `truncated` per item and summary count, and defaults reasoning benchmarks (`math` task type, `math500` / `aime_2025` / `gsm8k`) to `16384` output tokens when `--max-tokens` is not passed.

`hosohoso_qwen_config.json` now sets `reasoning-budget-tokens=32768` and `answer-room=2048` for Qwen4, which needs long chain-of-thought on hard problems.

### Historical quality snapshot (`dare-4bit-2026-12-23`)

Earlier artifact `results/benchmarks/dare-4bit-2026-12-23` (`base_url=http://127.0.0.1:8099/v1`, `total=305`, `scored=164`, `unscored/errors=141`, overall `79/164 = 48.17%`, `avg_latency_s=23.53`, `tool_call_accuracy=71.74%`):
| Benchmark | Correct / Scored | Total | Errors | Accuracy | 95% Wilson CI | Avg lat (s) | Error breakdown |
| --- | ---------------: | ----: | -----: | -------: | ------------- | ----------: | --------------- |
| `mmlu_pro` | `20 / 41` | `50` | `9` | **48.78%** | `[34.3%, 63.5%]` | `57.16` | `WinError 10054`: 2, `10061`: 7 |
| `math500` | `0 / 0` | `50` | `50` | — | — | — | `WinError 10061`: 50 |
| `gsm8k` | `0 / 0` | `50` | `50` | — | — | — | `WinError 10061`: 50 |
| `truthfulqa` | `21 / 27` | `50` | `23` | **77.78%** | `[59.2%, 89.4%]` | `23.54` | `WinError 10061`: 22, `HTTP 503`: 1 |
| `aa_omniscience` | `5 / 50` | `50` | `0` | **10.00%** | `[4.3%, 21.4%]` | `16.94` | none |
| `bfcl_v3` | `30 / 41` | `50` | `9` | **73.17%** | `[58.1%, 84.3%]` | `0.72` | `HTTP 400`: 9 |
| `tool_calling` | `3 / 5` | `5` | `0` | **60.00%** | `[23.1%, 88.2%]` | `0.57` | none |

Caveats:
- The `131` `WinError 10061` / `2` `WinError 10054` / `1` `HTTP 503` failures reflect server restart/unavailability mid-run (leaving `math500` and `gsm8k` completely unscored and `mmlu_pro`/`truthfulqa` partial).
- `bfcl_v3` keeps the same `9` `HTTP 400` schema-grammar errors previously noted in [`qwen4-ft-abliterated.md`](qwen4-ft-abliterated.md).
- By task type: `multiple_choice` `41/68` (`60.29%`), `short_answer` `5/50` (`10.00%`), `tool_call` `33/46` (`71.74%`), `math` `0/0`.

## Phase 4 gate: self-drafting feasibility (negative)

Phase 4 gated any self-drafting / auxiliary-draft-head code on having `>= 1.5 GiB` (`1536 MiB`) spare VRAM after normal load, alongside headroom to improve speculative acceptance beyond the existing MTP draft layer.

- **Measured spare VRAM (262K ABBA sweep)**: `671–690 MiB` free after load (`607–679 MiB` in `free_mib_ei`; `608–627 MiB` in `hosohoso-probe --json`).
- **Measured spare VRAM (512K + vision smoke)**: `667–677 MiB` free after load (`613 MiB` in `engine.log`).
- **Gap vs gate threshold**: short by **`~850–930 MiB`** even before accounting for draft KV or activations.
- **Current MTP acceptance baseline**: `85.00–86.75%` across `draft.log` (`mtw = 4.636–4.771` tokens per verify window; `94.16–94.51%` on `struct` in `nvfp4`/`int8`).
- **Decision**: **negative gate — no Phase 4 self-drafting code changes.** Keep the existing MTP draft layer (`457 MiB` at 262K / `633 MiB` at 512K with `--vision`, plus `116.5 MiB` draft head over `106,056` tokens).
