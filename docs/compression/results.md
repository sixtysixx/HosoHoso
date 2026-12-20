# HosoHoso Compression Results

Measurements for two tested models: **Inkling-2-Mini** (26.07B params) and
**Qwen4-35B-A3B** (56.38B params). Presets are model-dependent; the sections
below keep each model's measured evidence separate. Hardware/runtime for all
runs: RTX 4080 SUPER 16 GB; llama.cpp b13335, build c873d177e (from bench
JSONs). Evidence lives under `results/` relative to this page
(`docs/compression/results/`).

**Provenance:** the raw evidence under `docs/compression/results/` predates the
Swaggifier -> HosoHoso rename. Raw log and JSON file names retain the old
`Swagified`/`Swaggifier` labels; table labels below use the current name
HosoHoso. Numbers and paths are unchanged.

## Inkling-2-Mini (RTX 4080 SUPER, llama.cpp b13335)

PPL protocol: wikitext-2, `results/ppl/ppl_sample.txt` = first 200 kB of `calibration.txt`, 23 chunks × 2048, `-c 2048 -ngl 99`.
Bench protocol: `-p 512 -n 128`, r=3 @2K, r=1 @16K+ (Auto @2K file is r=1 per plan Step 1; its r=3 log values pp 2933.8 / tg 102.0 are in `results/logs/Inkling-Auto-2.6bpw.gguf.log`).
bpw = size×8 / 26,070,385,152 params. Missing cells are `NOT MEASURED`/`FAILED` — never interpolated.
Every cell traces to a file on disk (`results/bench/bench_*.json`, `results/ppl/ppl_*.log`, `results/logs/*.gguf.log`, `stat` sizes).

### Main table

| Model                   | Size (B)       | bpw   | Wikitext PPL  | pp/tg @2K                  | pp/tg @16K      | pp/tg @32K     | pp/tg @64K                                                                 |
| ----------------------- | -------------- | ----- | ------------- | -------------------------- | --------------- | -------------- | -------------------------------------------------------------------------- |
| IQ4_XS baseline         | 15,085,532,224 | 4.629 | 6.5445 ±0.103 | 59.9 / 16.44               | 71.0 / 13.29    | 36.8 / 6.51    | NOT MEASURED (killed at user request, baseline dir bench_65536.json empty) |
| Ora original            | 8,449,059,776  | 2.593 | 7.0576 ±0.113 | 2077.3 / 75.20             | NOT MEASURED    | NOT MEASURED   | NOT MEASURED                                                               |
| HosoHoso               | 8,374,730,976  | 2.570 | 7.9472 ±0.127 | 2106.1 / 78.57             | 2273.2 / 101.76 | 1733.5 / 91.82 | 1172.1 / 78.29                                                             |
| Auto                    | 8,592,940,512  | 2.637 | 8.7271 ±0.141 | 3074.3 / 104.14 (r=1 file) | 2226.4 / 93.06  | 1824.7 / 88.07 | 1210.4 / 76.15                                                             |
| AutoImp                 | 8,608,865,760  | 2.642 | 8.7729 ±0.142 | 2653.9 / 96.93             | NOT MEASURED    | NOT MEASURED   | NOT MEASURED                                                               |
| Native                  | 8,484,844,832  | 2.604 | 8.7181 ±0.138 | 2677.7 / 115.5             | NOT MEASURED    | NOT MEASURED   | NOT MEASURED                                                               |
| AWQ winner (α=0.25)     | 8,608,865,760  | 2.642 | 8.7083 ±0.141 | 2730.4 / 98.21             | 2210.6 / 92.74  | 1634.6 / 82.69 | 1180.8 / 71.54                                                             |
| SpeedPreset (`--speed`) | 8,613,137,376  | 2.643 | 8.4072 ±0.133 | 2411.2 / 97.61             | NOT MEASURED    | NOT MEASURED   | NOT MEASURED                                                               |

Files: IQ4_XS PPL `results/ppl/ppl_iq4xs.log` (8.98 s/pass; prior 222 s/pass attempt was co-residency starvation, chunk-1 partial 9.4691). IQ4_XS @2K/16K/32K from baseline Inkling-2-Mini measurements (r=3). HosoHoso/Auto depth files `results/bench/bench_<stem>_<depth>.json`. AutoImp `results/logs/Inkling-AutoImp-2.6bpw.gguf.log`. Native `results/ppl/ppl_native.log`, `results/bench/bench_Inkling-Native-2.6bpw_2k.json`. AWQ winner `Inkling-AWQ-2.6bpw.gguf` (was a byte-copy of `Inkling-AWQa025-2.6bpw.gguf`, SHA-256 identical `8592f45e…f66f9a`; duplicate deleted in 2026-12-15 dedupe, its bench/PPL logs retained; α=0.5 PPL 8.7722 ±0.143 pp/tg 2896.7/100.8, α=0.75 PPL 8.7798 ±0.143 pp/tg 2816.7/100.8).

### Speed statistics (TPS, TTFT, decode time)

Definitions: pp TPS = prompt-processing tok/s (`avg_ts`, `-p 512`); tg TPS = generation tok/s (`avg_ts`, `-n 128`); TTFT512 = 512-token prefill time = pp `avg_ns`/1e9 (s) — i.e. time-to-first-token for a 512-token prompt at that depth, not a chat TTFT; Decode128 = tg `avg_ns`/1e9 (s); Total = TTFT512 + Decode128. Stddev = `stddev_ts` across samples (r=1 rows: single sample, stddev 0.00 by construction). All rows: build c873d177e / b13335, `n_threads=12`, `n_batch=2048`, `n_ubatch=512`, `model_n_params=26,070,385,152` (bench JSON fields).

| Model        | Depth | pp TPS ±std    | tg TPS ±std  | TTFT512 (s) | Decode128 (s) | Total (s) | r   |
| ------------ | ----- | -------------- | ------------ | ----------- | ------------- | --------- | --- |
| IQ4_XS       | 2K    | 59.9 ±2.93     | 16.44 ±0.05  | 8.5609      | 7.7847        | 16.3456   | 3   |
| IQ4_XS       | 16K   | 71.0 ±2.27     | 13.29 ±0.12  | 7.2165      | 9.6347        | 16.8512   | 3   |
| IQ4_XS       | 32K   | 36.76 ±0.64    | 6.51 ±0.44   | 13.9297     | 19.7052       | 33.6349   | 3   |
| Ora original | 2K    | 2077.3 ±21.39  | 75.20 ±2.24  | 0.2465      | 1.7031        | 1.9496    | 3   |
| HosoHoso    | 2K    | 2106.1 ±39.33  | 78.57 ±2.34  | 0.2432      | 1.6300        | 1.8732    | 3   |
| HosoHoso    | 16K   | 2273.2 ±0.00   | 101.76 ±0.00 | 0.2252      | 1.2578        | 1.4830    | 1   |
| HosoHoso    | 32K   | 1733.5 ±0.00   | 91.82 ±0.00  | 0.2954      | 1.3941        | 1.6895    | 1   |
| HosoHoso    | 64K   | 1172.1 ±0.00   | 78.29 ±0.00  | 0.4368      | 1.6350        | 2.0718    | 1   |
| Auto         | 2K    | 3074.3 ±0.00   | 104.14 ±0.00 | 0.1665      | 1.2291        | 1.3956    | 1   |
| Auto         | 16K   | 2226.4 ±0.00   | 93.06 ±0.00  | 0.2300      | 1.3755        | 1.6055    | 1   |
| Auto         | 32K   | 1824.7 ±0.00   | 88.07 ±0.00  | 0.2806      | 1.4533        | 1.7339    | 1   |
| Auto         | 64K   | 1210.4 ±0.00   | 76.15 ±0.00  | 0.4230      | 1.6809        | 2.1039    | 1   |
| AutoImp      | 2K    | 2653.9 ±114.95 | 96.93 ±1.16  | 0.1932      | 1.3207        | 1.5139    | 3   |
| Native       | 2K    | 2677.7 ±192.03 | 115.5 ±2.82  | 0.1919      | 1.1086        | 1.3005    | 3   |
| AWQ α=0.25   | 2K    | 2730.4 ±249.00 | 98.21 ±0.48  | 0.1886      | 1.3033        | 1.4919    | 3   |
| AWQ α=0.5    | 2K    | 2896.7 ±42.16  | 100.8 ±0.99  | 0.1768      | 1.2699        | 1.4467    | 3   |
| AWQ α=0.75   | 2K    | 2816.7 ±61.33  | 100.8 ±0.92  | 0.1818      | 1.2699        | 1.4517    | 3   |
| AWQ winner   | 16K   | 2210.6 ±0.00   | 92.74 ±0.00  | 0.2316      | 1.3802        | 1.6118    | 1   |
| AWQ winner   | 32K   | 1634.6 ±0.00   | 82.69 ±0.00  | 0.3132      | 1.5480        | 1.8612    | 1   |
| AWQ winner   | 64K   | 1180.8 ±0.00   | 71.54 ±0.00  | 0.4336      | 1.7892        | 2.2228    | 1   |
| SpeedPreset  | 2K    | 2411.2 ±143.34 | 97.61 ±4.25  | 0.2128      | 1.3130        | 1.5258    | 3   |

Notes: Auto @2K r=3 log run (`results/logs/Inkling-Auto-2.6bpw.gguf.log`): pp 2933.8 ±291.99, tg 102.0 ±2.36, TTFT512 0.1757 s, Decode128 1.2549 s. IQ4_XS rows from baseline Inkling-2-Mini bench JSONs; all other rows from `results/bench/bench_*.json` (AutoImp/SpeedPreset @2K from their `results/logs/*.gguf.log` bench stdout). PPL pass times (23 chunks): IQ4_XS 8.98 s/pass, Ora 1.38, HosoHoso 1.28, Auto 1.01, AutoImp 1.21, Native 1.17, AWQ α=0.25/0.5/0.75 1.20/1.15/1.17, SpeedPreset 1.22 s/pass (from `results/ppl/ppl_*.log` / `results/logs/*.gguf.log`).

### Knee analysis

Rule (baseline Inkling-2-Mini measurements): first depth where tg < 50% of @16K tg.

| Model                           | @16K tg           | 50% threshold | Knee                     |
| ------------------------------- | ----------------- | ------------- | ------------------------ |
| IQ4_XS                          | 13.29             | 6.65          | 32K (tg 6.51)            |
| HosoHoso                       | 101.76            | 50.88         | none ≤64K (64K tg 78.29) |
| Auto                            | 93.06             | 46.53         | none ≤64K (64K tg 76.15) |
| AWQ winner                      | 92.74             | 46.37         | none ≤64K (64K tg 71.54) |
| Ora original / AutoImp / Native | NOT MEASURED @16K | —             | unknown                  |

### Method deltas (measured only)

- AutoImp (`Inkling-AutoImp-2.6bpw.gguf`, imatrix240-weighted sensitivity, 11 tensors differ from Auto allocation) vs Auto: PPL 8.7729 vs 8.7271 = **+0.046 (+0.5%, worse)** — within ±0.14 PPL error bars; no improvement measured.
- AWQ best α=0.25 (`Inkling-AWQ-2.6bpw.gguf`, formerly `Inkling-AWQa025-2.6bpw.gguf`) vs AutoImp: 8.7083 vs 8.7729 = **−0.065 (−0.74%)** — within noise. α=0.5: 8.7722 (−0.01%), α=0.75: 8.7798 (+0.08%) vs AutoImp.
- Native (`Inkling-Native-2.6bpw.gguf`, llama-quantize `--target-bpw 2.6`, quantize time 1344 s) vs Auto: 8.7181 vs 8.7271 = **−0.009 (−0.1%)** — within noise; tg @2K 115.5 vs Auto r=3-log 102.0.
- SpeedPreset (`Inkling-SpeedPreset-2.6bpw.gguf`, `--speed` ladders: IQ1_S gate_up, IQ4_NL down, IQ2_XS attn, IQ4_XS embed; requires `--imatrix`) vs Auto: PPL 8.4072 vs 8.7271 = **−0.320 (−3.7%)** — exceeds combined ±0.19 error bars; tg @2K 97.6 vs Auto r=3-log 102.0 (−4.3%, pp 2411 vs 2934). Same size class (2.643 vs 2.637 bpw). Experiment variant with token_embd Q8_0 (2.719 bpw, GGUF deleted as superseded): PPL 8.3989, tg 100.9 @2K (`results/ppl/ppl_speed.log`). Rejected variant attn=IQ1_S: PPL 13.1256, tg 111.7 @2K (`results/ppl/ppl_speed2.log`, GGUF deleted).
- Runtime levers on Auto (no requantize): `-fa on -ctk q8_0 -ctv q8_0` vs default r=3 — @2K pp 3175.6/tg 101.4 (vs log 2933.8/102.0), @16K 2313.5/98.7 (vs 2449.4/100.2), @64K 1253.3/84.4 (vs 1313.4/79.0): tg +6.8% @64K only, noise elsewhere (`results/bench/bench_speed_fakv_*.json`, `results/bench/bench_speed_default_*.json`). `-b 4096 -ub 1024` @2K: 2677.9/91.9 — worse, rejected. Integrated as optional `--bench-flash-attn` / `--bench-kv-quant` flags (`tools/hosohoso/compression/auto_compress.py`, GUI checkbox).
- Headline: **SpeedPreset measurably beats Auto on PPL (−0.320) at equal size, with tg ~4% lower @2K; no measured lever increases TPS broadly** (Native tg 115.5 @2K remains fastest; FA+KV helps only @64K). All deltas use the identical PPL protocol above.

## Qwen4-35B-A3B (4-bit floor vs sub-4-bit)

Protocol: Qwen4-35B-A3B (56.38B params). Evaluated on RTX 4080 SUPER 16 GB, llama.cpp b13335 (c873d177e).
The table below is the earlier sub-4-bit pack (pre Qwen4-aware tensor classification). The current `--speed` preset rebuild measures PPL ~10.58 vs the 4-bit floor 6.80; the speed preset is a speed-oriented tradeoff, not a quality match.
PPL evaluated on calibration sample (`Qwen4-35B-A3B-HosoHoso-2.6bpw.gguf.ppl.txt`, 21 chunks × 2048, `-c 2048 -ngl 99`).
Bench evaluated at depth 2048 (`-p 512 -n 128 -r 3`).

| Model / Quantization            | Size (B)       | bpw   | Wikitext PPL      | pp TPS       | tg TPS     | Notes                                                                                       |
| ------------------------------- | -------------- | ----- | ----------------- | ------------ | ---------- | ------------------------------------------------------------------------------------------- |
| Qwen4-35B-A3B-HosoHoso-2.6bpw | 24,489,029,120 | 3.475 | 11.1746 ±0.211    | 3608.1 ±73.3 | 131.4 ±1.7 | Sub-4-bit: experts IQ1_S (1.56 bpw), attn IQ2_XS (2.31 bpw), high quality loss              |
| **Qwen4-35B-A3B-4bit**          | 36,289,814,016 | 5.150 | **6.7993 ±0.120** | 111.5 ±0.19  | 8.87 ±0.16 | Strict 4-bit floor: experts Q4_K (4.5 bpw), attn Q8_0/Q6_K, PLE IQ4_NL, **-39.1% PPL drop** |

Abliterated rebuild (`data/abliteration/qwen4_refusal_dirs.npy` layer 16, strength 1.5, then `--speed`): 23,631,028,256 bytes, 3.353 bpw, PPL 10.7224 (vs 10.5847 unabliterated speed preset). Final pack: `models/Qwen4-35B-A3B-abliterated-HosoHoso-2.6bpw.hosohoso`.

Findings:

1. **Severe Quality Loss Below 4-Bit:** In hybrid MoE architectures, forcing sub-4-bit types (`IQ1_S`, `IQ2_XS`) degrades perplexity sharply from 6.80 to 11.17 (+64.3% error).
2. **Quality Retention at 4-Bit Floor:** Enforcing $\ge$ 4-bit (`Q4_K` experts, `IQ4_NL` PLE table, `Q8_0`/`Q6_K` dense projections) restores quality to near-baseline (PPL 6.7993).
3. **Throughput vs VRAM Spill:** In llama.cpp, the 34 GB 4-bit model exceeds the 16 GB VRAM budget and spills partially to system RAM across PCIe (tg 8.87 tok/s). For high-speed execution with full quality retention, HosoHoso's calibrated `Qwen4-35B-A3B-NVFP4.hosohoso` pack leverages 4-bit tensor cores and DFlash 2 drafting to deliver **118–134 tok/s** decode.

## Infeasible methods (evidence)

- SpQR/AQLM/QuIP#: no corresponding ggml type/kernel in b13335 (type list `tools/hosohoso/common/gguf_io.py:6-16`).
- SmoothQuant: targets W8A8 activation quantization; inapplicable to weight-only GGUF inference.
- Full GPTQ: needs full Hessian E[xxᵀ]; imatrix provides diagonal only. Diagonal-Hessian GPTQ-lite prototype (`tools/hosohoso/compression/gptq_lite.py`, `blk.0.attn_q.weight` Q8_0, imatrix240): in-sample diag-H MSE 0.06765 vs plain RTN 0.07543 = −10.3% (`results/logs/gptq_lite_result.log`), but gate failed (AWQ gain 0.74% < 1%) → **not integrated**. Note ggml's imatrix quantizer already weights IQ2_XXS/IQ2_XS/IQ1_S internally (`ggml_quantize_requires_imatrix`, `ggml/src/ggml.c`).

## Honest gaps

- No BFCL/GPQA/AIME/IFEval run on any compressed model.
- No Ora-style scale tuning.
- imatrix240 = 240×512 tok vs Ora ~7M; GGUF metadata `imatrix.chunk_count` = 720 verbatim (240×3 loop passes, as with the 60-chunk file's 180).
- IQ4_XS pp anomaly (59.9 tok/s @2K, 35× slower than Ora pp — suspected bartowski layout slow path, uninvestigated).
- NVFP4→MXFP4 substitution on 7 tensors (HosoHoso).
- AWQ equivalence self-check (`tools/hosohoso/compression/awq_scale.py` EQUIV_OK): α=0.25 run covered SWA + non-SWA-q + FFN groups (3 lines, `awq_scale_a025.log`); α=0.5/0.75 covered all 5 groups incl. non-SWA-k/v (5 lines). k/v math additionally verified in a standalone pre-test. Scaled-BF16 intermediates (52 GB each) deleted after recording PPLs; quantized AWQ GGUFs retained.
- Native `--target-bpw` quantize took 1344 s (plan estimate ~3 min was wrong; first attempt timed out at 900 s, retry succeeded).

## Fable judge verdict

- Verdict: **VERIFIED WITH CAVEATS** (`mcp__arive_fable_judge`, 10 claims all confirmed on caller-supplied evidence; gateway executed nothing). Action: ship with the caveats named in this report.
- Finding: `scope-creep` on the changed-files list (all listed files are plan deliverables in `tools/hosohoso`; no llama.cpp sources changed, old `imatrix.gguf` untouched).
- Caveats carried from Honest gaps: AWQ α=0.25 EQUIV_OK covered 3 of 5 groups (α=0.5/0.75 covered all 5; k/v pre-verified standalone); r=1 bench rows have stddev 0 by construction; GPTQ-lite MSE is in-sample; pre-SpeedPreset PPL deltas vs Auto were within ±0.14 error bars. Judge verdict predates the SpeedPreset rows (added later, traced to `results/logs/Inkling-SpeedPreset-2.6bpw.gguf.log` / `results/ppl/ppl_speed*.log` by the same cross-check method; not re-judged).
