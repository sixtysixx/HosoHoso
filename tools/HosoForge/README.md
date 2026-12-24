# hosoforge

`hosoforge` converts a dense transformer GGUF into an exact-reconstruction Mixture-of-Experts (MoE)
GGUF for HosoHoso. The primary target is **Meta Muse Glimmer 1.5** (`muse_glimmer`: 52 layers, 3:1
sliding-window/global hybrid GQA, gated attention, ~1.8B perception encoder); it also auto-detects
Llama 2/3, Qwen 2.5/3, and Mistral dense GGUFs or Hugging Face `config.json`.

Conversion is CPU-only (numpy; optional torch), processes **one transformer layer at a time**,
memory-maps the source, and writes a single unsharded GGUF. At initialization the MoE equals the
dense FFN:

```
FFN_shared(x) + sum_e FFN_e(x) == FFN_dense(x)
```

The shared expert is an **ungated** SwiGLU FFN (`ffn_gate_shexp`, `ffn_up_shexp`,
`ffn_down_shexp`); routed experts hold the remaining neurons, so shared + all routed is exact.
`convert` proves this on F32 weights before quantization or commit.

Inspiration: **[fmoe](https://github.com/rinderdragon0823/fmoe)** — see [credits.md](credits.md).
`hosoforge` is an independent implementation and does not depend on fmoe's API.

## Install and quick start
Python 3.10+ (3.12+ recommended; `uv` preferred). From the repository root:

```sh
uv pip install --python .venv/Scripts/python.exe numpy gguf pytest
# optional editable install (pyproject.toml lives in hosoforge/):
uv pip install --python .venv/Scripts/python.exe -e tools/HosoForge
python -m hosoforge --help
```

Dependencies: `numpy`, `gguf`, optional `torch` (default backend is numpy). No CUDA is needed for
conversion; HosoHoso GPU targets (`sm_120`/`sm_121` Blackwell, `sm_89` Ada, optional peers) apply to
running the result.

The reproducible fixture `examples/tiny/` has 2 layers, hidden 128, FFN 256, hybrid sliding/global
attention, vision tensors and tokenizer metadata. Run it end to end:

```sh
python tools/HosoForge/hosoforge/examples/tiny/build_tiny.py
python -m hosoforge plan --src tools/HosoForge/hosoforge/examples/tiny/tiny.gguf --experts 4 --top-k 2 \
  --calib tools/HosoForge/hosoforge/examples/tiny/calibration.txt --json-out /tmp/plan.json
python -m hosoforge convert --src tools/HosoForge/hosoforge/examples/tiny/tiny.gguf --out /tmp/tiny_moe.gguf \
  --experts 4 --top-k 2 --calib tools/HosoForge/hosoforge/examples/tiny/calibration.txt --skip-vision \
  --report-memory --emit-lora-config /tmp/lora_config.json --json-out /tmp/convert.json
python -m hosoforge prove --src tools/HosoForge/hosoforge/examples/tiny/tiny.gguf --out /tmp/tiny_moe.gguf
python -m hosoforge oracle --out /tmp/tiny_moe.gguf --tokens 16 --compare
python -m hosoforge gguf-check --gguf /tmp/tiny_moe.gguf --prompt "hello"
```

Tests: `python -m pytest tools/HosoForge/tests -q` (or from `tools/HosoForge/`: `python -m pytest -q`).

## Architecture: dense Muse Glimmer to MoE GGUF

1. **Detect** (`arch.py`): validates GGUF metadata and/or HF `config.json`. Muse Glimmer expects
   52 layers, hidden 6656, FFN 19968, 32 query / 2 KV heads, head_dim 128, sliding window 2048 on
   39 layers and global attention on 13 (3:1), RMS eps 1e-5, gated attention and vision
   metadata/tensors. Mock fixtures need `muse-glimmer.mock=true`, `hosoforge.fixture=tiny` or
   `hosoforge_tiny`; malformed layouts raise an actionable `ArchitectureError`. Already-MoE
   sources (routed-expert or router tensors) are rejected.
2. **Calibrate** (`calib.py`): streams a CPU forward pass over 128 `--calib` tokens (or
   `--calib-stats` NPZ/JSON; a deterministic seeded fallback corpus is used when `--calib` is
   absent). Per neuron: frequency `f_j = mean_t I(|a_tj| > tau)`, mean/max magnitude, contribution
   `mu_j * ||W_down[:,j]||`, and a bounded co-activation sketch
   `Q_j = sum_t I(a_tj > tau) * (A_t R)` using a seeded ±1 projection (`--sketch-dim`, default 16).
   No dense `d_ff x d_ff` matrix is built.
3. **Partition** (`partition.py`): extracts the top-frequency `--shared-fraction` (0.10) neurons
   into the shared expert; `--shared-expert-width` overrides it and is aligned upward to the
   32-value block alignment when room permits. Remaining neurons split into `E` balanced experts
   (counts differ by at most 1) with deterministic seeded balanced k-means over L2-normalized
   co-activation + contribution features (`--grouping activation`), or 1-D split by contribution
   (`norm`) / contiguous blocks (`contiguous`). Routed rows pad with zeros to a 32-aligned width.
4. **Router** (`router.py`): `analytical` (default) sets row `e` to the scaled L2-normalized
   centroid of its neurons' output directions in residual space:
   `u_j = W_down[:,j]/||W_down[:,j]||`, `c_e = sum_{j in e} f_j * contrib_j * u_j`,
   `W_gate[e,:] = router_scale * c_e / ||c_e||` (every row norm equals `--router-scale`, the logit
   temperature). `uniform` and `random` are also available.
5. **Utilization** (`utilization.py`): normalized entropy `H_l` over `mean_abs^2` feeds
   `--utilization-budget` (total active-expert slots across layers) via largest remainder clamped
   to `[min_k, max_k]`. Without a budget, `--top-k` is a scalar or per-layer vector. Sliding vs
   global layer type is recorded per layer.
6. **Export** (`convert.py`, `gguf_io.py`): writes one GGUF with `qwen35moe`-compatible metadata
   and tensors, preserving source metadata, non-FFN tensors, tokenizer, vision tensors and optional
   `--mmproj` raw. A temp F32 MoE is proved against the dense source first; on failure it is removed
   and `convert` exits non-zero.
7. **Allocate** (`allocate.py`): under `--budget-bytes`, starts from the proven F32 MoE and
   greedily downgrades the routed expert with the lowest `score / bytes_saved`. The shared expert
   is locked to `--shared-dtype` (default `Q8_0`; also `BF16`, `F16`, `F32`). Block-aligned tiers
   are `Q2_0 < Q4_0 < Q8_0 < F16 < BF16 < F32`. The exact writer size is checked against the
   budget; a JSON manifest and post-quantization drift report are emitted; `--strict-proof` /
   `--max-quant-mse` gates drift.
8. **Verify / oracle** (`prove.py`, `oracle.py`): exact F32 proof and exhaustive `C(E,k)` oracle
   comparison against the configured router.

### `qwen35moe` mapping table
| Dense source | hosoforge MoE output | Shapes (GGUF order) |
| --- | --- | --- |
| `blk.L.ffn_gate.weight` | `blk.L.ffn_gate_shexp.weight` + `blk.L.ffn_gate_exps.weight` | shared `[n_embd, shared_width]`; routed fused `[n_embd, padded_width, E]` |
| `blk.L.ffn_up.weight` | `blk.L.ffn_up_shexp.weight` + `blk.L.ffn_up_exps.weight` | same as gate |
| `blk.L.ffn_down.weight` | `blk.L.ffn_down_shexp.weight` + `blk.L.ffn_down_exps.weight` | shared `[shared_width, n_embd]`; routed `[padded_width, n_embd, E]` |
| (new) | `blk.L.ffn_gate_inp.weight` | router `[n_embd, E]` |

Mixed per-expert dtypes use per-expert tensors `blk.L.ffn_{gate,up,down}_exps.{e}.weight`
(`[n_embd, padded_width]` / `[padded_width, n_embd]`) for that layer instead of the fused tensor.
`ffn_gate_inp_shexp.weight` is omitted because the shared expert is ungated in this layout.

Metadata: `general.architecture=qwen35moe`; `qwen35moe.{block_count, embedding_length,
feed_forward_length, expert_count, expert_used_count, expert_feed_forward_length,
expert_shared_feed_forward_length, expert_shared_count, attention.*, attention.layer_types, rope.*,
context_length, vocab_size}`; `hosoforge.format=hosoforge-moe-v1`, `hosoforge.layout` (JSON),
`hosoforge.top_k`, `hosoforge.vision_tensors`, `hosoforge.mmproj_tensors`,
`hosoforge.skip_vision`, `hosoforge.seed`, dtype fields. Original metadata is retained.

## CLI reference

All subcommands accept `--json-out PATH` and `--seed INT` (default 0). Errors print
`hosoforge: error: <reason>` to stderr and exit 2; `prove` and `gguf-check` exit 1 on a failed
report (JSON is still written).

```sh
python -m hosoforge plan --src MODEL.gguf --experts 8 --top-k 2 \
  --shared-fraction 0.1 --grouping activation --utilization-budget 104 \
  --calib calibration.txt --json-out plan.json

python -m hosoforge convert --src MODEL.gguf --out MODEL-moe.gguf \
  --experts 8 --top-k 2 --shared-fraction 0.1 --router-mode analytical \
  --skip-vision --report-memory --emit-lora-config lora_config.json
# optional: --budget-bytes N --shared-dtype Q8_0 --max-dtype BF16 --strict-proof
#   --max-quant-mse 1e-2 --mmproj MMPROJ.gguf --output-dtype Q8_0 --force
#   --utilization-budget N --min-k N --max-k N --shared-expert-width N
#   --calib-stats FILE --config config.json --save-calib-stats FILE --allocation-out FILE

python -m hosoforge prove --src MODEL.gguf --out MODEL-moe.gguf --json-out proof.json
python -m hosoforge oracle --out MODEL-moe.gguf --tokens 128 --compare --json-out oracle.json
python -m hosoforge allocate --out MODEL-moe.gguf --budget-bytes 18000000000 \
  --shared-dtype Q8_0 --strict-proof --json-out allocation.json
python -m hosoforge gguf-check --gguf MODEL-moe.gguf --prompt "hello" --json-out check.json
```

### Sample JSON outputs

```json
{"format": "hosoforge.plan.v1", "experts": 8, "top_k_sum": 104,
 "layers": [{"layer": 0, "layer_type": "sliding", "shared_width": 1984,
             "expert_counts": [2248, 2248, 2248, 2248, 2248, 2248, 2248, 2248],
             "padded_width": 2272, "top_k": 2, "entropy": 0.97,
             "expert_scores": [12.3, 11.8], "router_row_norm": 1.0}],
 "memory": {"peak_rss_mib": 210.4, "peak_live_ffn_mib": 1600.0, "max_live_layers": 1}}
```

```json
{"format": "hosoforge.convert.v1", "output": "MODEL-moe.gguf", "output_bytes": 18000000000,
 "proof": {"passed": true, "aggregate": {"max_abs_err": 2e-17, "rel_err": 6e-16}},
 "allocation": {"total_bytes": 17990000000, "budget_bytes": 18000000000,
                "shared_dtype": "Q8_0", "dtype_histogram": {"Q8_0": 20, "Q4_0": 16},
                "drift": {"mse": 1.2e-5, "max_abs_err": 0.004, "cosine_similarity": 0.9999}},
 "lora_config": "lora_config.json",
 "memory": {"peak_live_ffn_mib": 3200.0, "max_live_layers": 1}}
```

`proof.json`: `passed`, `structural_errors`, `aggregate` (`max_abs_err`, `rel_err`, `mse`,
`cosine_similarity`), per-layer entries `{layer, max_abs_err, rel_err, mse, cosine_similarity,
passed}`. `oracle.json`: per-layer `{oracle:{mse,cosine_similarity},
analytical:{mse,cosine_similarity}, relative_gap_pct, top_k_agreement:{exact_match,jaccard},
combinations, runtime_ms}` plus `aggregate` and `runtime_ms`. `allocation.json`: `budget_bytes`,
`total_bytes`, `within_budget`, `shared_bytes`, `routed_bytes`, `shared_dtype`,
`dtype_histogram`, `tiers`, `layers[*].shared{dtype,width,elements,bytes}`,
`layers[*].experts[*]{expert,dtype,count,padded_width,elements,bytes,score}`,
`layers[*].tensor_layout` (`fused`/`per_expert`), `drift`, `memory`.

### Guarantees

- **Exact proof**: float64 dense FFN vs shared + all routed experts on seeded hidden states (default 8 samples, `--tol 1e-6`, `--rtol 1e-5`), plus shared width + routed counts == dense FFN width check.
- **Post-quant drift**: quantized MoE (all experts active) vs proven F32 MoE per layer and aggregate (MSE, max abs error, cosine). `--strict-proof` fails without touching input when aggregate or any layer MSE exceeds `--max-quant-mse`.
- **Oracle**: exhaustively evaluates each `C(E,k_l)` routed subset per token on seeded hidden states (shared + selected vs shared + all). `--compare` reports router MSE/cosine, relative gap `(analytical_mse - oracle_mse) / oracle_mse`, exact top-k agreement, Jaccard, and per-layer runtime; `--max-combinations` defaults to 50000.
- **Determinism**: seeds propagate to sketch, k-means, router, proof/oracle and drift samples; identical inputs and `--seed` produce byte-identical output.
- **LoRA sidecar**: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["ffn_gate_inp"]`, router tensor names for all layers. Training is not implemented.

## Worked example: Meta Muse Glimmer 1.5

Validated here on `examples/tiny/`; a full 30B conversion was not run (no Muse BF16 GGUF present).
Expected sizing for the 29.6–30B dense model (~20.7B FFN params, ~1.8B vision):

| Item | Estimate |
| --- | --- |
| Dense BF16 source GGUF | ~59–60 GB text + ~3.6 GB vision |
| Exact F32 proof temp in output dir | ~112–120 GB (32-bit text weights + raw copies) |
| Final MoE GGUF (`--budget-bytes 18000000000`) | <= 18 GB, single file |
| Peak disk staging | source + F32 temp + quantized temp, roughly **~200 GB free** |
| Peak RAM (streaming) | ~1.6 GB dense F32 layer + ~3–4 GB buffers; allow 16–32 GB RAM |

```sh
python -m hosoforge plan --src models/Muse-Glimmer-1.5-30B-BF16.gguf --experts 8 --top-k 2 \
  --shared-fraction 0.1 --grouping activation --utilization-budget 104 \
  --calib data/calibration/muse.txt --json-out plan.json
python -m hosoforge convert --src models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --out models/Muse-Glimmer-1.5-30B-MoE8.gguf --experts 8 --top-k 2 \
  --shared-fraction 0.1 --router-mode analytical --skip-vision \
  --calib data/calibration/muse.txt --budget-bytes 18000000000 \
  --shared-dtype Q8_0 --max-dtype BF16 --strict-proof --max-quant-mse 1e-2 \
  --mmproj models/mmproj-Muse-Glimmer-1.5-30B.gguf --report-memory \
  --emit-lora-config lora_config.json --json-out convert.json
python -m hosoforge prove --src models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --out models/Muse-Glimmer-1.5-30B-MoE8.gguf --json-out proof.json
python -m hosoforge oracle --out models/Muse-Glimmer-1.5-30B-MoE8.gguf --tokens 128 \
  --compare --json-out oracle.json
python -m hosoforge gguf-check --gguf models/Muse-Glimmer-1.5-30B-MoE8.gguf --prompt "hello"
```

`--skip-vision` is the default for `muse_glimmer`. Vision tensors (`vision.*`, `clip.*`,
`mmproj.*`) are copied byte-for-byte, never enter FFN partitions or expert/per-expert dtype
allocation, and are never re-quantized. Their fixed raw bytes are part of the full-file
`--budget-bytes` envelope (see `fixed_overhead_bytes` in the manifest). `--mmproj` additionally
copies a projector GGUF's tensors and `clip.*`/`mmproj.*`/`vision.*` metadata. Quantized source
checkpoints still stage the F32 proof temp because proof uses dequantized F32 initialization weights.

## HosoHoso integration guide

```sh
# Pack conversion and verification (.hosohoso); add --mmproj for a separate projector,
# or --no-vision for a text-only pack.
python3 tools/HosoBuild/convert.py --gguf models/Muse-Glimmer-1.5-30B-MoE8.gguf \
  --out models/Muse-Glimmer-1.5-30B-MoE8.hosohoso
python3 tools/HosoBuild/convert.py --verify models/Muse-Glimmer-1.5-30B-MoE8.hosohoso \
  --gguf models/Muse-Glimmer-1.5-30B-MoE8.gguf

# GGUF compression (use a BF16/F32 source; --dry-run allocates only)
uv run --with numpy --with gguf python tools/HosoCompress/auto_compress.py \
  --model models/Muse-Glimmer-1.5-30B-MoE8.gguf --out models/Muse-Glimmer-1.5-30B-MoE8-c.gguf \
  --target-bpw 2.6 --calibration data/calibration/muse.txt --dry-run

# Abliteration (run before lossy allocation, on BF16/F16/F32 targets)
python3 tools/HosoNuke/abliterate.py \
  --model models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --out models/Muse-Glimmer-1.5-30B-abliterated.gguf \
  --direction data/abliteration/qwen4_refusal_dirs.npy --arch muse-glimmer
# Oathburn is an external stage invoked only with tools/HosoBuild/convert.py --uncensor oathburn.

# Fine-tuning (HF snapshot, not GGUF); see the LoRA guide below.
python3 tools/HosoFinetune/train_knowledge.py \
  --model <HF-MoE-snapshot> --train data/router_train.jsonl --out runs/muse-router \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 --max-steps 2000 \
  --export-dir runs/muse-router-merged

# Benchmarking and evaluation
bin/hosohoso-bench --quality --model models/Muse-Glimmer-1.5-30B-MoE8.hosohoso
bin/hosohoso-probe --help
python3 tools/HosoBench/benchmarks/run_benchmarks.py --help
for bench in ifeval ifbench mmlu_pro arc_agi_2 humaneval; do
  python3 tools/HosoBench/scripts/eval_suite.py --bench "$bench" --limit 50 --tag muse-moe
done

# Serving (config schema v2; kv: fp16, int8, nvfp4, q4_0, fp8, k8v4, k8v5)
bin/hosohoso serve --config hosohoso_config.json
```

Example v2 entry:

```json
{"version": 2,
 "server": {"host": "127.0.0.1", "port": 8099, "allowed-host": ["localhost"]},
 "engine": {"max-context": 1048576, "kv": "int8", "vram-reserve-mib": 2048},
 "models": [{"model": "models/Muse-Glimmer-1.5-30B-MoE8.hosohoso",
             "alias": "Muse-Glimmer-1.5-MoE8", "vision": "dynamic",
             "max-running": 1, "kv": "int8"}]}
```

Backend note: `serve/engine/gguf_model.py` allowlists GGUF architectures `nemochonk`,
`nemotron_h`, `nemotron_h_moe`, `nemotron_h_omni`, `muse-glimmer`, `gemma4` (not `qwen35moe`).
The C++ registry already has `qwen35moe` and `muse_glimmer` (`engine/cmake/models.cmake`; do not add
ids). The output declares `general.architecture=qwen35moe` with an ungated shared expert (no
`ffn_gate_inp_shexp.weight`); stock HosoHoso qwen35moe loaders that concatenate that gate into
the router need the documented mapping (ungated shared, or a unit gate) before native pack
serving. For GGUF/llama.cpp serving, use a llama.cpp build with this layout or add the mapping;
`gguf-check` validates the file independently.

## LoRA router fine-tune guide

`convert --emit-lora-config PATH` writes `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, router-only
adapters (`ffn_gate_inp`) for every layer, recommending ~2,048 samples to close the
analytical-to-oracle gap from `oracle --compare`. Training is not implemented by hosoforge.

To use it with `tools/HosoFinetune/train_knowledge.py` (PEFT LoRA on an HF checkpoint):

1. Export/reconstruct an HF MoE snapshot whose router maps to `blk.L.ffn_gate_inp`.
2. Pass `--lora-r 16 --lora-alpha 32 --lora-dropout 0.05`.
3. `train_knowledge.py` selects targets via `generic_lora_targets(model)` / arch helpers /
   `all-linear`; restrict targets to the router list from `lora_config.json`
   (`target_modules`/`target_tensors`) with a thin wrapper or local hook so only router
   projections train across all layers.
4. Supervise router top-k against oracle selections (`oracle --compare`; ~2k samples), merge via
   `--export-dir`, convert back to GGUF, then re-run `gguf-check` and `oracle --compare`.

## Memory, streaming, and tests

- Source reads are `mmap`/chunked; generated tensors flow through a single-layer payload cache. `--report-memory` records `peak_rss_mib`, `peak_live_ffn_mib`, `max_live_layers`; tests assert `max_live_layers == 1` (`MemoryTracker.layer_ffn` marks each layer's live FFN bytes).
- Tiny fixture files: `tools/HosoForge/hosoforge/examples/tiny/{tiny.gguf,config.json,calibration.txt}` (built by `build_tiny.py`). Full 30B BF16 conversion needs ~200 GB free staging disk even for <= 18 GB output because of the exact F32 proof temp.
- `hosoforge/tests/` covers auto-detection (including the real 52-layer Muse topology), calibration streaming, balanced k-means capacity/determinism, router modes, entropy utilization, proof pass and corruption loud-fail, convert proof-gate cleanup, oracle `--compare`, allocation round-trip and strict budget/proof gates, one-layer peak memory, vision preservation/mmproj, GGUF metadata/tensors, CLI end-to-end, and LoRA config. Optional `llama.cpp` and `hosohoso-bench` smoke tests skip when binaries are absent.
- Tooling note: ARIVE MCP status was checked at runtime (sh/search usable; LSP/DAP downstreams unavailable). Execution and verification ran locally with Python 3.12, numpy, gguf and pytest. A full 30B Muse source and `llama.cpp` binaries are not present here, so those checks were not run; `hosohoso-bench --help` smoke passed.
