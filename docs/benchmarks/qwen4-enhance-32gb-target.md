# Qwen4-35B-A3B 32 GB Target Profile & 512K Vision Smoke

Phase 2 engineering changes, hardware-probe JSON outputs, memory-floor
invariants, and the 512K-context + vision smoke verification for running
`Qwen4-35B-A3B-FT-DARE-4bit`
(`models/Qwen4-35B-A3B-FT-DARE-4bit.hosohoso`, 33.91 GiB,
`36,410,569,519` bytes) under a constrained **32 GB host RAM target**
profile on a single RTX 4080 SUPER (`16 GiB` VRAM).

Companion ablation doc:
[`qwen4-enhance-ablation-4080s.md`](qwen4-enhance-ablation-4080s.md).

## Run metadata

- Engine: HosoHoso `v0.7.2` (`Release`, `sm_89`).
- Git revision: `d4d545f03ae2e2ea8ec2b0ec24c857474f787b72` (`d4d545f03a-dirty`, unstaged Phase 2 C++ edits below).
- Host GPU: NVIDIA GeForce RTX 4080 SUPER (`16376 MiB` nvidia-smi / `16375 MiB` CUDA, `sm_89`, power limit `368.00 W`).
- Drivers / CUDA: driver `617.42`, CUDA driver `13.4`, toolkit `13.5.37`.
- Host CPU/RAM: AMD64 (24 logical CPUs), `63.1 GiB` physical RAM (`64,598 MiB`); 32 GB target simulated via `--resident-budget-gib 8 --checkpoint-pool-mib 2048 --ram-reserve-mib 2048`.
- OS: Windows 11 (`10.0.26100`).
- Raw local artifacts (not committed): `C:/tmp/smoke_512k_vision_32gb/` (`run.sh`, `run_gen.py`, `engine.log`, `stderr.log`, `stderr_gen.log`), `C:/tmp/probe_{k8v4,k8v5,int8}.out`.

## Phase 2 C++ changes & preserved invariants

Unstaged changes across `engine/` (`10 files, +125 -31`) reuse
`engine/src/platform/memory.cpp` (`total_physical_memory()`,
`host_available_memory()`, `available_memory()`) and existing `cuda`
device metadata with no config schema change (`CONFIG_VERSION = 2`):

- **`--ple-row-cache auto`** (`options.hpp`, `flags.cpp`, `cli/options.cpp`, `load/vision.cpp`):
  - Encodes `auto` as sentinel `-1` (`0` disables, default `1 << 20`).
  - Resolves against `hosohoso::platform::total_physical_memory()` with threshold **`k36GiB = 36ull << 30`**:
    - `total_ram > 0 && total_ram <= 36 GiB` -> **`2,000,000` rows** (`~172 MiB` at 90 B/row) for 32 GB-class hosts.
    - `total_ram > 36 GiB` (or unknown `0`) -> **`4,000,000` rows** (`~343 MiB` at 90 B/row).
  - Logs `ple-row-cache auto: total_ram=%.1f GiB -> %lld rows`.
- **`hosohoso-probe --json`** (`probe_report.hpp`, `probe_report.cpp`, `probe_main.cpp`):
  - Parses `vram_total_mib`, `vram_free_mib`, and `cc` from probe `gpu` lines.
  - Emits one trailing JSON summary line containing VRAM, host RAM, CUDA arch, expert placement, KV format, context ceiling, and `"nvme_bw_note":"direct_decode_supported"`.
- **Decode hot-path fixes** (`expert_dispatch.{hpp,cpp}`, `layer.cpp`):
  - Replaced O(n²) duplicate-expert scan in `expert_pool_dispatch_multi()` with reusable `seen_first` / `seen_count` scratch vectors cleared only for touched expert IDs.
  - Split `quantize_q8_K` / `quantize_q8_0` in `moe_shared()` into `need_q8k` / `need_q8_0` so only the required activation quantization runs when a shared projection is not native.
- **Unchanged safety floors** (`engine/src/models/qwen4exp/load/resident_load.cpp`):
  - **DirectDecode headroom floor**: `cache_keep = 512ull << 20` (`512 MiB` above `plan_reserve`, line 95) when `src.direct_decode_active()`.
  - **Pin runtime reserve**: `kPinRuntimeReserve = 1024ull << 20` (`1024 MiB`, line 108) clamping `pin_lim` when `o.resident_pin && src.direct_decode_active() && room < complement`.
  - Both floors were intentionally kept unchanged pending dedicated 32 GB hardware ABBA measurement.
  - `FileExpertSource::DirectDecode` (`engine/src/core/expert_source.cpp:230-235`) uses `kSlots = 48`, `kMaxPrefetchInflight = 2`, and `kAdaptWorkers = 8`.

## `hosohoso-probe --json` outputs (RTX 4080 SUPER)

Verbatim trailing JSON lines emitted by `hosohoso-probe --json` at `--max-context 262144`:

| KV | JSON output |
| --- | --- |
| `k8v4` | `{"vram_total_mib":16375,"vram_free_mib":608,"ram_total_mib":64598,"ram_avail_mib":50656,"cuda_arch":"8.9","experts":"experts 4080 SUPER 6362 / RAM rest","kv":"k8v4","context":262144,"nvme_bw_note":"direct_decode_supported"}` |
| `k8v5` | `{"vram_total_mib":16375,"vram_free_mib":617,"ram_total_mib":64598,"ram_avail_mib":50637,"cuda_arch":"8.9","experts":"experts 4080 SUPER 6356 / RAM rest","kv":"k8v5","context":262144,"nvme_bw_note":"direct_decode_supported"}` |
| `int8` | `{"vram_total_mib":16375,"vram_free_mib":627,"ram_total_mib":64598,"ram_avail_mib":50661,"cuda_arch":"8.9","experts":"experts 4080 SUPER 6356 / RAM rest","kv":"int8","context":262144,"nvme_bw_note":"direct_decode_supported"}` |

## 512K + vision + 32 GB RAM-budget smoke

Command executed via `C:/tmp/smoke_512k_vision_32gb/run.sh` (lifecycle/VRAM probe) and `C:/tmp/smoke_512k_vision_32gb/run_gen.py` (generation check):

```bash
bin/hosohoso.exe \
  --model models/Qwen4-35B-A3B-FT-DARE-4bit.hosohoso \
  --kv nvfp4 \
  --max-context 524288 \
  --vision \
  --spec 8 \
  --ple-row-cache auto \
  --resident-cpu-experts \
  --resident-budget-gib 8 \
  --checkpoint-pool-mib 2048 \
  --ram-reserve-mib 2048 \
  --serve
```

### Observed startup & memory accounting

| Metric | `run.sh` (`stderr.log` / `engine.log`) | `run_gen.py` (`stderr_gen.log`) |
| --- | -------------------------------------: | ------------------------------: |
| `PCIe probe` (H2D) | `26.8 GB/s` (`pcie_frac 0.55`) | `26.8 GB/s` (`pcie_frac 0.55`) |
| `ple-row-cache auto` | `total_ram=63.1 GiB -> 4000000 rows` | `total_ram=63.1 GiB -> 4000000 rows` |
| Token embedding | `Q4_K`, `273 MiB` mapped (`9.0 MiB` / `8192` rows VRAM) | same |
| `hc8` + native projections | `162` matrices (`347 MiB` copies / `360 MiB` VRAM), `250` proj (`753.75 MiB`) | same |
| Vision encoder staging | `864 MiB` pinned (`borrows up to 3.53 GiB` slots, `1.2 s`) | same |
| MTP draft layer (`512K`) | `633 MiB` VRAM (`experts 216, dense 42`), `116.5 MiB` head | same |
| Expert cache auto | `11.53 GiB` free -> **`6315` slots** (`10.41 GiB`, `62%` of `16.9 GiB`) | `11.54 GiB` free -> **`6321` slots** (`10.42 GiB`, `62%`) |
| Elastic KV (`nvfp4`, `512K`) | `4096` cells backed; `3.58 GiB` (`2172` slots) lendable; `kv_room=3,846,176,768` | same (`min_chunk_slots=413`) |
| Resident RAM tier (`8 GiB` cap) | `8.00 GiB` pinned (`6.47 GiB` complement + `721/6315` lendable slots, `208` swap places / `351 MiB`, `8.22 GB` read in `5 s`) | `8.00 GiB` pinned (`6.46 GiB` complement + `727/6321` lendable slots, `5 s`) |
| Free VRAM (loaded / `engine.log`) | `677 MiB` / `613 MiB` | `667 MiB` (loaded) |
| Free host RAM after load | — | `37.47 GiB` (of `63.1 GiB` host) |
| Ready line | `READY 524288 stop` (`elastic_kv_ceiling=524288`) | — |

### Generation & caveat notes

- **Generation smoke (`run_gen.py`)**: prompt `15` tokens (`81 ms`, `184.5 tok/s`), generated `64` tokens (`289 ms`, **`221.6 tok/s`**), MTP drafts accepted **`51 of 60`** (`85.0%`), `1` checkpoint, elastic KV grew to `3536` backed cells (`+2 MiB`, cache `6321 -> 6196` slots in `13.2 ms`), decode expert cache hit rate **`85.3%`** (`20203 / 23680` lookups).
- **`run.sh` `VRAM\n` command caveat**: `run.sh` sent `VRAM\n` without passing `--vram-elastic`, so `engine.log` recorded `ERR VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)`. Re-run with `--vram-elastic` to test interactive `VRAM` reporting.
- **Simulation limit**: On the `63.1 GiB` host, `ple-row-cache auto` selected the `4,000,000`-row tier (`> 36 GiB`). Real 32 GB physical RAM hardware (`<= 36 GiB`) will take the `2,000,000`-row branch and should be re-checked with `DirectDecode` SSD fallback active (since only `721–727` of `6315–6321` lendable prompt slots fit in the `8 GiB` RAM budget).
- **Video decode note**: `VIDEO off no FFmpeg libraries found` (`avformat-63..60.dll` absent); image vision staging succeeded.
- **Host RAM footprint estimate for 32 GB systems**: `8.00 GiB` pinned experts + `2.0 GiB` checkpoint pool + `0.17 GiB` PLE cache (`2M` rows) + `0.84 GiB` pinned vision encoder + `0.27 GiB` mapped embeddings ≈ **`11.3 GiB`** model RAM (`~20.7 GiB` left for OS, runtime reserve, DirectDecode ring, and page cache on a 32 GB host).
