#!/usr/bin/env python3
"""Runtime tuning suite: benchmarks llama-bench flag combinations on a GGUF pack.

Sweeps inference flag combinations and reports prompt-processing (pp) and
token-generation (tg) throughput per config:
  -fa on|off          flash attention
  -ctk/-ctv q8_0      KV cache quantization
  -ub N               physical batch size
  -lzm on|off         lazy mode (PLE n-gram shard loading)

Usage:
  python tools/HosoTune/runtime_tune.py --model model.gguf --llama-dir ./llama \
      [--context 2048] [--reps 3] [--ub 512,2048] [--extra "--lazy-mode off"]
"""

from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
HERE = os.path.dirname(os.path.abspath(__file__))
HOSOHOSO_ROOT = os.path.dirname(HERE)
if HOSOHOSO_ROOT not in sys.path:
    sys.path.insert(0, HOSOHOSO_ROOT)
from HosoHelper.llama import llama_tool


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  failed (rc={r.returncode}): {r.stderr.strip()[-200:]}")
        return None
    return r.stdout


def bench(llama_dir, model, cfg, context, reps, extra):
    exe = llama_tool(llama_dir, "llama-bench")
    cmd = (
        [
            exe,
            "-m",
            model,
            "-d",
            str(context),
            "-p",
            "512",
            "-n",
            "128",
            "-r",
            str(reps),
            "-o",
            "json",
        ]
        + extra
        + cfg
    )
    out = run(cmd)
    if out is None:
        return None
    try:
        bench = json.loads(out[out.index("[") :])
        pp = next((b["avg_ts"] for b in bench if b.get("n_prompt", 0) > 0), None)
        tg = next((b["avg_ts"] for b in bench if b.get("n_gen", 0) > 0), None)
        return {"pp_tps": pp, "tg_tps": tg}
    except Exception as e:
        print(f"  parse error: {e}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama-dir", default="./llama")
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--ub",
        default="512,2048",
        help="comma-separated -ub values to sweep (default: 512,2048)",
    )
    ap.add_argument(
        "--extra",
        default="",
        help="extra args passed to every llama-bench run (e.g. '--lazy-mode off')",
    )
    args = ap.parse_args()

    extra = args.extra.split() if args.extra else []
    configs = [
        [],
        ["-fa", "on"],
        ["-ctk", "q8_0", "-ctv", "q8_0"],
        ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"],
        ["-fa", "on", "-lzm", "off"],
        ["-fa", "on", "-lzm", "off", "-ctk", "q8_0", "-ctv", "q8_0"],
    ]
    for ub in [u for u in args.ub.split(",") if u]:
        configs.append(["-fa", "on", "-ub", ub])

    results = []
    for cfg in configs:
        r = bench(args.llama_dir, args.model, cfg, args.context, args.reps, extra)
        label = " ".join(cfg) or "(baseline)"
        if r and r["pp_tps"] and r["tg_tps"]:
            print(f"  {label}: pp {r['pp_tps']:.1f} t/s, tg {r['tg_tps']:.1f} t/s")
            results.append({"config": cfg, **r})
        else:
            print(f"  {label}: failed")

    best_tg = max(
        (r for r in results if r["tg_tps"]), key=lambda r: r["tg_tps"], default=None
    )
    best_pp = max(
        (r for r in results if r["pp_tps"]), key=lambda r: r["pp_tps"], default=None
    )
    if best_tg:
        print(f"BEST tg: {' '.join(best_tg['config'])} ({best_tg['tg_tps']:.1f} t/s)")
    else:
        print("BEST tg: none")
    if best_pp:
        print(f"BEST pp: {' '.join(best_pp['config'])} ({best_pp['pp_tps']:.1f} t/s)")
    else:
        print("BEST pp: none")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
