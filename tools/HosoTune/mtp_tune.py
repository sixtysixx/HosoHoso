#!/usr/bin/env python3
"""MTP speculative decoding tuning: sweeps --spec-draft-n-max N (2..5).

Runs llama-cli with --spec-type draft-mtp for each N on the quantized model,
parses generation throughput from the timing summary, and reports the best N.

Usage:
  python tools/HosoTune/mtp_tune.py --model model.gguf --llama-dir ./llama \
      [--prompt 512] [--tokens 128] [--draft-min 2] [--draft-max 5]
"""

from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys

_TPS_RE = re.compile(r"([\d.]+) tokens per second")


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r


def parse_metrics(out: str):
    tps = [float(m) for m in _TPS_RE.findall(out)]
    return tps[-1] if tps else None


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama-dir", default="./llama")
    ap.add_argument("--prompt", default="512", help="prompt tokens")
    ap.add_argument("--tokens", dest="gen", default="128", help="tokens to generate")
    ap.add_argument("--draft-min", type=int, default=2)
    ap.add_argument("--draft-max", type=int, default=5)
    ap.add_argument(
        "--extra-args",
        default="-no-cnv",
        help="extra llama-cli args (space-separated, default: '-no-cnv')",
    )
    args = ap.parse_args()

    exe = os.path.join(args.llama_dir, "llama-cli.exe")
    extra = args.extra_args.split() if args.extra_args else []
    results = {}
    for n in range(args.draft_min, args.draft_max + 1):
        cmd = [
            exe,
            "-m",
            args.model,
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            str(n),
            "-p",
            args.prompt,
            "-n",
            args.gen,
            "-ngl",
            "99",
        ] + extra
        r = run(cmd)
        text = r.stdout + r.stderr
        if r.returncode != 0:
            print(f" N={n}: FAILED (rc={r.returncode}) {text.strip()[-200:]}")
            results[n] = {"error": text.strip()[-200:]}
            continue
        tps = parse_metrics(text)
        results[n] = {"tps": tps}
        print(f" N={n}: {tps:.1f} t/s" if tps else f" N={n}: no throughput parsed")

    ok = {n: v for n, v in results.items() if v.get("tps")}
    if ok:
        best = max(ok, key=lambda n: ok[n]["tps"])
        print(f"BEST draft-n-max: {best} ({ok[best]['tps']:.1f} t/s)")
        print(
            json.dumps(
                {
                    "best_draft_n_max": best,
                    **ok[best],
                    "results": {str(k): v for k, v in results.items()},
                },
                indent=2,
            )
        )
    else:
        print(
            json.dumps({"results": {str(k): v for k, v in results.items()}}, indent=2)
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
