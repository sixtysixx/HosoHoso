"""Run the benchmark suite in order for one model tag.

    python scripts/run_benchmarks.py --tag baseline --model inkling-abliterated-baseline
    python scripts/run_benchmarks.py --tag iq4xs_screen --model inkling-iq4xs --limit 100

Each benchmark runs in its own process (IFEval and IFBench both ship an
`evaluation_lib`), and a failure is recorded without stopping the rest.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("C:/Users/sixxx/Documents/development/inkling2mini-lora/.venv/Scripts/python.exe")

BENCHES = ("ifeval", "ifbench", "mmlu_pro", "arc_agi_2")
SCREEN_LIMITS = {"ifeval": 100, "ifbench": 100, "mmlu_pro": 200, "arc_agi_2": 40}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bench", nargs="*", default=list(BENCHES))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--screen", action="store_true", help="use the plan's fixed subsets")
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    args = parser.parse_args()

    status = {}
    for bench in args.bench:
        limit = SCREEN_LIMITS[bench] if args.screen else args.limit
        cmd = [str(PYTHON), str(ROOT / "scripts" / "eval_suite.py"),
               "--bench", bench, "--tag", args.tag, "--model", args.model,
               "--base-url", args.base_url]
        if limit:
            cmd += ["--limit", str(limit)]
        print(f"[run] {bench} limit={limit}", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT)
        status[bench] = "ok" if proc.returncode == 0 else f"exit {proc.returncode}"
        print(f"[run] {bench} -> {status[bench]}", flush=True)

    out = ROOT / "results" / f"{args.tag}_status.json"
    out.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    return 0 if all(v == "ok" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
