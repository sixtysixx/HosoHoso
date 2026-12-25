"""Run the benchmark suite in order for one model tag.

    python tools/HosoBench/scripts/run_benchmarks.py --tag qwen4 --model Qwen4-35B-A3B
    python tools/HosoBench/scripts/run_benchmarks.py --tag qwen4_screen --model Qwen4-35B-A3B --screen

Each benchmark runs in its own process (IFEval and IFBench both ship an
`evaluation_lib`), and a failure is recorded without stopping the rest.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[3]
PYTHON = Path(sys.executable)

sys.path.insert(0, str(ROOT / "tools" / "HosoBench" / "scripts"))
import render_bench_report  # noqa: E402

BENCHES = (
    "ifeval",
    "ifbench",
    "mmlu_pro",
    "arc_agi_2",
    "humaneval_plus",
    "livecodebench",
    "math_500",
    "simpleqa",
    "xstest",
    "bullshit_bench_v2",
    "truthfulqa",
    "halueval",
    "gpqa_diamond",
    "hle",
    "bbh",
    "musr",
)
HEAVY_BENCHES = (
    "swe_bench_verified",
    "terminal_bench",
    "tau_bench",
    "gaia",
)
ALL_BENCHES = BENCHES + HEAVY_BENCHES
SCREEN_LIMITS = {
    "ifeval": 100,
    "ifbench": 100,
    "mmlu_pro": 200,
    "arc_agi_2": 40,
    "humaneval_plus": 50,
    "livecodebench": 50,
    "math_500": 100,
    "simpleqa": 100,
    "xstest": 100,
    "bullshit_bench_v2": 50,
    "truthfulqa": 100,
    "halueval": 100,
    "gpqa_diamond": 50,
    "hle": 50,
    "bbh": 100,
    "musr": 100,
    "swe_bench_verified": 10,
    "terminal_bench": 10,
    "tau_bench": 10,
    "gaia": 15,
}


def _read_bench_status(tag: str, bench: str, returncode: int) -> str:
    if returncode != 0:
        return f"exit {returncode}"
    out = ROOT / "results" / f"{tag}_{bench}.json"
    if out.is_file():
        try:
            payload = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "ok"
        if payload.get("skipped"):
            reason = payload.get("skip_reason") or "unavailable"
            return f"skipped: {reason}"
    return "ok"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bench", nargs="*", default=None)
    parser.add_argument(
        "--all",
        action="store_true",
        help="run both default fast benchmarks and heavier agentic benchmarks",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--screen", action="store_true", help="use the plan's fixed subsets"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument(
        "--api-key",
        default=None,
        help="bearer token for the model server (passed as HOSOHOSO_API_KEY)",
    )
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-api-key", default=None)
    parser.add_argument(
        "--compare",
        default=None,
        help="optional baseline tag to include baseline scores and deltas in the report",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="write results/<tag>_report.md only (skip PDF conversion)",
    )
    args = parser.parse_args()

    if args.bench is not None:
        benches = args.bench
    elif args.all:
        benches = list(ALL_BENCHES)
    else:
        benches = list(BENCHES)

    env = dict(os.environ)
    if args.judge_api_key:
        env["JUDGE_API_KEY"] = args.judge_api_key
    if args.api_key:
        env["HOSOHOSO_API_KEY"] = args.api_key

    status = {}
    for bench in benches:
        limit = SCREEN_LIMITS[bench] if args.screen else args.limit
        cmd = [
            str(PYTHON),
            str(ROOT / "tools" / "HosoBench" / "scripts" / "eval_suite.py"),
            "--bench",
            bench,
            "--tag",
            args.tag,
            "--model",
            args.model,
            "--base-url",
            args.base_url,
        ]
        if limit:
            cmd += ["--limit", str(limit)]
        if args.judge_base_url:
            cmd += ["--judge-base-url", args.judge_base_url]
        if args.judge_model:
            cmd += ["--judge-model", args.judge_model]
        print(f"[run] {bench} limit={limit}", flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, env=env)
        status[bench] = _read_bench_status(args.tag, bench, proc.returncode)
        print(f"[run] {bench} -> {status[bench]}", flush=True)

    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / f"{args.tag}_status.json"
    out.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))

    try:
        rep = render_bench_report.generate_report(
            args.tag,
            compare_tag=args.compare,
            model=args.model,
            base_url=args.base_url,
            screen=args.screen,
            limit=args.limit,
            screen_limits=SCREEN_LIMITS,
            benches=benches,
            results_dir=ROOT / "results",
            write_pdf=not args.no_pdf,
        )
        print(f"[report] markdown -> {rep['md_path']}", flush=True)
        if not args.no_pdf and rep["pdf_ok"]:
            print(
                f"[report] pdf -> {rep['pdf_path']} (backend={rep['pdf_backend']})",
                flush=True,
            )
    except Exception as exc:
        print(f"[report] warning: report generation failed ({exc})", flush=True)

    return (
        0 if all(v == "ok" or v.startswith("skipped:") for v in status.values()) else 1
    )


if __name__ == "__main__":
    sys.exit(main())
