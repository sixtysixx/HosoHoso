"""Summarize benchmark results into the report's table and verdict.

python tools/HosoBench/scripts/summarize.py --baseline baseline --candidate iq4xs
"""

from __future__ import annotations

import argparse
import json
import random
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
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT / "tools" / "HosoBench" / "scripts"))
from eval_helpers import wilson  # noqa: E402

BENCHES = {
    "ifeval": "IFEval",
    "ifbench": "IFBench",
    "mmlu_pro": "MMLU-Pro",
    "arc_agi_2": "ARC-AGI-2",
}


def load(tag: str, bench: str) -> dict | None:
    path = RESULTS / f"{tag}_{bench}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def hits(result: dict, bench: str) -> list[bool]:
    if bench == "ifbench":
        return [bool(i["loose"]) for i in result["items"]]
    if bench == "ifeval":
        return [bool(i["correct"]) for i in result["items"]]
    return [bool(i["correct"]) for i in result["items"]]


def paired_delta(
    base: list[bool], cand: list[bool], draws: int = 5000, seed: int = 0
) -> dict:
    n = min(len(base), len(cand))
    if n == 0:
        return {"n": 0}
    rng = random.Random(seed)
    diffs = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(cand[i] - base[i] for i in idx) / n)
    diffs.sort()
    point = sum(cand[i] - base[i] for i in range(n)) / n
    return {
        "n": n,
        "delta": point,
        "ci95": [diffs[int(0.025 * draws)], diffs[int(0.975 * draws)]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--candidate", default="iq4xs")
    args = parser.parse_args()

    rows = {}
    base_acc = []
    cand_acc = []
    for bench in BENCHES:
        b = load(args.baseline, bench)
        c = load(args.candidate, bench)
        row: dict = {"bench": bench}
        if b:
            k = sum(hits(b, bench))
            row["baseline"] = {
                "k": k,
                "n": b["total"],
                "acc": k / b["total"],
                "wilson": wilson(k, b["total"]),
            }
            base_acc.append(k / b["total"])
        if c:
            k = sum(hits(c, bench))
            row["candidate"] = {
                "k": k,
                "n": c["total"],
                "acc": k / c["total"],
                "wilson": wilson(k, c["total"]),
            }
            cand_acc.append(k / c["total"])
        if b and c:
            row["paired"] = paired_delta(hits(b, bench), hits(c, bench))
        rows[bench] = row

    summary: dict = {"rows": rows}
    if len(base_acc) == 4:
        summary["baseline_aggregate"] = sum(base_acc) / 4
    if len(cand_acc) == 4:
        summary["candidate_aggregate"] = sum(cand_acc) / 4

    verdict = "inconclusive"
    if "baseline_aggregate" in summary and "candidate_aggregate" in summary:
        agg = summary["candidate_aggregate"] - summary["baseline_aggregate"]
        summary["aggregate_delta_points"] = agg * 100
        mmlu = (
            rows["mmlu_pro"]["paired"]["delta"] * 100
            if "paired" in rows["mmlu_pro"]
            else 0.0
        )
        arc = (
            rows["arc_agi_2"]["paired"]["delta"] * 100
            if "paired" in rows["arc_agi_2"]
            else 0.0
        )
        summary["mmlu_delta_points"] = mmlu
        summary["arc_delta_points"] = arc
        if agg * 100 >= 1.0 and mmlu > -2.0 and arc > -2.0:
            verdict = "pareto improvement"
        elif agg * 100 < 0 or mmlu <= -2.0 or arc <= -2.0:
            verdict = "trade-off"
        else:
            verdict = "inconclusive"
    summary["verdict"] = verdict

    out = RESULTS / f"summary_{args.candidate}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
