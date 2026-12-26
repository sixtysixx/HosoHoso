#!/usr/bin/env python3
"""Reasoning regression gate for compressed models.

Compares candidate benchmark JSON against a baseline/BF16 JSON file.
Exits non-zero if any shared benchmark drops by more than --max-drop-pct
(default 5.0 percentage points or relative percent drop when baseline > 0),
or if PPL ratio exceeds --max-ppl-ratio (default 1.02) when benchmarks are absent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_BENCHMARKS = ("aime_2025", "math500", "gpqa_diamond", "mmlu_pro")


def _extract_scores(data: dict, names: tuple[str, ...]) -> dict[str, float]:
    scores: dict[str, float] = {}
    bench_map = data.get("benchmarks", data)
    if isinstance(bench_map, dict):
        for name in names:
            val = bench_map.get(name)
            if isinstance(val, dict):
                for key in ("score", "accuracy", "acc", "pass@1", "value"):
                    if key in val and isinstance(val[key], (int, float)):
                        scores[name] = float(val[key])
                        break
            elif isinstance(val, (int, float)):
                scores[name] = float(val)
    return scores


def _extract_ppl(data: dict) -> float | None:
    for key in ("ppl", "perplexity"):
        val = data.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return None


def evaluate_gate(
    baseline: dict,
    candidate: dict,
    benchmarks: tuple[str, ...] = DEFAULT_BENCHMARKS,
    max_drop_pct: float = 5.0,
    max_ppl_ratio: float = 1.02,
) -> tuple[bool, list[str]]:
    base_scores = _extract_scores(baseline, benchmarks)
    cand_scores = _extract_scores(candidate, benchmarks)
    shared = [
        name for name in benchmarks if name in base_scores and name in cand_scores
    ]
    reasons: list[str] = []
    if shared:
        for name in shared:
            b = base_scores[name]
            c = cand_scores[name]
            if b <= 0:
                continue
            drop_pct = ((b - c) / b) * 100.0
            if drop_pct > max_drop_pct:
                reasons.append(
                    f"{name}: candidate {c:.4g} dropped {drop_pct:.2f}% below baseline {b:.4g} (max {max_drop_pct:.2f}%)"
                )
        return (len(reasons) == 0), reasons

    base_ppl = _extract_ppl(baseline)
    cand_ppl = _extract_ppl(candidate)
    if base_ppl is not None and cand_ppl is not None:
        ratio = cand_ppl / base_ppl
        if ratio > max_ppl_ratio:
            reasons.append(
                f"ppl ratio {ratio:.4f} ({cand_ppl:.4g}/{base_ppl:.4g}) exceeds max {max_ppl_ratio:.4f}"
            )
        return (len(reasons) == 0), reasons

    reasons.append(
        "no shared benchmark scores or PPL metrics found in baseline/candidate JSON"
    )
    return False, reasons


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HosoCompress reasoning regression gate")
    ap.add_argument("--baseline", required=True, help="baseline/BF16 results JSON")
    ap.add_argument("--candidate", required=True, help="candidate results JSON")
    ap.add_argument(
        "--benchmarks",
        default=",".join(DEFAULT_BENCHMARKS),
        help="comma-separated benchmark names to compare",
    )
    ap.add_argument(
        "--max-drop-pct",
        type=float,
        default=5.0,
        help="maximum allowed relative drop percent per benchmark (default 5.0)",
    )
    ap.add_argument(
        "--max-ppl-ratio",
        type=float,
        default=1.02,
        help="fallback maximum allowed candidate/baseline PPL ratio when benchmarks are absent (default 1.02)",
    )
    args = ap.parse_args(argv)

    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    names = tuple(x.strip() for x in args.benchmarks.split(",") if x.strip())
    ok, reasons = evaluate_gate(
        base,
        cand,
        benchmarks=names,
        max_drop_pct=args.max_drop_pct,
        max_ppl_ratio=args.max_ppl_ratio,
    )
    payload = {
        "ok": ok,
        "benchmarks": list(names),
        "max_drop_pct": args.max_drop_pct,
        "max_ppl_ratio": args.max_ppl_ratio,
        "reasons": reasons,
    }
    print(json.dumps(payload, indent=2))
    if not ok:
        for r in reasons:
            print(f"GATE_FAIL: {r}", file=sys.stderr)
        return 1
    print("GATE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
