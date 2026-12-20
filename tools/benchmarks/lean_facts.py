#!/usr/bin/env python3
"""Emit TAB-separated benchmark facts for tests/lean/BenchmarkInvariants.lean."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path

DEFAULT_SUMMARY = Path("results/benchmarks/full-2026-12-20/summary.json")
FALLBACK_SUMMARY = Path("results/benchmarks/smoke-2026-12-20/summary.json")


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _clean(value: object) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _accuracy_milli(correct: int, scored: int) -> int:
    return (correct * 1000 + scored // 2) // scored


def _accuracy_rows(row: dict) -> list[tuple[str, int, int, int]]:
    accs = row.get("accuracy_by_benchmark") or {}
    if not isinstance(accs, dict):
        return []
    details = row.get("benchmarks") or {}
    if not isinstance(details, dict):
        details = {}
    out: list[tuple[str, int, int, int]] = []
    for bench in sorted(accs):
        acc = accs[bench]
        if not _is_number(acc):
            continue
        detail = details.get(bench)
        if not isinstance(detail, dict):
            continue
        correct: int | None = None
        scored: int | None = None
        c = detail.get("correct")
        s = detail.get("scored")
        if _is_number(c) and _is_number(s) and s > 0:
            correct, scored = int(c), int(s)
        else:
            sc = detail.get("strict_correct")
            total = detail.get("total")
            if _is_number(sc) and _is_number(total) and total > 0:
                correct, scored = int(sc), int(total)
            elif _is_number(c) and _is_number(total) and total > 0:
                correct, scored = int(c), int(total)
        if correct is None or scored is None:
            continue
        milli = _accuracy_milli(correct, scored)
        out.append((_clean(bench), correct, scored, milli))
    return out


def _floor_milli(tps: float) -> int:
    return int(
        (Decimal(str(tps)) * 1000).to_integral_value(rounding=ROUND_FLOOR)
    )


def _median_milli(vals: list[int]) -> int | None:
    if not vals:
        return None
    ordered = sorted(vals)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) // 2


def _speed_rows(row: dict) -> tuple[list[int], int | None, int | None]:
    speed = row.get("speed")
    if not isinstance(speed, dict):
        return [], None, None
    chat = speed.get("chat")
    median_obj: object = None
    if isinstance(chat, list):
        samples = chat
        median_obj = speed.get("median")
    elif isinstance(chat, dict):
        samples = chat.get("reps")
        if not isinstance(samples, list):
            samples = chat.get("samples")
        if not isinstance(samples, list):
            samples = []
        median_obj = chat.get("median")
        if not isinstance(median_obj, dict):
            median_obj = speed.get("median")
    else:
        samples = []
        median_obj = speed.get("median")
    vals: list[int] = []
    for sample in samples:
        if isinstance(sample, dict):
            tps = sample.get("decode_tps")
            if _is_number(tps):
                vals.append(_floor_milli(tps))
    summary_median: int | None = None
    if isinstance(median_obj, dict):
        tps = median_obj.get("decode_tps")
        if _is_number(tps):
            summary_median = _floor_milli(tps)
    return vals, _median_milli(vals), summary_median


def _flag(value: object) -> int:
    if value is True:
        return 1
    if value is False:
        return 0
    return 2


_UNMEASURED_CELLS = {
    "",
    "—",
    "–",
    "-",
    "N/A",
    "n/a",
    "null",
    "None",
    "NOT MEASURED",
}


def _table_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return None
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _is_separator_row(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def _strip_cell(cell: str) -> str:
    return cell.strip().strip("`").strip()


def _parse_report_value(cell: str) -> int | None:
    s = _strip_cell(cell)
    if s in _UNMEASURED_CELLS:
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", s)
    if m:
        return int(
            (Decimal(m.group(1)) * 10).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", s)
    if m:
        return int(
            (Decimal(m.group(1)) * 1000).quantize(
                Decimal("1"), rounding=ROUND_HALF_UP
            )
        )
    return None


def _report_lines(
    report_path: Path | None, accuracy_millis: dict[tuple[str, str], int]
) -> list[str]:
    if report_path is None or not report_path.exists() or not accuracy_millis:
        return []
    text = report_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    out: list[str] = []
    saw_matching_cell = False
    saw_unparsed_cell = False
    i = 0
    while i < len(lines):
        header = _table_cells(lines[i])
        if header is not None and i + 1 < len(lines):
            sep = _table_cells(lines[i + 1])
            if sep is not None and _is_separator_row(sep):
                benches = [_strip_cell(cell) for cell in header[1:]]
                i += 2
                while i < len(lines):
                    row = _table_cells(lines[i])
                    if row is None:
                        break
                    if row:
                        tag = _strip_cell(row[0])
                        if tag:
                            for bench, cell in zip(benches, row[1:]):
                                if (tag, bench) not in accuracy_millis:
                                    continue
                                saw_matching_cell = True
                                value = _parse_report_value(cell)
                                if value is None:
                                    if _strip_cell(cell) not in _UNMEASURED_CELLS:
                                        saw_unparsed_cell = True
                                    continue
                                out.append(
                                    f"report_accuracy\t{tag}\t{bench}\t{value}"
                                )
                    i += 1
                continue
        i += 1
    if not out:
        if saw_unparsed_cell:
            raise ValueError(
                f"report {report_path} has matching tag/benchmark cells with unparseable values"
            )
        if not saw_matching_cell:
            tags = {tag for tag, _ in accuracy_millis}
            benches = {bench for _, bench in accuracy_millis}
            block_has_tag = False
            block_has_bench = False
            for line in lines:
                cells = _table_cells(line)
                if cells is None:
                    if block_has_tag and block_has_bench:
                        raise ValueError(
                            f"report {report_path} contains matching tags/benchmarks but no accuracy rows were parsed"
                        )
                    block_has_tag = False
                    block_has_bench = False
                    continue
                stripped = {_strip_cell(cell) for cell in cells}
                if stripped & tags:
                    block_has_tag = True
                if stripped & benches:
                    block_has_bench = True
            if block_has_tag and block_has_bench:
                raise ValueError(
                    f"report {report_path} contains matching tags/benchmarks but no accuracy rows were parsed"
                )
    return out


def generate(
    summary_path: Path, out_path: Path, report_path: Path | None = None
) -> list[str]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    models = data.get("models") or []
    lines: list[str] = [f"meta\tmodels\t{len(models)}"]
    accuracy_millis: dict[tuple[str, str], int] = {}
    for row in models:
        if not isinstance(row, dict):
            continue
        tag = _clean(row.get("tag", ""))
        status = _clean(row.get("status", ""))
        lines.append(f"model\t{tag}\t{status}")
        for bench, correct, scored, milli in _accuracy_rows(row):
            lines.append(f"accuracy\t{tag}\t{bench}\t{correct}\t{scored}\t{milli}")
            accuracy_millis[(tag, bench)] = milli
        tool_summary = row.get("tool_calling")
        if isinstance(tool_summary, dict):
            c = tool_summary.get("correct")
            s = tool_summary.get("scored")
            if _is_number(c) and _is_number(s) and s > 0:
                correct, scored = int(c), int(s)
                milli = _accuracy_milli(correct, scored)
                lines.append(f"tool\t{tag}\t{correct}\t{scored}\t{milli}")
        vals, median_milli, summary_median = _speed_rows(row)
        if vals:
            lines.append("speed_samples\t" + "\t".join([tag] + [str(v) for v in vals]))
            if median_milli is not None:
                if summary_median is not None and abs(summary_median - median_milli) > 1:
                    raise ValueError(
                        f"speed median mismatch for {tag}: summary {summary_median} "
                        f"vs computed {median_milli}"
                    )
                lines.append(f"speed_median\t{tag}\t{median_milli}")
        vision_smoke = row.get("vision_smoke")
        smoke_ok = vision_smoke.get("ok") if isinstance(vision_smoke, dict) else None
        lines.append(
            f"vision\t{tag}\t{_flag(row.get('vision_ok'))}\t{_flag(smoke_ok)}"
        )
        not_measured = row.get("not_measured") or []
        if isinstance(not_measured, list):
            for item in not_measured:
                lines.append(f"not_measured\t{tag}\t{_clean(item)}")
    lines.extend(_report_lines(report_path, accuracy_millis))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        default=None,
        help=f"summary JSON (default: {DEFAULT_SUMMARY}, fallback {FALLBACK_SUMMARY})",
    )
    parser.add_argument("--report", default=None, help="optional markdown report")
    parser.add_argument("--out", required=True, help="output TSV path")
    args = parser.parse_args(argv)
    if args.summary is None:
        summary = DEFAULT_SUMMARY if DEFAULT_SUMMARY.exists() else FALLBACK_SUMMARY
    else:
        summary = Path(args.summary)
    if not summary.exists():
        print(f"error: summary not found: {summary}", file=sys.stderr)
        return 2
    try:
        generate(summary, Path(args.out), Path(args.report) if args.report else None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
