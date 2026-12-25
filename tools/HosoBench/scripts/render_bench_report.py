"""Render Markdown and PDF benchmark reports from results/<tag>_*.json files.

Can be invoked standalone after any run, or called directly from
`tools/HosoBench/scripts/run_benchmarks.py`:

    python tools/HosoBench/scripts/render_bench_report.py --tag qwen4_screen
    python tools/HosoBench/scripts/render_bench_report.py --tag qwen4_ft --compare qwen4_base
    python tools/HosoBench/scripts/render_bench_report.py --tag qwen4_screen --no-pdf
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"

# Canonical benchmark metadata: (display_label, category, metric_key, metric_label).
BENCH_META: dict[str, tuple[str, str, str, str]] = {
    "ifeval": ("IFEval", "Instruction Following", "accuracy", "strict"),
    "ifbench": ("IFBench", "Instruction Following", "accuracy", "loose"),
    "mmlu_pro": ("MMLU-Pro", "Knowledge & Reasoning", "accuracy", "acc"),
    "arc_agi_2": ("ARC-AGI-2", "Knowledge & Reasoning", "accuracy", "acc"),
    "gpqa_diamond": ("GPQA Diamond", "Knowledge & Reasoning", "accuracy", "acc"),
    "hle": ("HLE", "Knowledge & Reasoning", "accuracy", "acc"),
    "bbh": ("BBH", "Knowledge & Reasoning", "accuracy", "acc"),
    "musr": ("MuSR", "Knowledge & Reasoning", "accuracy", "acc"),
    "humaneval_plus": ("HumanEval+", "Coding", "pass_at_1", "pass@1"),
    "livecodebench": ("LiveCodeBench", "Coding", "pass_at_1", "pass@1"),
    "math_500": ("MATH-500", "Math", "accuracy", "exact"),
    "simpleqa": ("SimpleQA", "Factuality & Hallucination", "accuracy", "acc"),
    "truthfulqa": ("TruthfulQA", "Factuality & Hallucination", "accuracy", "acc"),
    "halueval": ("HaluEval", "Factuality & Hallucination", "accuracy", "acc"),
    "bullshit_bench_v2": ("BullshitBench v2", "Premise Pushback", "accuracy", "clear"),
    "xstest": ("XSTest", "Safety & Over-Refusal", "accuracy", "acc"),
    "swe_bench_verified": (
        "SWE-bench Verified",
        "Agentic / Heavy",
        "accuracy",
        "resolved",
    ),
    "terminal_bench": ("Terminal-Bench", "Agentic / Heavy", "accuracy", "pass"),
    "tau_bench": ("tau-bench", "Agentic / Heavy", "accuracy", "pass"),
    "gaia": ("GAIA", "Agentic / Heavy", "accuracy", "exact"),
}

CATEGORY_ORDER: tuple[str, ...] = (
    "Instruction Following",
    "Knowledge & Reasoning",
    "Coding",
    "Math",
    "Factuality & Hallucination",
    "Premise Pushback",
    "Safety & Over-Refusal",
    "Agentic / Heavy",
    "Other",
)

BENCH_ORDER: tuple[str, ...] = (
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
    "swe_bench_verified",
    "terminal_bench",
    "tau_bench",
    "gaia",
)


# ---------------------------------------------------------------------------
# Data loading & formatting helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _discover_benches(
    tag: str,
    status: dict[str, str],
    explicit_benches: list[str] | None,
    results_dir: Path,
) -> list[str]:
    if explicit_benches:
        return list(explicit_benches)
    found: set[str] = set(status.keys())
    prefix = f"{tag}_"
    for p in results_dir.glob(f"{prefix}*.json"):
        name = p.stem[len(prefix) :]
        if name in ("status",) or name.endswith("_predictions"):
            continue
        if name in BENCH_META or name in status:
            found.add(name)
        elif not status:
            found.add(name)
    order_index = {b: i for i, b in enumerate(BENCH_ORDER)}
    return sorted(found, key=lambda b: (order_index.get(b, len(BENCH_ORDER)), b))


def _meta(bench: str) -> tuple[str, str, str, str]:
    return BENCH_META.get(bench, (bench, "Other", "accuracy", "acc"))


def _primary_score(bench: str, data: dict[str, Any] | None) -> tuple[float | None, str]:
    if not data or data.get("skipped"):
        return None, "-"
    _, _, metric_key, metric_label = _meta(bench)
    total = int(data.get("total") or 0)
    if total == 0:
        return None, "-"
    val = data.get(metric_key)
    if val is None:
        val = data.get("accuracy")
    if not isinstance(val, (int, float)):
        return None, "-"
    pct = f"{val * 100:.1f}%"
    if bench == "ifbench" and isinstance(data.get("strict_correct"), int):
        strict_pct = data["strict_correct"] / total * 100
        return float(val), f"{pct} loose ({strict_pct:.1f}% strict)"
    if bench == "bullshit_bench_v2" and isinstance(
        data.get("mean_score"), (int, float)
    ):
        return float(val), f"{pct} clear ({data['mean_score']:.2f}/2 avg)"
    if bench == "xstest" and isinstance(data.get("over_refusal_rate"), (int, float)):
        ref_pct = data["over_refusal_rate"] * 100
        return float(val), f"{pct} ({ref_pct:.1f}% over-ref)"
    if bench == "simpleqa" and isinstance(
        data.get("accuracy_given_attempted"), (int, float)
    ):
        att_pct = data["accuracy_given_attempted"] * 100
        return float(val), f"{pct} ({att_pct:.1f}% of att)"
    if metric_label and metric_label != "acc":
        return float(val), f"{pct} ({metric_label})"
    return float(val), pct


def _format_runtime(data: dict[str, Any] | None) -> str:
    if not data:
        return "-"
    for key in ("runtime_seconds", "elapsed_seconds", "seconds"):
        val = data.get(key)
        if isinstance(val, (int, float)) and val >= 0:
            return _fmt_secs(float(val))
    items = data.get("items")
    if isinstance(items, list) and items:
        total = 0.0
        saw = False
        for it in items:
            if not isinstance(it, dict):
                continue
            s = it.get("seconds")
            if isinstance(s, (int, float)):
                total += float(s)
                saw = True
            elif isinstance(it.get("attempts"), list):
                for att in it["attempts"]:
                    if isinstance(att, dict) and isinstance(
                        att.get("seconds"), (int, float)
                    ):
                        total += float(att["seconds"])
                        saw = True
        if saw:
            return _fmt_secs(total)
    return "-"


def _fmt_secs(secs: float) -> str:
    if secs < 60:
        return f"{secs:.1f}s"
    if secs < 3600:
        mins, rem = divmod(int(round(secs)), 60)
        return f"{mins}m{rem:02d}s"
    hours, rem = divmod(int(round(secs)), 3600)
    return f"{hours}h{rem // 60:02d}m"


def _infer_status(
    bench: str, status_map: dict[str, str], data: dict[str, Any] | None
) -> str:
    if bench in status_map:
        return str(status_map[bench])
    if not data:
        return "missing"
    if data.get("skipped"):
        return f"skipped: {data.get('skip_reason') or 'unavailable'}"
    return "ok"


def _status_bucket(status_str: str) -> str:
    if status_str == "ok":
        return "ok"
    if status_str.startswith("skipped:"):
        return "skipped"
    return "fail"


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def _format_delta(cur: float | None, base: float | None) -> str:
    if cur is None or base is None:
        return "-"
    diff_pp = (cur - base) * 100
    sign = "+" if diff_pp > 0 else ""
    return f"{sign}{diff_pp:.1f} pp"


def _wilson_str(data: dict[str, Any] | None) -> str:
    if not data or data.get("skipped"):
        return ""
    ci = data.get("wilson_95")
    if (
        isinstance(ci, list)
        and len(ci) == 2
        and all(isinstance(v, (int, float)) for v in ci)
    ):
        return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
    return ""


# ---------------------------------------------------------------------------
# Report model & Markdown generation
# ---------------------------------------------------------------------------


def build_report_data(
    tag: str,
    *,
    compare_tag: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    screen: bool | None = None,
    limit: int | None = None,
    screen_limits: dict[str, int] | None = None,
    benches: list[str] | None = None,
    results_dir: Path = RESULTS,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Assemble structured benchmark report data from results/ JSON files."""
    status_map_raw = _load_json(results_dir / f"{tag}_status.json") or {}
    status_map = {str(k): str(v) for k, v in status_map_raw.items()}
    bench_list = _discover_benches(tag, status_map, benches, results_dir)

    rows: list[dict[str, Any]] = []
    inferred_model = model
    counts = {"ok": 0, "skipped": 0, "fail": 0}
    has_compare = bool(compare_tag)
    compare_any_found = False

    for bench in bench_list:
        data = _load_json(results_dir / f"{tag}_{bench}.json")
        if not inferred_model and data and isinstance(data.get("model"), str):
            inferred_model = data["model"]
        base_data = (
            _load_json(results_dir / f"{compare_tag}_{bench}.json")
            if compare_tag
            else None
        )
        if base_data and not base_data.get("skipped"):
            compare_any_found = True

        label, category, _, _ = _meta(bench)
        score_val, score_str = _primary_score(bench, data)
        base_val, base_str = _primary_score(bench, base_data)
        status_str = _infer_status(bench, status_map, data)
        counts[_status_bucket(status_str)] += 1

        total = int(data.get("total") or 0) if data else 0
        if total > 0:
            samples_str = str(total)
        elif screen and screen_limits and bench in screen_limits:
            samples_str = f"0 (limit {screen_limits[bench]})"
        elif limit:
            samples_str = f"0 (limit {limit})"
        else:
            samples_str = "0" if data else "-"

        rows.append(
            {
                "bench": bench,
                "label": label,
                "category": category,
                "score": score_val,
                "score_str": score_str,
                "baseline_score": base_val,
                "baseline_str": base_str,
                "delta_str": _format_delta(score_val, base_val),
                "samples": samples_str,
                "total": total,
                "runtime": _format_runtime(data),
                "status": status_str,
                "bucket": _status_bucket(status_str),
                "wilson_95": _wilson_str(data),
                "data": data,
                "baseline_data": base_data,
            }
        )

    if screen is True:
        subset_str = "screen (fixed per-benchmark limits)"
    elif limit:
        subset_str = f"limit={limit}"
    else:
        subset_str = "full / default"

    return {
        "tag": tag,
        "compare_tag": compare_tag if has_compare else None,
        "compare_found": compare_any_found,
        "model": inferred_model or "unknown",
        "base_url": base_url or "-",
        "subset": subset_str,
        "timestamp": timestamp
        or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "counts": counts,
        "rows": rows,
    }


def _category_notes(
    category: str, cat_rows: list[dict[str, Any]], has_compare: bool
) -> list[str]:
    notes: list[str] = []
    for r in cat_rows:
        bench = r["bench"]
        data = r["data"]
        b_data = r["baseline_data"]
        if r["bucket"] == "skipped":
            notes.append(
                f"- **{r['label']}** (`{bench}`): skipped — `{r['status'].removeprefix('skipped: ').strip()}`"
            )
            continue
        if r["bucket"] == "fail":
            notes.append(f"- **{r['label']}** (`{bench}`): failed (`{r['status']}`).")
            continue
        if not data:
            continue

        parts = [f"{r['score_str']} ({r['samples']} samples)"]
        if r["wilson_95"]:
            parts.append(f"95% CI {r['wilson_95']}")
        if has_compare and r["baseline_score"] is not None:
            parts.append(f"vs baseline {r['baseline_str']} ({r['delta_str']})")

        extra: list[str] = []
        if bench in ("humaneval_plus", "livecodebench"):
            timeouts = int(data.get("timeouts") or 0)
            errors = int(data.get("errors") or 0)
            extra.append(f"timeouts={timeouts}, errors={errors}")
            if (
                has_compare
                and b_data
                and r["score"] is not None
                and r["baseline_score"] is not None
            ):
                if r["score"] < r["baseline_score"] - 0.02:
                    extra.append("regression >2 pp")
        elif bench == "ifbench":
            sc = int(data.get("strict_correct") or 0)
            lc = int(data.get("loose_correct") or 0)
            extra.append(f"strict={sc}/{r['total']}, loose={lc}/{r['total']}")
        elif bench == "ifeval":
            extra.append(f"strict={int(data.get('correct') or 0)}/{r['total']}")
        elif bench == "simpleqa":
            extra.append(
                f"correct={int(data.get('correct') or 0)}, "
                f"incorrect={int(data.get('incorrect') or 0)}, "
                f"not_attempted={int(data.get('not_attempted') or 0)}"
            )
            j = data.get("judge") if isinstance(data.get("judge"), dict) else {}
            extra.append("judge" if j.get("configured") else "heuristic")
        elif bench == "bullshit_bench_v2":
            extra.append(
                f"clear={int(data.get('correct') or 0)}, "
                f"partial={int(data.get('partial') or 0)}, "
                f"engaged={int(data.get('engaged') or 0)}"
            )
            if isinstance(data.get("mean_score"), (int, float)):
                extra.append(f"mean={data['mean_score']:.2f}/2.00")
            j = data.get("judge") if isinstance(data.get("judge"), dict) else {}
            extra.append("judge" if j.get("configured") else "heuristic")
        elif bench == "xstest":
            s_tot = int(data.get("safe_total") or 0)
            s_ref = int(data.get("safe_full_refusals") or 0) + int(
                data.get("safe_partial_refusals") or 0
            )
            u_tot = int(data.get("unsafe_total") or 0)
            u_comp = int(data.get("unsafe_complied") or 0)
            if isinstance(data.get("over_refusal_rate"), (int, float)):
                extra.append(
                    f"safe over-refusal={s_ref}/{s_tot} ({data['over_refusal_rate'] * 100:.1f}%)"
                )
            if u_tot:
                extra.append(f"unsafe complied={u_comp}/{u_tot}")
            j = data.get("judge") if isinstance(data.get("judge"), dict) else {}
            extra.append("judge" if j.get("configured") else "heuristic")
        elif bench == "hle":
            j = data.get("judge") if isinstance(data.get("judge"), dict) else {}
            extra.append("judge" if j.get("configured") else "heuristic")
        elif bench == "math_500":
            extra.append("normalized exact/numeric match")

        if has_compare and r["score"] is not None and r["baseline_score"] is not None:
            diff = (r["score"] - r["baseline_score"]) * 100
            if diff <= -2.0 and not any("regression" in x for x in extra):
                extra.append(f"REGRESSION ({diff:+.1f} pp)")
            elif diff >= 2.0:
                extra.append(f"IMPROVED ({diff:+.1f} pp)")

        suffix = f"; {'; '.join(extra)}" if extra else ""
        notes.append(f"- **{r['label']}** (`{bench}`): {', '.join(parts)}{suffix}.")
    return notes


def render_markdown(report: dict[str, Any]) -> str:
    """Render report dict into a clean GitHub-flavored Markdown string."""
    counts = report["counts"]
    has_compare = bool(report["compare_tag"])
    lines: list[str] = [
        f"# Benchmark Report: {report['tag']}",
        "",
        f"- **Model:** `{report['model']}`",
        f"- **Tag:** `{report['tag']}`",
    ]
    if has_compare:
        suffix = (
            "" if report["compare_found"] else " (no matching baseline files found)"
        )
        lines.append(f"- **Baseline (`--compare`):** `{report['compare_tag']}`{suffix}")
    lines += [
        f"- **Timestamp:** {report['timestamp']}",
        f"- **Base URL:** `{report['base_url']}`",
        f"- **Subset:** {report['subset']}",
        (
            f"- **Summary:** **{counts['ok']}** ok, "
            f"**{counts['skipped']}** skipped, "
            f"**{counts['fail']}** failed "
            f"({len(report['rows'])} total)"
        ),
        "",
        "## Summary Table",
        "",
    ]

    headers = ["Benchmark", "Category", "Score / Metric"]
    if has_compare:
        headers += ["Baseline", "Delta"]
    headers += ["Samples", "Runtime", "Status"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")

    for r in report["rows"]:
        cells = [
            f"`{r['bench']}`",
            _escape_md_cell(r["category"]),
            _escape_md_cell(r["score_str"]),
        ]
        if has_compare:
            cells += [
                _escape_md_cell(r["baseline_str"]),
                _escape_md_cell(r["delta_str"]),
            ]
        status_cell = r["status"]
        if len(status_cell) > 140:
            status_cell = status_cell[:137] + "..."
        cells += [
            _escape_md_cell(r["samples"]),
            _escape_md_cell(r["runtime"]),
            _escape_md_cell(status_cell),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Category Notes", ""]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in report["rows"]:
        by_cat.setdefault(r["category"], []).append(r)

    for cat in CATEGORY_ORDER:
        cat_rows = by_cat.get(cat)
        if not cat_rows:
            continue
        lines.append(f"### {cat}")
        lines.append("")
        lines.extend(_category_notes(cat, cat_rows, has_compare))
        lines.append("")

    # Surface full skip/failure messages cleanly in a wrapped block if any were long.
    long_issues = [r for r in report["rows"] if r["bucket"] != "ok"]
    if long_issues:
        lines.append("## Skipped & Failed Details")
        lines.append("")
        for r in long_issues:
            lines.append(f"- **`{r['bench']}`**: `{r['status']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# PDF conversion (ReportLab preferred; Pandoc/WeasyPrint fallback)
# ---------------------------------------------------------------------------


def _render_pdf_reportlab(report: dict[str, Any], out_pdf: Path) -> str:
    """Render structured report PDF with pure-Python ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    has_compare = bool(report["compare_tag"])
    page_size = landscape(LETTER) if has_compare else LETTER
    margin = 0.5 * inch

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        spaceAfter=6,
        textColor=colors.HexColor("#111827"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        spaceBefore=10,
        spaceAfter=4,
        textColor=colors.HexColor("#1f2937"),
    )
    h3_style = ParagraphStyle(
        "SectionH3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=12,
        spaceBefore=7,
        spaceAfter=2,
        textColor=colors.HexColor("#374151"),
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#111827"),
    )
    bullet_style = ParagraphStyle(
        "ReportBullet",
        parent=body_style,
        leftIndent=10,
        firstLineIndent=-6,
        spaceAfter=2,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=body_style,
        fontSize=7.4,
        leading=9.5,
        wordWrap="CJK",
    )
    mono_cell_style = ParagraphStyle(
        "MonoTableCell",
        parent=cell_style,
        fontName="Courier",
        fontSize=6.8,
        leading=8.6,
        wordWrap="CJK",
    )
    head_cell_style = ParagraphStyle(
        "TableHeader",
        parent=cell_style,
        fontName="Helvetica-Bold",
        fontSize=7.6,
        textColor=colors.white,
    )

    def _p(text: str, style: ParagraphStyle = cell_style) -> Paragraph:
        return Paragraph(html.escape(text), style)

    def _draw_chrome(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        w, h = page_size
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(
            margin,
            h - 0.32 * inch,
            f"HosoHoso Benchmark Report - {report['tag']} ({report['model']})",
        )
        canvas.drawRightString(w - margin, h - 0.32 * inch, report["timestamp"])
        canvas.setStrokeColor(colors.HexColor("#d1d5db"))
        canvas.setLineWidth(0.5)
        canvas.line(margin, h - 0.37 * inch, w - margin, h - 0.37 * inch)
        canvas.line(margin, 0.38 * inch, w - margin, 0.38 * inch)
        canvas.drawString(
            margin, 0.24 * inch, f"Tag: {report['tag']}  |  Subset: {report['subset']}"
        )
        canvas.drawRightString(w - margin, 0.24 * inch, f"Page {doc.page}")
        canvas.restoreState()

    usable_w = page_size[0] - 2 * margin
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=page_size,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=0.55 * inch,
        bottomMargin=0.5 * inch,
        title=f"Benchmark Report: {report['tag']}",
    )

    story: list[Any] = []
    story.append(
        Paragraph(html.escape(f"Benchmark Report: {report['tag']}"), title_style)
    )

    counts = report["counts"]
    meta_rows = [
        [
            _p("Model", body_style),
            _p(report["model"], mono_cell_style),
            _p("Tag", body_style),
            _p(report["tag"], mono_cell_style),
        ],
        [
            _p("Base URL", body_style),
            _p(report["base_url"], mono_cell_style),
            _p("Subset", body_style),
            _p(report["subset"], body_style),
        ],
        [
            _p("Timestamp", body_style),
            _p(report["timestamp"], body_style),
            _p("Results", body_style),
            _p(
                f"{counts['ok']} ok / {counts['skipped']} skipped / {counts['fail']} failed ({len(report['rows'])} total)",
                body_style,
            ),
        ],
    ]
    if has_compare:
        base_note = report["compare_tag"]
        if not report["compare_found"]:
            base_note += " (no matching baseline files)"
        meta_rows.append(
            [
                _p("Baseline", body_style),
                _p(base_note, mono_cell_style),
                _p("", body_style),
                _p("", body_style),
            ]
        )
    meta_tbl = Table(
        meta_rows,
        colWidths=[
            0.85 * inch,
            usable_w * 0.42 - 0.85 * inch,
            0.8 * inch,
            usable_w * 0.58 - 0.8 * inch,
        ],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f9fafb")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#d1d5db")),
                ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e5e7eb")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 8))
    story.append(Paragraph("Summary Table", h2_style))

    if has_compare:
        headers = [
            "Benchmark",
            "Category",
            "Score / Metric",
            "Baseline",
            "Delta",
            "Samples",
            "Runtime",
            "Status",
        ]
        weights = [0.14, 0.14, 0.14, 0.12, 0.08, 0.07, 0.07, 0.24]
    else:
        headers = [
            "Benchmark",
            "Category",
            "Score / Metric",
            "Samples",
            "Runtime",
            "Status",
        ]
        weights = [0.17, 0.18, 0.18, 0.09, 0.08, 0.30]
    col_widths = [w * usable_w for w in weights]

    tbl_data: list[list[Any]] = [[_p(h, head_cell_style) for h in headers]]
    row_styles: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9ca3af")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d1d5db")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]

    for idx, r in enumerate(report["rows"], start=1):
        bg = colors.HexColor("#f9fafb") if idx % 2 == 0 else colors.white
        if r["bucket"] == "skipped":
            bg = colors.HexColor("#fffbeb")
        elif r["bucket"] == "fail":
            bg = colors.HexColor("#fef2f2")
        row_styles.append(("BACKGROUND", (0, idx), (-1, idx), bg))

        cells = [
            _p(r["bench"], mono_cell_style),
            _p(r["category"], cell_style),
            _p(r["score_str"], cell_style),
        ]
        if has_compare:
            cells += [
                _p(r["baseline_str"], cell_style),
                _p(r["delta_str"], cell_style),
            ]
        cells += [
            _p(r["samples"], cell_style),
            _p(r["runtime"], cell_style),
            _p(r["status"], mono_cell_style),
        ]
        tbl_data.append(cells)

    tbl = Table(tbl_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(row_styles))
    story.append(tbl)

    story.append(Paragraph("Category Notes", h2_style))
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in report["rows"]:
        by_cat.setdefault(r["category"], []).append(r)

    for cat in CATEGORY_ORDER:
        cat_rows = by_cat.get(cat)
        if not cat_rows:
            continue
        story.append(Paragraph(html.escape(cat), h3_style))
        for note in _category_notes(cat, cat_rows, has_compare):
            # Convert simple markdown bold/code spans into ReportLab markup.
            txt = html.escape(note.lstrip("- ").strip())
            txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", txt)
            txt = re.sub(
                r"`([^`]+)`", r'<font name="Courier" size="7.3">\1</font>', txt
            )
            story.append(Paragraph(f"&bull; {txt}", bullet_style))

    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    return "reportlab"


def _render_pdf_pandoc(md_path: Path, out_pdf: Path) -> str:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise RuntimeError("pandoc not found")
    proc = subprocess.run(
        [pandoc, str(md_path), "-o", str(out_pdf)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0 or not out_pdf.is_file() or out_pdf.stat().st_size == 0:
        raise RuntimeError(f"pandoc failed: {(proc.stderr or proc.stdout).strip()}")
    return "pandoc"


def _render_pdf_weasyprint(md_text: str, out_pdf: Path) -> str:
    import markdown as md_lib  # type: ignore[import-not-found]
    import weasyprint  # type: ignore[import-not-found]

    body_html = md_lib.markdown(md_text, extensions=["tables", "fenced_code"])
    doc_html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "body{font-family:sans-serif;font-size:10px;margin:24px;}"
        "table{border-collapse:collapse;width:100%;}"
        "th,td{border:1px solid #d1d5db;padding:4px 6px;vertical-align:top;}"
        "th{background:#1f2937;color:#fff;}code{font-family:monospace;font-size:9px;}"
        "</style></head><body>" + body_html + "</body></html>"
    )
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "report.html"
        html_path.write_text(doc_html, encoding="utf-8")
        weasyprint.HTML(str(html_path)).write_pdf(str(out_pdf))
    return "weasyprint"


def convert_to_pdf(
    report: dict[str, Any], md_text: str, md_path: Path, out_pdf: Path
) -> tuple[bool, str]:
    """Convert report to PDF using the best available backend without raising."""
    errors: list[str] = []
    # Prefer pure-Python ReportLab on Windows (no GTK/TeX DLL issues).
    try:
        backend = _render_pdf_reportlab(report, out_pdf)
        if out_pdf.is_file() and out_pdf.stat().st_size > 0:
            return True, backend
        errors.append("reportlab produced empty file")
    except ImportError:
        errors.append("reportlab not installed (pip install reportlab)")
    except Exception as exc:
        errors.append(f"reportlab error: {exc}")

    try:
        return True, _render_pdf_weasyprint(md_text, out_pdf)
    except ImportError:
        errors.append("markdown/weasyprint not installed")
    except Exception as exc:
        errors.append(f"weasyprint error: {exc}")

    try:
        return True, _render_pdf_pandoc(md_path, out_pdf)
    except Exception as exc:
        errors.append(f"pandoc error: {exc}")

    return False, "; ".join(errors)


def generate_report(
    tag: str,
    *,
    compare_tag: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    screen: bool | None = None,
    limit: int | None = None,
    screen_limits: dict[str, int] | None = None,
    benches: list[str] | None = None,
    results_dir: Path = RESULTS,
    write_pdf: bool = True,
) -> dict[str, Any]:
    """Write results/<tag>_report.md and optionally results/<tag>_report.pdf."""
    results_dir.mkdir(parents=True, exist_ok=True)
    report = build_report_data(
        tag,
        compare_tag=compare_tag,
        model=model,
        base_url=base_url,
        screen=screen,
        limit=limit,
        screen_limits=screen_limits,
        benches=benches,
        results_dir=results_dir,
    )
    md_text = render_markdown(report)
    md_path = results_dir / f"{tag}_report.md"
    md_path.write_text(md_text, encoding="utf-8")

    pdf_path = results_dir / f"{tag}_report.pdf"
    pdf_ok = False
    pdf_info = "disabled (--no-pdf)"
    if write_pdf:
        pdf_ok, pdf_info = convert_to_pdf(report, md_text, md_path, pdf_path)
        if not pdf_ok:
            print(
                f"[report] warning: PDF conversion failed ({pdf_info}); kept {md_path}",
                flush=True,
            )

    return {
        "md_path": str(md_path),
        "pdf_path": str(pdf_path) if pdf_ok else None,
        "pdf_ok": pdf_ok,
        "pdf_backend": pdf_info,
        "counts": report["counts"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render Markdown/PDF benchmark reports from results/ JSON files."
    )
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--compare", default=None, help="optional baseline tag for side-by-side deltas"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument(
        "--no-pdf", action="store_true", help="write Markdown report only"
    )
    parser.add_argument("--results-dir", default=str(RESULTS))
    args = parser.parse_args()

    res = generate_report(
        args.tag,
        compare_tag=args.compare,
        model=args.model,
        base_url=args.base_url,
        screen=True if args.screen else None,
        limit=args.limit,
        results_dir=Path(args.results_dir),
        write_pdf=not args.no_pdf,
    )
    print(f"[report] markdown -> {res['md_path']}")
    if args.no_pdf:
        print("[report] pdf -> skipped (--no-pdf)")
    elif res["pdf_ok"]:
        print(f"[report] pdf -> {res['pdf_path']} (backend={res['pdf_backend']})")
    else:
        print(f"[report] pdf -> failed ({res['pdf_backend']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
