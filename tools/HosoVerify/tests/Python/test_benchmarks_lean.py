#!/usr/bin/env python3
"""Tests for tools/HosoBench/benchmarks/lean_facts.py and tests/lean/BenchmarkInvariants.lean."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
LEAN_FILE = ROOT / "tests" / "lean" / "BenchmarkInvariants.lean"
GENERATOR = ROOT / "tools" / "HosoBench" / "benchmarks" / "lean_facts.py"
TIMEOUT = 60

VALID_TSV = (
    "\n".join(
        [
            "meta\tmodels\t2",
            "model\talpha\tok",
            "model\tbeta\tpartial",
            "accuracy\talpha\tgsm8k\t1\t3\t333",
            "accuracy\talpha\tmmlu\t0\t1000\t0",
            "accuracy\tbeta\tgsm8k\t999\t1000\t999",
            "tool\talpha\t1\t2\t500",
            "tool\tbeta\t0\t1000\t0",
            "speed_samples\talpha\t100000\t300000\t200000",
            "speed_median\talpha\t200000",
            "speed_samples\tbeta\t100000\t200001",
            "speed_median\tbeta\t150000",
            "vision\talpha\t1\t1",
            "vision\tbeta\t0\t0",
            "not_measured\talpha\tppl",
            "report_accuracy\talpha\tgsm8k\t333",
        ]
    )
    + "\n"
)

TAMPERS = [
    (
        "accuracy correct > scored",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\t4\t3\t333",
    ),
    (
        "wrong accuracy_milli",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\t1\t3\t334",
    ),
    (
        "accuracy scored == 0",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\t0\t0\t0",
    ),
    (
        "accuracy_milli > 1000",
        "accuracy\talpha\tmmlu\t0\t1000\t0",
        "accuracy\talpha\tmmlu\t1000\t1000\t1001",
    ),
    (
        "tool mismatch",
        "tool\talpha\t1\t2\t500",
        "tool\talpha\t1\t2\t501",
    ),
    (
        "tool correct > scored",
        "tool\talpha\t1\t2\t500",
        "tool\talpha\t3\t2\t500",
    ),
    (
        "tool accuracy_milli > 1000",
        "tool\talpha\t1\t2\t500",
        "tool\talpha\t2\t2\t1001",
    ),
    (
        "tool scored == 0",
        "tool\tbeta\t0\t1000\t0",
        "tool\tbeta\t0\t0\t0",
    ),
    (
        "wrong median",
        "speed_median\talpha\t200000",
        "speed_median\talpha\t200001",
    ),
    (
        "zero median",
        "speed_median\tbeta\t150000",
        "speed_median\tbeta\t0",
    ),
    (
        "empty speed samples",
        "speed_samples\talpha\t100000\t300000\t200000",
        "speed_samples\talpha",
    ),
    (
        "zero speed sample",
        "speed_samples\talpha\t100000\t300000\t200000\nspeed_median\talpha\t200000",
        "speed_samples\talpha\t100000\t0\t200000\nspeed_median\talpha\t100000",
    ),
    (
        "all-zero speed samples",
        "speed_samples\talpha\t100000\t300000\t200000\nspeed_median\talpha\t200000",
        "speed_samples\talpha\t0\t0\t0\nspeed_median\talpha\t0",
    ),
    (
        "orphan speed_median",
        "not_measured\talpha\tppl",
        "speed_median\tgamma\t200000\nnot_measured\talpha\tppl",
    ),
    (
        "missing speed_median for samples",
        "speed_median\talpha\t200000\n",
        "",
    ),
    (
        "invalid status enum",
        "model\tbeta\tpartial",
        "model\tbeta\tbogus",
    ),
    (
        "missing meta line",
        "meta\tmodels\t2\n",
        "",
    ),
    (
        "empty model list",
        "meta\tmodels\t2\nmodel\talpha\tok\nmodel\tbeta\tpartial\n",
        "meta\tmodels\t0\n",
    ),
    (
        "malformed accuracy line",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\t1\t3",
    ),
    (
        "unknown line",
        "not_measured\talpha\tppl",
        "bogus\talpha\tppl",
    ),
    (
        "vision mismatch",
        "vision\talpha\t1\t1",
        "vision\talpha\t1\t0",
    ),
    (
        "mixed measured/unmeasured vision",
        "vision\talpha\t1\t1",
        "vision\talpha\t1\t2",
    ),
    (
        "mixed measured/unmeasured vision false",
        "vision\tbeta\t0\t0",
        "vision\tbeta\t0\t2",
    ),
    (
        "non-0/1/2 vision flags",
        "vision\talpha\t1\t1",
        "vision\talpha\t3\t3",
    ),
    (
        "tag count mismatch",
        "meta\tmodels\t2",
        "meta\tmodels\t3",
    ),
    (
        "duplicate tag",
        "model\tbeta\tpartial",
        "model\talpha\tpartial",
    ),
    (
        "report mismatch",
        "report_accuracy\talpha\tgsm8k\t333",
        "report_accuracy\talpha\tgsm8k\t334",
    ),
    (
        "duplicate meta line",
        "meta\tmodels\t2",
        "meta\tmodels\t2\nmeta\tmodels\t2",
    ),
    (
        "bad meta count",
        "meta\tmodels\t2",
        "meta\tmodels\tx",
    ),
    (
        "bad accuracy correct",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\tx\t3\t333",
    ),
    (
        "bad accuracy scored",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\t1\tx\t333",
    ),
    (
        "bad accuracy milli",
        "accuracy\talpha\tgsm8k\t1\t3\t333",
        "accuracy\talpha\tgsm8k\t1\t3\tx",
    ),
    (
        "bad tool correct",
        "tool\talpha\t1\t2\t500",
        "tool\talpha\tx\t2\t500",
    ),
    (
        "bad tool scored",
        "tool\talpha\t1\t2\t500",
        "tool\talpha\t1\tx\t500",
    ),
    (
        "bad tool milli",
        "tool\talpha\t1\t2\t500",
        "tool\talpha\t1\t2\tx",
    ),
    (
        "bad speed sample",
        "speed_samples\talpha\t100000\t300000\t200000",
        "speed_samples\talpha\t100000\tx\t200000",
    ),
    (
        "bad speed median",
        "speed_median\talpha\t200000",
        "speed_median\talpha\tx",
    ),
    (
        "bad vision flag",
        "vision\talpha\t1\t1",
        "vision\talpha\tx\t1",
    ),
    (
        "bad report accuracy",
        "report_accuracy\talpha\tgsm8k\t333",
        "report_accuracy\talpha\tgsm8k\tx",
    ),
]


def run_lean(facts: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["lean", "--run", str(LEAN_FILE), str(facts)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
    )


def run_generator(
    summary: Path | None, out: Path, report: Path | None = None
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(GENERATOR), "--out", str(out)]
    if summary is not None:
        cmd += ["--summary", str(summary)]
    if report is not None:
        cmd += ["--report", str(report)]
    return subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
    )


def write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


class BenchmarkInvariantsTest(unittest.TestCase):
    def test_valid_tsv_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            facts = Path(td) / "valid.tsv"
            write_text(facts, VALID_TSV)
            result = run_lean(facts)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("LEAN_OK 2 models", result.stdout)

    def test_usage_requires_facts_path(self) -> None:
        result = subprocess.run(
            ["lean", "--run", str(LEAN_FILE)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LEAN_FAIL", result.stdout)

    def test_tampered_invariants_fail(self) -> None:
        def check(job: tuple[str, str]) -> tuple[str, subprocess.CompletedProcess[str]]:
            label, tampered = job
            with tempfile.TemporaryDirectory() as td:
                facts = Path(td) / "tampered.tsv"
                write_text(facts, tampered)
                return label, run_lean(facts)

        jobs = []
        for label, old, new in TAMPERS:
            self.assertIn(old, VALID_TSV)
            jobs.append((label, VALID_TSV.replace(old, new, 1)))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(check, jobs))
        for label, result in results:
            with self.subTest(invariant=label):
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("LEAN_FAIL", result.stdout)

    def test_valid_unmeasured_vision_pair(self) -> None:
        tsv = VALID_TSV.replace("vision\tbeta\t0\t0", "vision\tbeta\t2\t2", 1)
        self.assertNotEqual(tsv, VALID_TSV)
        with tempfile.TemporaryDirectory() as td:
            facts = Path(td) / "valid_unmeasured.tsv"
            write_text(facts, tsv)
            result = run_lean(facts)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("LEAN_OK 2 models", result.stdout)

    def test_generator_uses_real_accuracy_counts(self) -> None:
        summary_data = {
            "models": [
                {
                    "tag": "alpha",
                    "status": "ok",
                    "accuracy_by_benchmark": {
                        "gsm8k": 1 / 3,
                        "humaneval": 2 / 3,
                        "ifeval_jsonl": 1.0,
                        "missing_counts": 0.5,
                    },
                    "benchmarks": {
                        "gsm8k": {"correct": 1, "scored": 3},
                        "humaneval": {"correct": 2, "total": 3},
                        "ifeval_jsonl": {
                            "strict_correct": 3,
                            "loose_correct": 3,
                            "total": 3,
                            "strict_accuracy": 1.0,
                            "loose_accuracy": 1.0,
                            "accuracy": 1.0,
                        },
                    },
                    "tool_call_accuracy": 0.5,
                    "tool_calling": {"correct": 5, "scored": 10},
                    "speed": {
                        "chat": {
                            "reps": [
                                {"decode_tps": 10.0},
                                {"decode_tps": 20.0},
                            ],
                            "median": {"decode_tps": 15.0},
                        }
                    },
                    "vision_ok": None,
                    "vision_smoke": {"ok": None},
                }
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            summary = base / "summary.json"
            write_text(summary, json.dumps(summary_data))
            out = base / "facts.tsv"
            gen = run_generator(summary, out)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertIn("accuracy\talpha\tgsm8k\t1\t3\t333", text)
            self.assertIn("accuracy\talpha\thumaneval\t2\t3\t667", text)
            self.assertIn("accuracy\talpha\tifeval_jsonl\t3\t3\t1000", text)
            self.assertNotIn("missing_counts", text)
            self.assertNotIn("humaneval\t667\t1000", text)
            self.assertIn("tool\talpha\t5\t10\t500", text)
            result = run_lean(out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("LEAN_OK 1 models", result.stdout)

    def test_generator_speed_median_floor(self) -> None:
        summary_data = {
            "models": [
                {
                    "tag": "alpha",
                    "status": "ok",
                    "speed": {
                        "chat": {
                            "reps": [
                                {"decode_tps": 10.001},
                                {"decode_tps": 10.002},
                            ],
                            "median": {"decode_tps": 10.001},
                        }
                    },
                },
                {
                    "tag": "beta",
                    "status": "ok",
                    "speed": {
                        "chat": {
                            "reps": [{"decode_tps": 10.0009}],
                            "median": {"decode_tps": 10.0009},
                        }
                    },
                },
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            summary = base / "summary.json"
            write_text(summary, json.dumps(summary_data))
            out = base / "facts.tsv"
            gen = run_generator(summary, out)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertIn("speed_samples\talpha\t10001\t10002", text)
            self.assertIn("speed_median\talpha\t10001", text)
            self.assertIn("speed_samples\tbeta\t10000", text)
            self.assertIn("speed_median\tbeta\t10000", text)
            result = run_lean(out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("LEAN_OK 2 models", result.stdout)

    def test_generator_speed_median_summary_check(self) -> None:
        def make_summary(median_tps: float) -> dict:
            return {
                "models": [
                    {
                        "tag": "alpha",
                        "status": "ok",
                        "speed": {
                            "chat": {
                                "reps": [
                                    {"decode_tps": 10.001},
                                    {"decode_tps": 10.002},
                                ],
                                "median": {"decode_tps": median_tps},
                            }
                        },
                    }
                ]
            }

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            summary = base / "summary.json"
            out = base / "facts.tsv"
            write_text(summary, json.dumps(make_summary(10.002)))
            gen = run_generator(summary, out)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertIn("speed_median\talpha\t10001", out.read_text(encoding="utf-8"))

            write_text(summary, json.dumps(make_summary(10.005)))
            gen = run_generator(summary, out)
            self.assertNotEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertIn("median", gen.stderr)

    def test_generator_on_real_summaries_passes_lean(self) -> None:
        candidates = [
            ROOT / "results" / "benchmarks" / "full-2026-12-20" / "summary.json",
            ROOT / "results" / "benchmarks" / "smoke-2026-12-20" / "summary.json",
            ROOT / "results" / "benchmarks" / "smoke-muse-quick" / "summary.json",
            ROOT
            / "results"
            / "benchmarks"
            / "smoke-native-2026-12-20"
            / "summary.json",
        ]
        existing = [path for path in candidates if path.exists()]
        if not existing:
            self.skipTest("no benchmark summary available")
        for summary in existing:
            with self.subTest(summary=str(summary)):
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / "facts.tsv"
                    gen = run_generator(summary, out)
                    self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
                    self.assertTrue(out.exists())
                    result = run_lean(out)
                    self.assertEqual(
                        result.returncode,
                        0,
                        out.read_text(encoding="utf-8")
                        + "\n"
                        + result.stdout
                        + result.stderr,
                    )
                    self.assertIn("LEAN_OK", result.stdout)

    def test_generator_default_summary(self) -> None:
        default = ROOT / "results" / "benchmarks" / "full-2026-12-20" / "summary.json"
        fallback = ROOT / "results" / "benchmarks" / "smoke-2026-12-20" / "summary.json"
        if not default.exists() and not fallback.exists():
            self.skipTest("no default or fallback summary available")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "facts.tsv"
            gen = run_generator(None, out)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("meta\tmodels\t"), text)
            result = run_lean(out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("LEAN_OK", result.stdout)

    def test_generator_report_rows(self) -> None:
        summary_data = {
            "models": [
                {
                    "tag": "alpha",
                    "status": "ok",
                    "accuracy_by_benchmark": {
                        "gsm8k": 1 / 3,
                        "humaneval": 2 / 3,
                    },
                    "benchmarks": {
                        "gsm8k": {"correct": 1, "scored": 3},
                        "humaneval": {"correct": 2, "total": 3},
                    },
                    "speed": {
                        "chat": {
                            "reps": [
                                {"decode_tps": 10.0},
                                {"decode_tps": 20.0},
                            ],
                            "median": {"decode_tps": 15.0},
                        }
                    },
                    "vision_ok": True,
                    "vision_smoke": {"ok": True},
                    "not_measured": ["ppl"],
                },
                {
                    "tag": "beta",
                    "status": "ok",
                    "accuracy_by_benchmark": {"gsm8k": 0.0},
                    "benchmarks": {"gsm8k": {"correct": 0, "scored": 2}},
                    "vision_ok": None,
                    "vision_smoke": {"ok": None},
                },
            ]
        }
        report_text = (
            "\n".join(
                [
                    "## Quality",
                    "",
                    "| Tag | gsm8k | humaneval | tool_call_accuracy | vision_ok |",
                    "| --- | ---: | ---: | ---: | --- |",
                    "| `alpha` | 0.333 | 0.667 | 0.500 | true |",
                    "| `beta` | — | — | — | — |",
                ]
            )
            + "\n"
        )
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            summary = base / "summary.json"
            write_text(summary, json.dumps(summary_data))
            report = base / "report.md"
            write_text(report, report_text)
            out = base / "facts.tsv"
            gen = run_generator(summary, out, report)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertIn("report_accuracy\talpha\tgsm8k\t333", text)
            self.assertIn("report_accuracy\talpha\thumaneval\t667", text)
            self.assertNotIn("report_accuracy\tbeta", text)
            self.assertNotIn("report_accuracy\talpha\ttool_call_accuracy", text)
            result = run_lean(out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("LEAN_OK 2 models", result.stdout)

            write_text(report, report_text.replace("0.333", "0.334", 1))
            out_bad = base / "facts_bad.tsv"
            gen = run_generator(summary, out_bad, report)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            text = out_bad.read_text(encoding="utf-8")
            self.assertIn("report_accuracy\talpha\tgsm8k\t334", text)
            result = run_lean(out_bad)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("LEAN_FAIL", result.stdout)

    def test_generator_report_requires_extraction(self) -> None:
        summary_data = {
            "models": [
                {
                    "tag": "alpha",
                    "status": "ok",
                    "accuracy_by_benchmark": {"gsm8k": 1 / 3},
                    "benchmarks": {"gsm8k": {"correct": 1, "scored": 3}},
                    "vision_ok": None,
                    "vision_smoke": {"ok": None},
                }
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            summary = base / "summary.json"
            write_text(summary, json.dumps(summary_data))
            report = base / "report.md"

            write_text(
                report,
                "# unrelated\n\n| Tag | other |\n| --- | --- |\n| `gamma` | 1.000 |\n",
            )
            out = base / "unrelated.tsv"
            gen = run_generator(summary, out, report)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertNotIn("report_accuracy", out.read_text(encoding="utf-8"))

            write_text(report, "alpha gsm8k was not measured\n")
            out_prose = base / "prose.tsv"
            gen = run_generator(summary, out_prose, report)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertNotIn("report_accuracy", out_prose.read_text(encoding="utf-8"))

            write_text(
                report,
                "| Tag | gsm8k |\n| --- | ---: |\n| `alpha` | bogus |\n",
            )
            out_bad = base / "bad.tsv"
            gen = run_generator(summary, out_bad, report)
            self.assertNotEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertIn("error:", gen.stderr)

            write_text(report, "| alpha | gsm8k | 0.333 |\n")
            out_old = base / "old_layout.tsv"
            gen = run_generator(summary, out_old, report)
            self.assertNotEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertIn("error:", gen.stderr)

            write_text(
                report,
                "| Tag | gsm8k |\n| --- | ---: |\n| `alpha` | — |\n",
            )
            out_unmeasured = base / "unmeasured.tsv"
            gen = run_generator(summary, out_unmeasured, report)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            self.assertNotIn(
                "report_accuracy", out_unmeasured.read_text(encoding="utf-8")
            )

    def test_generator_real_summary_with_report(self) -> None:
        summary = (
            ROOT
            / "results"
            / "benchmarks"
            / "full-all-variants-2026-12-20"
            / "summary.json"
        )
        report = ROOT / "docs" / "benchmarks" / "results.md"
        if not summary.exists() or not report.exists():
            self.skipTest("real summary or report unavailable")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "facts.tsv"
            gen = run_generator(summary, out, report)
            self.assertEqual(gen.returncode, 0, gen.stdout + gen.stderr)
            text = out.read_text(encoding="utf-8")
            self.assertIn("accuracy\tqwen4-speed\thumaneval\t13\t20\t650", text)
            self.assertIn("accuracy\tqwen4-speed\tifeval_jsonl\t20\t20\t1000", text)
            self.assertIn("report_accuracy\tqwen4-speed\tgsm8k\t0", text)
            self.assertIn("report_accuracy\tqwen4-speed\ttruthfulqa\t400", text)
            self.assertIn("report_accuracy\tqwen4-speed\thumaneval\t650", text)
            self.assertIn("report_accuracy\tqwen4-speed\tifeval_jsonl\t1000", text)
            result = run_lean(out)
            self.assertEqual(
                result.returncode,
                0,
                text + "\n" + result.stdout + result.stderr,
            )
            self.assertIn("LEAN_OK 13 models", result.stdout)


if __name__ == "__main__":
    unittest.main()
