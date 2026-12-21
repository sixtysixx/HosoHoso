#!/usr/bin/env python3
"""Tests for tests/lean/MatrixInvariants.lean and tests/lean/KernelOptInvariants.lean."""
from __future__ import annotations

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX_LEAN = ROOT / "tests" / "lean" / "MatrixInvariants.lean"
ABBA_LEAN = ROOT / "tests" / "lean" / "KernelOptInvariants.lean"
MATRIX_JSON = ROOT / "data" / "benchmarks" / "model_matrix.json"
ABBA_JSON = ROOT / "data" / "benchmarks" / "kernel-abba-2026-12-20.json"
TIMEOUT = 60


def run_lean(lean_file: Path, data_file: Path | None = None) -> subprocess.CompletedProcess[str]:
    cmd = ["lean", "--run", str(lean_file)]
    if data_file is not None:
        cmd.append(str(data_file))
    return subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
    )


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class MatrixInvariantsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = json.loads(MATRIX_JSON.read_text(encoding="utf-8"))

    def _run_case(self, data: object) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "matrix.json"
            write_json(path, data)
            return run_lean(MATRIX_LEAN, path)

    def test_real_matrix_passes(self) -> None:
        result = run_lean(MATRIX_LEAN, MATRIX_JSON)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LEAN_MATRIX_OK 13 models", result.stdout)

    def test_tampered_matrix_fails(self) -> None:
        def dup_tag(m: dict) -> None:
            m["models"][1]["tag"] = m["models"][0]["tag"]

        def bad_backend(m: dict) -> None:
            m["models"][0]["backend"] = "unknown"

        def bad_sha(m: dict) -> None:
            m["models"][0]["sha256"] = "abc123"

        def low_sample_limit(m: dict) -> None:
            m["models"][0]["sample_limit"] = 1

        def low_max_tokens(m: dict) -> None:
            m["models"][0]["max_tokens"] = 16

        def low_startup_timeout(m: dict) -> None:
            m["models"][0]["startup_timeout"] = 30

        def empty_benchmarks(m: dict) -> None:
            m["models"][0]["benchmarks"] = []

        def duplicate_benchmark(m: dict) -> None:
            m["models"][0]["benchmarks"] = ["gsm8k", "gsm8k"]

        def zero_size(m: dict) -> None:
            m["models"][0]["size_bytes"] = 0

        def missing_field(m: dict) -> None:
            del m["models"][0]["model"]

        def bad_version(m: dict) -> None:
            m["version"] = 2

        def no_models(m: dict) -> None:
            m["models"] = []

        mutators = {
            "duplicate tag": dup_tag,
            "invalid backend": bad_backend,
            "bad sha256": bad_sha,
            "sample_limit below 20": low_sample_limit,
            "max_tokens below 1024": low_max_tokens,
            "startup_timeout below 900": low_startup_timeout,
            "empty benchmarks": empty_benchmarks,
            "duplicate benchmark": duplicate_benchmark,
            "zero size_bytes": zero_size,
            "missing model field": missing_field,
            "bad version": bad_version,
            "empty model list": no_models,
        }
        for label, mutate in mutators.items():
            with self.subTest(case=label):
                data = copy.deepcopy(self.matrix)
                mutate(data)
                result = self._run_case(data)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("LEAN_FAIL", result.stdout)


class KernelOptInvariantsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.abba = json.loads(ABBA_JSON.read_text(encoding="utf-8"))

    def _run_case(self, data: object) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "abba.json"
            write_json(path, data)
            return run_lean(ABBA_LEAN, path)

    def test_real_abba_passes(self) -> None:
        result = run_lean(ABBA_LEAN, ABBA_JSON)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LEAN_KERNEL_OPT_OK 5 entries, 3 kept", result.stdout)

    def test_tampered_abba_fails(self) -> None:
        def wrong_median(d: dict) -> None:
            d["entries"][0]["baseline_median_milli"] += 1

        def kept_not_faster(d: dict) -> None:
            d["entries"][0]["candidate_median_milli"] = d["entries"][0]["baseline_median_milli"]

        def nonbitwise_without_note(d: dict) -> None:
            e = d["entries"][4]
            self.assertFalse(e["bitwise_identical"])
            e["parity_note"] = ""

        def zero_sample(d: dict) -> None:
            d["entries"][0]["baseline_milli"] = [0, 84540]
            d["entries"][0]["baseline_median_milli"] = 42270

        def empty_samples(d: dict) -> None:
            d["entries"][0]["candidate_milli"] = []

        def bad_schema(d: dict) -> None:
            d["schema"] = "wrong"

        def empty_entries(d: dict) -> None:
            d["entries"] = []

        mutators = {
            "wrong median": wrong_median,
            "kept not faster": kept_not_faster,
            "non-bitwise kept without parity note": nonbitwise_without_note,
            "zero sample": zero_sample,
            "empty candidate samples": empty_samples,
            "wrong schema": bad_schema,
            "empty entries": empty_entries,
        }
        for label, mutate in mutators.items():
            with self.subTest(case=label):
                data = copy.deepcopy(self.abba)
                mutate(data)
                result = self._run_case(data)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("LEAN_FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
