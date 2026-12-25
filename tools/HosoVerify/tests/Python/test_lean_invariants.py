#!/usr/bin/env python3
"""Tests for tests/lean/MatrixInvariants.lean and tests/lean/KernelOptInvariants.lean."""

from __future__ import annotations

import copy
import json
import subprocess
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
MATRIX_LEAN = ROOT / "tests" / "lean" / "MatrixInvariants.lean"
ABBA_LEAN = ROOT / "tests" / "lean" / "KernelOptInvariants.lean"
MATRIX_JSON = ROOT / "data" / "benchmarks" / "model_matrix.json"
ABBA_JSON = ROOT / "data" / "benchmarks" / "kernel-abba-2026-12-20.json"
TIMEOUT = 60


def run_lean(
    lean_file: Path, data_file: Path | None = None
) -> subprocess.CompletedProcess[str]:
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

    def test_default_path_passes(self) -> None:
        result = run_lean(MATRIX_LEAN)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LEAN_MATRIX_OK", result.stdout)

    def test_invalid_json_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "matrix.json"
            path.write_text("{not json", encoding="utf-8")
            result = run_lean(MATRIX_LEAN, path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid JSON", result.stdout)

    def test_tampered_matrix_fails(self) -> None:
        def dup_tag(m: dict) -> None:
            m["models"][1]["tag"] = m["models"][0]["tag"]

        def bad_backend(m: dict) -> None:
            m["models"][0]["backend"] = "unknown"

        def bad_sha(m: dict) -> None:
            m["models"][0]["sha256"] = "abc123"

        def non_hex_sha(m: dict) -> None:
            m["models"][0]["sha256"] = "g" * 64

        def empty_tag(m: dict) -> None:
            m["models"][0]["tag"] = ""

        def empty_model_path(m: dict) -> None:
            m["models"][0]["model"] = ""

        def empty_alias(m: dict) -> None:
            m["models"][0]["alias"] = ""

        def zero_context(m: dict) -> None:
            m["models"][0]["max_context"] = 0

        def empty_kv(m: dict) -> None:
            m["models"][0]["kv"] = ""

        def empty_vision(m: dict) -> None:
            m["models"][0]["vision"] = ""

        def empty_gpu(m: dict) -> None:
            m["hardware"]["gpu"] = ""

        def zero_ram(m: dict) -> None:
            m["hardware"]["ram_gb"] = 0

        def empty_os(m: dict) -> None:
            m["hardware"]["os"] = ""

        def benchmark_not_string(m: dict) -> None:
            m["models"][0]["benchmarks"] = [1]

        def context_wrong_type(m: dict) -> None:
            m["models"][0]["max_context"] = "128k"

        def benchmarks_wrong_type(m: dict) -> None:
            m["models"][0]["benchmarks"] = "gsm8k"

        def gpu_wrong_type(m: dict) -> None:
            m["hardware"]["gpu"] = 1

        def os_wrong_type(m: dict) -> None:
            m["hardware"]["os"] = 1

        def tag_wrong_type(m: dict) -> None:
            m["models"][0]["tag"] = 1

        def missing_version(m: dict) -> None:
            del m["version"]

        def missing_hardware(m: dict) -> None:
            del m["hardware"]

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
            "non-hex sha256": non_hex_sha,
            "empty tag": empty_tag,
            "empty model path": empty_model_path,
            "empty alias": empty_alias,
            "zero max_context": zero_context,
            "empty kv": empty_kv,
            "empty vision": empty_vision,
            "empty gpu": empty_gpu,
            "zero ram_gb": zero_ram,
            "empty os": empty_os,
            "benchmark not string": benchmark_not_string,
            "context wrong type": context_wrong_type,
            "benchmarks wrong type": benchmarks_wrong_type,
            "gpu wrong type": gpu_wrong_type,
            "os wrong type": os_wrong_type,
            "tag wrong type": tag_wrong_type,
            "missing version": missing_version,
            "missing hardware": missing_hardware,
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
        jobs = []
        for label, mutate in mutators.items():
            data = copy.deepcopy(self.matrix)
            mutate(data)
            jobs.append((label, data))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda job: (job[0], self._run_case(job[1])), jobs))
        for label, result in results:
            with self.subTest(case=label):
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

    def test_default_path_passes(self) -> None:
        result = run_lean(ABBA_LEAN)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LEAN_KERNEL_OPT_OK", result.stdout)

    def test_invalid_json_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "abba.json"
            path.write_text("{not json", encoding="utf-8")
            result = run_lean(ABBA_LEAN, path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid JSON", result.stdout)

    def test_tampered_abba_fails(self) -> None:
        def wrong_median(d: dict) -> None:
            d["entries"][0]["baseline_median_milli"] += 1

        def wrong_candidate_median(d: dict) -> None:
            d["entries"][0]["candidate_median_milli"] += 1

        def empty_model(d: dict) -> None:
            d["entries"][0]["model"] = ""

        def empty_wave(d: dict) -> None:
            d["entries"][0]["wave"] = ""

        def missing_model(d: dict) -> None:
            del d["entries"][0]["model"]

        def baseline_wrong_type(d: dict) -> None:
            d["entries"][0]["baseline_milli"] = "x"

        def baseline_element_wrong_type(d: dict) -> None:
            d["entries"][0]["baseline_milli"] = [1, "x"]

        def median_wrong_type(d: dict) -> None:
            d["entries"][0]["baseline_median_milli"] = "x"

        def kept_wrong_type(d: dict) -> None:
            d["entries"][0]["kept"] = "yes"

        def parity_note_wrong_type(d: dict) -> None:
            d["entries"][4]["parity_note"] = 1

        def model_wrong_type(d: dict) -> None:
            d["entries"][0]["model"] = 1

        def kept_not_faster(d: dict) -> None:
            d["entries"][0]["candidate_median_milli"] = d["entries"][0][
                "baseline_median_milli"
            ]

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
            "wrong candidate median": wrong_candidate_median,
            "empty model": empty_model,
            "empty wave": empty_wave,
            "missing model": missing_model,
            "baseline wrong type": baseline_wrong_type,
            "baseline element wrong type": baseline_element_wrong_type,
            "median wrong type": median_wrong_type,
            "kept wrong type": kept_wrong_type,
            "parity note wrong type": parity_note_wrong_type,
            "model wrong type": model_wrong_type,
            "kept not faster": kept_not_faster,
            "non-bitwise kept without parity note": nonbitwise_without_note,
            "zero sample": zero_sample,
            "empty candidate samples": empty_samples,
            "wrong schema": bad_schema,
            "empty entries": empty_entries,
        }
        jobs = []
        for label, mutate in mutators.items():
            data = copy.deepcopy(self.abba)
            mutate(data)
            jobs.append((label, data))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda job: (job[0], self._run_case(job[1])), jobs))
        for label, result in results:
            with self.subTest(case=label):
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("LEAN_FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
