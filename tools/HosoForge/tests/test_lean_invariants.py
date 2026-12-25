"""Tests for tests/lean/AllocationInvariants.lean: every invariant branch passes
on a valid manifest and fails on a tampered one."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAN_FILE = ROOT / "tests" / "lean" / "AllocationInvariants.lean"
TIMEOUT = 60


def run_lean(data: object | None) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as td:
        cmd = ["lean", "--run", str(LEAN_FILE)]
        if data is not None:
            path = Path(td) / "manifest.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            cmd.append(str(path))
        return subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
        )


def manifest() -> dict:
    return {
        "format": "hosoforge.allocation.v1",
        "path": "tiny.gguf",
        "budget_bytes": 1000000,
        "total_bytes": 600,
        "within_budget": True,
        "file_size_before": 500,
        "file_size_after": 600,
        "tensor_data_bytes": 400,
        "fixed_overhead_bytes": 100,
        "shared_bytes": 120,
        "routed_bytes": 360,
        "shared_dtype": "Q8_0",
        "max_dtype": "BF16",
        "tiers": ["Q2_0", "Q4_0", "Q8_0", "F16", "BF16"],
        "dtype_histogram": {"Q8_0": 4},
        "layers": [
            {
                "layer": 0,
                "shared": {
                    "dtype": "Q8_0",
                    "width": 4,
                    "elements": 3 * 8 * 4,
                    "bytes": 60,
                },
                "experts": [
                    {
                        "expert": 0,
                        "dtype": "Q8_0",
                        "count": 4,
                        "padded_width": 6,
                        "elements": 3 * 8 * 6,
                        "bytes": 90,
                        "score": 1.0,
                    },
                    {
                        "expert": 1,
                        "dtype": "Q8_0",
                        "count": 4,
                        "padded_width": 6,
                        "elements": 3 * 8 * 6,
                        "bytes": 90,
                        "score": 1.0,
                    },
                ],
                "bytes": 60 + 180,
                "tensor_layout": "fused",
            },
            {
                "layer": 1,
                "shared": {
                    "dtype": "Q8_0",
                    "width": 4,
                    "elements": 3 * 8 * 4,
                    "bytes": 60,
                },
                "experts": [
                    {
                        "expert": 0,
                        "dtype": "Q8_0",
                        "count": 4,
                        "padded_width": 6,
                        "elements": 3 * 8 * 6,
                        "bytes": 90,
                        "score": 1.0,
                    },
                    {
                        "expert": 1,
                        "dtype": "Q8_0",
                        "count": 4,
                        "padded_width": 6,
                        "elements": 3 * 8 * 6,
                        "bytes": 90,
                        "score": 1.0,
                    },
                ],
                "bytes": 60 + 180,
                "tensor_layout": "fused",
            },
        ],
        "strict_proof": True,
        "max_quant_mse": 0.01,
        "drift": {
            "samples_per_layer": 4,
            "seed": 0,
            "reference": "ref.gguf",
            "candidate": "cand.gguf",
            "mse": 0.001,
            "max_abs_err": 0.01,
            "cosine_similarity": 0.999,
            "layers": [
                {
                    "layer": 0,
                    "mse": 0.001,
                    "max_abs_err": 0.01,
                    "cosine_similarity": 0.999,
                },
                {
                    "layer": 1,
                    "mse": 0.001,
                    "max_abs_err": 0.01,
                    "cosine_similarity": 0.999,
                },
            ],
        },
        "memory": {"peak_rss_mib": 10.0},
    }


class AllocationInvariantsTest(unittest.TestCase):
    def setUp(self) -> None:
        if shutil.which("lean") is None:
            self.skipTest("lean not on PATH")

    def test_valid_manifest_passes(self) -> None:
        result = run_lean(manifest())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("LEAN_ALLOCATION_OK", result.stdout)

    def test_no_budget_and_unconstrained_passes(self) -> None:
        data = manifest()
        data["budget_bytes"] = None
        result = run_lean(data)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_mixed_experts_use_per_expert_layout(self) -> None:
        data = manifest()
        data["layers"][0]["experts"][1]["dtype"] = "Q8_0"
        data["layers"][0]["experts"][1]["dtype"] = "F16"
        data["layers"][0]["tensor_layout"] = "per_expert"
        data["dtype_histogram"] = {"Q8_0": 3, "F16": 1}
        result = run_lean(data)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_usage_and_bad_json_fail(self) -> None:
        result = run_lean(None)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LEAN_FAIL", result.stdout)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "manifest.json"
            path.write_text("not json", encoding="utf-8")
            result = subprocess.run(
                ["lean", "--run", str(LEAN_FILE), str(path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid JSON", result.stdout)

    def test_every_invariant_branch_fails_when_tampered(self) -> None:
        cases: list[tuple[str, object]] = []

        def add(label: str, mutate) -> None:
            data = copy.deepcopy(manifest())
            mutate(data)
            cases.append((label, data))

        # Manifest header fields.
        add("format mismatch", lambda d: d.update(format="wrong"))
        add("path empty", lambda d: d.update(path=""))
        add("path wrong type", lambda d: d.update(path=1))
        add("missing total_bytes", lambda d: d.pop("total_bytes"))
        add("budget not number", lambda d: d.update(budget_bytes="big"))
        add("budget not positive", lambda d: d.update(budget_bytes=0))
        add("within_budget wrong type", lambda d: d.update(within_budget="yes"))
        add("within_budget false", lambda d: d.update(within_budget=False))
        add("over budget", lambda d: d.update(budget_bytes=1))
        add("over budget wrong type", lambda d: d.update(total_bytes="600"))
        add("total_bytes zero", lambda d: d.update(total_bytes=0))
        add("file_size_before zero", lambda d: d.update(file_size_before=0))
        add("file_size_after zero", lambda d: d.update(file_size_after=0))
        add("tensor_data_bytes zero", lambda d: d.update(tensor_data_bytes=0))
        add("fixed overhead wrong type", lambda d: d.update(fixed_overhead_bytes="x"))
        add("shared_dtype unknown", lambda d: d.update(shared_dtype="Q4_0"))
        add("max_dtype unknown", lambda d: d.update(max_dtype="FP8"))
        add("tiers entry not string", lambda d: d.update(tiers=["Q8_0", 1]))
        add("tiers empty", lambda d: d.update(tiers=[]))
        add("tiers unknown", lambda d: d.update(tiers=["Q8_0", "BAD"]))
        add("tiers unordered", lambda d: d.update(tiers=["Q8_0", "Q4_0", "BF16"]))
        add("tiers last not max", lambda d: d.update(tiers=["Q8_0", "F16"]))
        add("strict_proof wrong type", lambda d: d.update(strict_proof="yes"))
        add("max_quant_mse negative", lambda d: d.update(max_quant_mse=-0.1))
        add("max_quant_mse wrong type", lambda d: d.update(max_quant_mse="x"))
        add("memory wrong type", lambda d: d.update(memory=[]))

        # Layers.
        add("layers empty", lambda d: d.update(layers=[]))
        add("layer index wrong type", lambda d: d["layers"][0].update(layer="0"))
        add("layer index mismatch", lambda d: d["layers"][0].update(layer=1))
        add("shared width zero", lambda d: d["layers"][0]["shared"].update(width=0))
        add(
            "shared elements not divisible",
            lambda d: d["layers"][0]["shared"].update(elements=7),
        )
        add(
            "shared embedding zero",
            lambda d: d["layers"][0]["shared"].update(elements=0),
        )
        add(
            "embedding length mismatch",
            lambda d: d["layers"][1]["shared"].update(elements=3 * 9 * 4, bytes=60),
        )
        add("shared bytes zero", lambda d: d["layers"][0]["shared"].update(bytes=0))
        add(
            "shared dtype mismatch",
            lambda d: d["layers"][0]["shared"].update(dtype="F16"),
        )
        add("shared dtype empty", lambda d: d["layers"][0]["shared"].update(dtype=""))
        add("experts empty", lambda d: d["layers"][0].update(experts=[]))
        add(
            "expert count mismatch",
            lambda d: d["layers"][0].update(experts=d["layers"][0]["experts"][:1]),
        )
        add(
            "expert index mismatch",
            lambda d: d["layers"][0]["experts"][0].update(expert=1),
        )
        add(
            "expert dtype unknown",
            lambda d: d["layers"][0]["experts"][0].update(dtype="F32"),
        )
        add(
            "expert dtype not in tiers",
            lambda d: d["layers"][0]["experts"][0].update(dtype="Q2_0"),
        )
        add("expert count zero", lambda d: d["layers"][0]["experts"][0].update(count=0))
        add(
            "expert padded width zero",
            lambda d: d["layers"][0]["experts"][0].update(padded_width=0),
        )
        add(
            "expert padded width mismatch",
            lambda d: d["layers"][0]["experts"][1].update(padded_width=7),
        )
        add(
            "expert elements wrong",
            lambda d: d["layers"][0]["experts"][0].update(elements=1),
        )
        add("expert bytes zero", lambda d: d["layers"][0]["experts"][0].update(bytes=0))
        add(
            "expert score wrong type",
            lambda d: d["layers"][0]["experts"][0].update(score="x"),
        )
        add("layer bytes wrong", lambda d: d["layers"][0].update(bytes=1))
        add(
            "layer layout wrong",
            lambda d: d["layers"][0].update(tensor_layout="per_expert"),
        )
        add("layer layout empty", lambda d: d["layers"][0].update(tensor_layout=""))
        add("shared_bytes mismatch", lambda d: d.update(shared_bytes=1))
        add("routed_bytes mismatch", lambda d: d.update(routed_bytes=1))

        # Histogram.
        add("histogram wrong type", lambda d: d.update(dtype_histogram=[]))
        add("histogram empty", lambda d: d.update(dtype_histogram={}))
        add(
            "histogram value wrong type",
            lambda d: d.update(dtype_histogram={"Q8_0": "2"}),
        )
        add("histogram value zero", lambda d: d.update(dtype_histogram={"Q8_0": 0}))
        add(
            "histogram unknown dtype",
            lambda d: d.update(dtype_histogram={"Q8_0": 4, "F32": 1}),
        )
        add("histogram count mismatch", lambda d: d.update(dtype_histogram={"Q8_0": 3}))

        def mixed_manifest(d: dict) -> None:
            d["layers"][0]["experts"][1]["dtype"] = "F16"
            d["layers"][0]["tensor_layout"] = "per_expert"
            d["dtype_histogram"] = {"Q8_0": 3}

        add("histogram missing dtype", mixed_manifest)

        # Drift.
        add("drift missing", lambda d: d.pop("drift"))
        add("samples zero", lambda d: d["drift"].update(samples_per_layer=0))
        add("samples wrong type", lambda d: d["drift"].update(samples_per_layer="4"))
        add("seed wrong type", lambda d: d["drift"].update(seed="0"))
        add("reference empty", lambda d: d["drift"].update(reference=""))
        add("candidate wrong type", lambda d: d["drift"].update(candidate=1))
        add("mse wrong type", lambda d: d["drift"].update(mse="x"))
        add("mse negative", lambda d: d["drift"].update(mse=-1.0))
        add("max_abs_err negative", lambda d: d["drift"].update(max_abs_err=-1.0))
        add("cosine out of range", lambda d: d["drift"].update(cosine_similarity=2.0))
        add("strict aggregate mse", lambda d: d["drift"].update(mse=0.5))
        add("drift layers wrong type", lambda d: d["drift"].update(layers={}))
        add(
            "drift layers count mismatch",
            lambda d: d["drift"].update(layers=d["drift"]["layers"][:1]),
        )
        add(
            "drift layer index mismatch",
            lambda d: d["drift"]["layers"][0].update(layer=1),
        )
        add(
            "drift layer mse negative",
            lambda d: d["drift"]["layers"][0].update(mse=-1.0),
        )
        add(
            "drift layer max_abs_err negative",
            lambda d: d["drift"]["layers"][0].update(max_abs_err=-1.0),
        )
        add(
            "drift layer cosine out of range",
            lambda d: d["drift"]["layers"][0].update(cosine_similarity=-2.0),
        )
        add("strict layer mse", lambda d: d["drift"]["layers"][0].update(mse=0.5))

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda job: (job[0], run_lean(job[1])), cases))
        for label, result in results:
            with self.subTest(case=label):
                self.assertNotEqual(result.returncode, 0, label + ": " + result.stdout)
                self.assertIn("LEAN_FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
