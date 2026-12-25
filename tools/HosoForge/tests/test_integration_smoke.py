from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest


def test_optional_llama_cpp_smoke(tiny_moe: pathlib.Path) -> None:
    exe = shutil.which("llama-cli") or shutil.which("llama-perplexity")
    if exe is None:
        pytest.skip("llama.cpp binaries are not installed; smoke test skipped")
    r = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0


def test_optional_hosohoso_bench_smoke(tiny_moe: pathlib.Path) -> None:
    root = pathlib.Path(__file__).resolve().parents[2]
    candidates = [
        shutil.which("hosohoso-bench"),
        str(root / "bin" / "hosohoso-bench.exe"),
        str(root / "bin" / "hosohoso-bench"),
    ]
    exe = next((c for c in candidates if c and pathlib.Path(c).is_file()), None)
    if exe is None:
        pytest.skip("hosohoso-bench binary is absent; smoke test skipped")
    r = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)
    assert r.returncode in (0, 1)
