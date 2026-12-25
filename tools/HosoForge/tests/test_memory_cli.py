from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys


from hosoforge.convert import build_plan, convert_model
from hosoforge.memory import MemoryTracker

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_memory_tracker_one_layer_at_a_time() -> None:
    tracker = MemoryTracker()
    assert tracker.report()["max_live_layers"] == 0
    with tracker.layer_ffn(0, 1234):
        assert tracker.live_layers == [0]
        assert tracker.peak_live_ffn_bytes == 1234
        assert tracker.report()["max_live_layers"] == 1
    assert tracker.live_layers == []
    with tracker.layer_ffn(1, 999):
        assert tracker.peak_live_ffn_bytes == 1234
    with tracker.layer_ffn(2, 5000):
        assert tracker.peak_live_ffn_bytes == 5000
    assert tracker.report()["max_live_layers"] == 1
    assert tracker.live_layers == []
    # Nested layers would be observable; pipeline code never nests them.
    with tracker.layer_ffn(0, 10):
        with tracker.layer_ffn(1, 20):
            assert tracker.report()["max_live_layers"] == 2
    assert tracker.live_layers == []
    rep = tracker.report()
    assert rep["peak_live_ffn_bytes"] == 5000
    assert rep["max_live_layers"] == 2
    assert "peak_rss_bytes" in rep and "peak_rss_mib" in rep


def test_build_plan_and_convert_peak_one_layer(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    from hosoforge.arch import detect_architecture
    from hosoforge.gguf_io import GGUFReader

    tracker = MemoryTracker()
    with GGUFReader(tiny_gguf) as r:
        info = detect_architecture(r)
        plan = build_plan(
            r,
            info,
            src_path=tiny_gguf,
            experts=4,
            top_k=2,
            calib=tiny_calib,
            seed=0,
            tracker=tracker,
        )
        rep = plan.plan_report(tracker)
        assert rep["memory"]["max_live_layers"] == 1
        assert tracker.max_concurrent_layers == 1
    # One dense FFN layer is 3 * 128 * 256 floats = 384 KiB; streaming must stay below two full layers.
    layer_bytes = 3 * 128 * 256 * 4
    assert tracker.peak_live_ffn_bytes > 0
    assert tracker.peak_live_ffn_bytes < 2 * layer_bytes
    out = tmp_path / "mem.gguf"
    runner = MemoryTracker()
    report = convert_model(
        tiny_gguf,
        out,
        experts=4,
        top_k=2,
        calib=tiny_calib,
        seed=0,
        report_memory=True,
        tracker=runner,
    )
    assert report["memory"]["max_live_layers"] == 1
    assert runner.max_concurrent_layers == 1
    assert report["memory"]["peak_rss_bytes"] > 0
    assert report["memory"]["peak_live_ffn_bytes"] > 0


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hosoforge", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_cli_plan_convert_prove_oracle_allocate_check(
    tiny_gguf: pathlib.Path, tiny_calib: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    plan_json = tmp_path / "plan.json"
    r = _run(
        "plan",
        "--src",
        str(tiny_gguf),
        "--experts",
        "4",
        "--top-k",
        "2",
        "--shared-fraction",
        "0.1",
        "--grouping",
        "activation",
        "--utilization-budget",
        "3",
        "--calib",
        str(tiny_calib),
        "--json-out",
        str(plan_json),
        "--seed",
        "5",
    )
    assert r.returncode == 0, r.stderr
    plan = json.loads(plan_json.read_text(encoding="utf-8"))
    assert plan["format"] == "hosoforge.plan.v1"
    assert plan["experts"] == 4
    assert plan["top_k_sum"] == 3
    assert len(plan["layers"]) == 2
    assert plan["calib_tokens"] == 128
    assert plan["layers"][0]["layer_type"] == "sliding"
    assert plan["layers"][1]["layer_type"] == "global"
    assert "peak_rss_mib" in plan["memory"]

    moe = tmp_path / "moe.gguf"
    lora = tmp_path / "lora_config.json"
    convert_json = tmp_path / "convert.json"
    r = _run(
        "convert",
        "--src",
        str(tiny_gguf),
        "--out",
        str(moe),
        "--experts",
        "4",
        "--top-k",
        "2",
        "--shared-fraction",
        "0.1",
        "--router-mode",
        "analytical",
        "--skip-vision",
        "--report-memory",
        "--emit-lora-config",
        str(lora),
        "--calib",
        str(tiny_calib),
        "--json-out",
        str(convert_json),
        "--seed",
        "5",
    )
    assert r.returncode == 0, r.stderr
    assert moe.is_file() and lora.is_file()
    conv = json.loads(convert_json.read_text(encoding="utf-8"))
    assert conv["proof"]["passed"] is True
    assert conv["tensors_written"] > 0
    assert conv["lora_config_data"]["r"] == 16
    assert "peak_live_ffn_mib" in conv["memory"]

    proof_json = tmp_path / "proof.json"
    r = _run(
        "prove",
        "--src",
        str(tiny_gguf),
        "--out",
        str(moe),
        "--json-out",
        str(proof_json),
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(proof_json.read_text(encoding="utf-8"))["passed"] is True

    oracle_json = tmp_path / "oracle.json"
    r = _run(
        "oracle",
        "--out",
        str(moe),
        "--tokens",
        "8",
        "--compare",
        "--json-out",
        str(oracle_json),
        "--seed",
        "2",
    )
    assert r.returncode == 0, r.stderr
    oracle = json.loads(oracle_json.read_text(encoding="utf-8"))
    assert oracle["format"] == "hosoforge.oracle.v1"
    assert oracle["compare"] is True
    assert len(oracle["layers"]) == 2
    assert "relative_gap_pct" in oracle["aggregate"]
    assert "top_k_agreement" in oracle["aggregate"]
    assert "runtime_ms" in oracle

    alloc_target = tmp_path / "alloc.gguf"
    shutil.copyfile(moe, alloc_target)
    alloc_json = tmp_path / "alloc.json"
    alloc_manifest = tmp_path / "manifest.json"
    r = _run(
        "allocate",
        "--out",
        str(alloc_target),
        "--budget-bytes",
        "920000",
        "--shared-dtype",
        "Q8_0",
        "--strict-proof",
        "--max-quant-mse",
        "1",
        "--json-out",
        str(alloc_json),
        "--allocation-out",
        str(alloc_manifest),
    )
    assert r.returncode == 0, r.stderr
    alloc = json.loads(alloc_json.read_text(encoding="utf-8"))
    assert alloc["total_bytes"] <= 920000
    assert alloc["within_budget"] is True
    assert alloc["shared_dtype"] == "Q8_0"
    assert alloc["drift"]["mse"] <= 1.0
    assert json.loads(alloc_manifest.read_text(encoding="utf-8")) == alloc

    check_json = tmp_path / "check.json"
    r = _run(
        "gguf-check",
        "--gguf",
        str(alloc_target),
        "--prompt",
        "hello",
        "--json-out",
        str(check_json),
    )
    assert r.returncode == 0, r.stderr
    check = json.loads(check_json.read_text(encoding="utf-8"))
    assert check["passed"] is True
    assert check["errors"] == []
    assert check["info"]["mode"] == "hosoforge_moe"
    assert check["info"]["architecture"] == "qwen35moe"
    assert check["info"]["prompt_token_count"] == 5
    assert check["info"]["vision_tensors_present"]

    # Dense source validates in dense_source mode as well.
    r = _run("gguf-check", "--gguf", str(tiny_gguf), "--prompt", "hello")
    assert r.returncode == 0, r.stderr


def test_cli_failures_loud_and_nonzero(
    tiny_gguf: pathlib.Path, tiny_moe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # Corrupt one shared expert weight and prove must fail loudly (exit 1).
    corrupt = tmp_path / "corrupt.gguf"
    shutil.copyfile(tiny_moe, corrupt)
    from hosoforge.gguf_io import GGUFReader

    with GGUFReader(corrupt) as r:
        ti = r.tensor("blk.0.ffn_up_shexp.weight")
        off = r.data_start + ti.offset
    with corrupt.open("r+b") as fh:
        fh.seek(off)
        fh.write(b"\x00\x00\x80\x3f")  # 1.0 in an F32 weight
    proof_json = tmp_path / "bad_proof.json"
    r = _run(
        "prove",
        "--src",
        str(tiny_gguf),
        "--out",
        str(corrupt),
        "--json-out",
        str(proof_json),
    )
    assert r.returncode == 1
    assert "failed" in r.stderr.lower()
    assert json.loads(proof_json.read_text(encoding="utf-8"))["passed"] is False

    # Impossible allocation returns 2 and keeps the file unchanged.
    alloc = tmp_path / "small.gguf"
    shutil.copyfile(tiny_moe, alloc)
    before = alloc.read_bytes()
    r = _run(
        "allocate",
        "--out",
        str(alloc),
        "--budget-bytes",
        "1000",
        "--shared-dtype",
        "Q8_0",
    )
    assert r.returncode == 2
    assert "error" in r.stderr.lower()
    assert alloc.read_bytes() == before

    # Bad architecture/source errors are also nonzero with a message.
    r = _run("plan", "--src", str(tmp_path / "missing.gguf"))
    assert r.returncode == 2
    assert "error" in r.stderr.lower()
