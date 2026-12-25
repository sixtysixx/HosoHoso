#!/usr/bin/env python3
"""Tests for tools/HosoBench/benchmarks/run_model_matrix.py and the matrix manifest."""

from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
BENCH_DIR = ROOT / "tools" / "HosoBench" / "benchmarks"
sys.path.insert(0, str(BENCH_DIR))

import run_model_matrix as rm  # noqa: E402

MATRIX_PATH = ROOT / "data" / "benchmarks" / "model_matrix.json"


def _entry(**overrides) -> dict:
    entry = {
        "tag": "test-native",
        "model": "models/Qwen4-35B-A3B-NVFP4.hosohoso",
        "backend": "native",
        "alias": "test-alias",
        "max_context": 8192,
        "kv": "int8",
        "vision": "off",
        "preset": "--quality-4bit",
        "license": "Apache-2.0",
        "sha256": "0" * 64,
        "benchmarks": ["gsm8k", "bfcl_v3", "tool_calling"],
    }
    entry.update(overrides)
    return entry


class ManifestTests(unittest.TestCase):
    def test_repo_manifest_is_valid_and_covers_matrix(self):
        manifest = rm.load_matrix(MATRIX_PATH)
        tags = {e["tag"] for e in manifest["models"]}
        self.assertEqual(
            tags,
            {
                "nemochonk-native",
                "nemochonk-gguf",
                "nemochonk-iq2xxs",
                "nemochonk-bf16",
                "qwen4-speed",
                "qwen4-nvfp4",
                "qwen4-pruned",
                "qwen4-abliterated-speed",
                "qwen4-abliterated-nvfp4",
                "inkling-mx8",
                "inkling-dq8",
                "muse-q4k",
                "bolt-e4b-q4km",
            },
        )
        for entry in manifest["models"]:
            with self.subTest(tag=entry["tag"]):
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(entry["size_bytes"], 0)
                self.assertIn(entry["backend"], ("native", "gguf"))
                self.assertTrue(entry["license"])
                self.assertTrue(entry["source_url"].startswith("https://"))
        muse = next(e for e in manifest["models"] if e["tag"] == "muse-q4k")
        self.assertEqual(muse["vision"], "on")
        self.assertIn("mmproj", muse)
        self.assertRegex(muse["mmproj_sha256"], r"^[0-9a-f]{64}$")
        bolt = next(e for e in manifest["models"] if e["tag"] == "bolt-e4b-q4km")
        self.assertEqual(bolt["backend"], "gguf")

    def test_validate_manifest_rejects_bad_entries(self):
        with self.assertRaises(ValueError):
            rm.validate_manifest({"models": []})
        with self.assertRaises(ValueError):
            rm.validate_manifest({"models": [{**_entry(), "backend": "other"}]})
        bad = _entry()
        del bad["sha256"]
        with self.assertRaises(ValueError):
            rm.validate_manifest({"models": [bad]})
        with self.assertRaises(ValueError):
            rm.validate_manifest({"models": [_entry(), _entry()]})
        with self.assertRaises(ValueError):
            rm.validate_manifest({"models": [_entry(benchmarks=["unknown"])]})
        with self.assertRaises(ValueError):
            rm.validate_manifest({"models": [_entry(max_context=0)]})


class ConfigTests(unittest.TestCase):
    def test_build_server_config(self):
        cfg = rm.build_server_config(_entry(), ROOT, port=8099)
        self.assertEqual(cfg["version"], 2)
        self.assertEqual(cfg["server"]["host"], "127.0.0.1")
        self.assertEqual(cfg["server"]["port"], 8099)
        self.assertEqual(cfg["engine"]["max-context"], 8192)
        self.assertEqual(cfg["engine"]["kv"], "int8")
        model = cfg["models"][0]
        self.assertTrue(Path(model["model"]).is_absolute())
        self.assertEqual(model["alias"], "test-alias")
        self.assertEqual(model["vision"], "off")
        self.assertEqual(model["gpu"], "0")

        cfg_vision = rm.build_server_config(
            _entry(backend="gguf", vision="on"), ROOT, port=8100
        )
        self.assertEqual(cfg_vision["models"][0]["vision"], "dynamic")
        self.assertEqual(cfg_vision["server"]["port"], 8100)

    def test_mmproj_resolution(self):
        manifest = rm.load_matrix(MATRIX_PATH)
        muse = next(e for e in manifest["models"] if e["tag"] == "muse-q4k")
        path = rm.resolve_mmproj_path(muse, ROOT)
        self.assertIsNotNone(path)
        self.assertEqual(path.name, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
        self.assertIsNone(rm.resolve_mmproj_path(_entry(), ROOT))


class PortAndProcessTests(unittest.TestCase):
    def test_port_helpers(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        self.assertFalse(rm.port_is_open(port))
        self.assertTrue(rm.wait_port_closed(port, timeout=2))

        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        open_port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.assertTrue(rm.port_is_open(open_port))
            self.assertFalse(rm.wait_port_closed(open_port, timeout=0.3))
        finally:
            server.shutdown()
            server.server_close()
        self.assertTrue(rm.wait_port_closed(open_port, timeout=3))

    def test_stop_server_windows_uses_taskkill_tree(self):
        proc = mock.Mock()
        proc.pid = 12345
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        with (
            mock.patch.object(rm.os, "name", "nt"),
            mock.patch.object(rm.subprocess, "run") as run,
            mock.patch.object(rm, "wait_port_closed", return_value=True) as closed,
        ):
            result = rm.stop_server(proc, 8099)
        run.assert_called_once()
        args = run.call_args[0][0]
        self.assertEqual(args[:4], ["taskkill", "/PID", "12345", "/T"])
        self.assertEqual(args[4], "/F")
        closed.assert_called_once()
        self.assertEqual(result["method"], "taskkill")
        self.assertTrue(result["port_closed"])
        self.assertTrue(result["process_gone"])

    def test_stop_server_posix_uses_killpg(self):
        proc = mock.Mock()
        proc.pid = 54321
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        with (
            mock.patch.object(rm.os, "name", "posix"),
            mock.patch.object(rm.os, "getpgid", return_value=54321, create=True),
            mock.patch.object(rm.os, "killpg", create=True) as killpg,
            mock.patch.object(rm, "wait_port_closed", return_value=True),
        ):
            result = rm.stop_server(proc, 8099)
        killpg.assert_called_once()
        self.assertEqual(result["method"], "killpg")
        self.assertTrue(result["port_closed"])


class _FakeProc:
    def __init__(self, pid: int = 11111):
        self.pid = pid
        self._code = None

    def poll(self):
        return self._code

    def wait(self, timeout=None):
        self._code = 0
        return 0


class SummarySchemaTests(unittest.TestCase):
    def _args(self, out_dir: Path, *extra: str):
        argv = [
            "--out",
            str(out_dir),
            "--limit",
            "5",
            "--speed",
            "--tool-calling",
            "--vision-smoke",
            "--benchmarks",
            "gsm8k,ifeval_jsonl,bfcl_v3,tool_calling",
            *extra,
        ]
        return rm.build_parser().parse_args(argv)

    def _fake_run_command(self, cmd, cwd, timeout):
        cmd_text = " ".join(str(c) for c in cmd)
        if "run_benchmarks.py" in cmd_text:
            out_path = Path(cmd[cmd.index("--out") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            results = [
                {
                    "id": "gsm8k:0",
                    "benchmark": "gsm8k",
                    "task_type": "math",
                    "score": 1,
                    "error": None,
                    "detail": {},
                },
                {
                    "id": "bfcl_v3:0",
                    "benchmark": "bfcl_v3",
                    "task_type": "tool_call",
                    "score": 1,
                    "error": None,
                    "detail": {},
                    "tool_calls": [{"id": "c1"}],
                },
                {
                    "id": "tool_calling:single_call",
                    "benchmark": "tool_calling",
                    "task_type": "tool_call",
                    "score": 1,
                    "error": None,
                    "detail": {},
                    "tool_calls": [{"id": "c2"}],
                },
            ]
            report = {
                "model": "test-alias",
                "summary": {"tool_call_accuracy": 1.0},
                "results": results,
            }
            out_path.write_text(json.dumps(report), encoding="utf-8")
            return {
                "command": cmd,
                "returncode": 0,
                "stdout": "EVAL_DONE\n",
                "stderr": "",
                "timed_out": False,
                "duration_s": 0.1,
                "error": None,
            }
        if "eval_suite.py" in cmd_text:
            out_path = Path(cmd[cmd.index("--out") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            result = {
                "bench": "ifeval_jsonl",
                "strict_correct": 1,
                "loose_correct": 1,
                "total": 1,
                "strict_accuracy": 1.0,
                "loose_accuracy": 1.0,
                "strict_wilson_95": [0.2, 1.0],
                "loose_wilson_95": [0.2, 1.0],
            }
            out_path.write_text(json.dumps(result), encoding="utf-8")
            return {
                "command": cmd,
                "returncode": 0,
                "stdout": "",
                "stderr": "",
                "timed_out": False,
                "duration_s": 0.1,
                "error": None,
            }
        raise AssertionError(f"unexpected command: {cmd}")

    def test_run_matrix_writes_summary_schema_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            matrix = tmp / "matrix.json"
            matrix.write_text(
                json.dumps({"models": [_entry(vision="on")]}), encoding="utf-8"
            )
            out_dir = tmp / "out"
            args = self._args(out_dir)
            fake_proc = _FakeProc()
            cleanup_calls = []

            def fake_stop(proc, port, **kwargs):
                cleanup_calls.append(proc.pid)
                return {
                    "pid": proc.pid,
                    "method": "taskkill",
                    "returncode": 0,
                    "port_closed": True,
                    "process_gone": True,
                    "errors": [],
                }

            with (
                mock.patch.object(rm, "port_is_open", return_value=False),
                mock.patch.object(
                    rm, "start_server", return_value=(fake_proc, ["serve"])
                ) as start,
                mock.patch.object(
                    rm,
                    "wait_for_health",
                    return_value=({"status": "ok", "model": "test-alias"}, 1.25),
                ),
                mock.patch.object(
                    rm,
                    "measure_speed",
                    return_value={
                        "prompt": "p",
                        "max_tokens": 128,
                        "reps": [{"rep": 0, "latency_s": 1.0}],
                        "errors": [],
                        "median": {
                            "latency_s": 1.0,
                            "prompt_tokens": 10,
                            "completion_tokens": 20,
                            "decode_tps": 20.0,
                        },
                    },
                ),
                mock.patch.object(
                    rm,
                    "run_community_bench",
                    return_value={
                        "status": "ok",
                        "command": ["bench"],
                        "attempts": [],
                        "returncode": 0,
                        "timed_out": False,
                        "duration_s": 1.0,
                        "error": None,
                        "log": str(out_dir / "logs" / "test-native-community.log"),
                        "output_tail": "ok",
                    },
                ),
                mock.patch.object(
                    rm,
                    "vision_smoke",
                    return_value={
                        "ok": True,
                        "latency_s": 0.5,
                        "error": None,
                        "response": "red",
                    },
                ),
                mock.patch.object(
                    rm, "run_command", side_effect=self._fake_run_command
                ),
                mock.patch.object(rm, "stop_server", side_effect=fake_stop),
                mock.patch.object(
                    rm, "collect_hardware", return_value={"gpus": [], "cpu_count": 12}
                ),
            ):
                rm.run_matrix(matrix, args, ROOT)

            start.assert_called_once()
            self.assertEqual(cleanup_calls, [fake_proc.pid])
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["hardware"]["cpu_count"], 12)
            self.assertIn("settings", on_disk)
            self.assertEqual(len(on_disk["models"]), 1)
            row = on_disk["models"][0]
            self.assertEqual(row["tag"], "test-native")
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["startup_seconds"], 1.25)
            self.assertEqual(row["speed"]["chat"]["median"]["decode_tps"], 20.0)
            self.assertEqual(row["speed"]["hosohoso_bench"]["status"], "ok")
            self.assertEqual(row["accuracy_by_benchmark"]["gsm8k"], 1.0)
            self.assertEqual(row["benchmarks"]["ifeval_jsonl"]["strict_accuracy"], 1.0)
            self.assertEqual(row["tool_call_accuracy"], 1.0)
            self.assertEqual(len(row["tool_calling"]["cases"]), 1)
            self.assertTrue(row["vision_ok"])
            self.assertEqual(row["cleanup"]["port_closed"], True)
            self.assertIn("server_log", row["evidence"])
            self.assertIn("eval", row["evidence"])
            self.assertIn("ifeval_jsonl", row["evidence"])
            self.assertTrue(row["commands"]["server"])
            self.assertEqual(row["ppl"]["status"], "NOT MEASURED")
            self.assertIn("quality", row["not_measured"])

    def test_clean_failed_startup_continues_to_next_model(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            matrix = tmp / "matrix.json"
            matrix.write_text(
                json.dumps({"models": [_entry(tag="first"), _entry(tag="second")]}),
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            args = self._args(out_dir)
            fake_proc = _FakeProc(22222)
            stop_calls = []

            def fake_stop(proc, port, **kwargs):
                stop_calls.append(proc.pid)
                return {
                    "pid": proc.pid,
                    "method": "taskkill",
                    "returncode": 0,
                    "port_closed": True,
                    "process_gone": True,
                    "errors": [],
                }

            with (
                mock.patch.object(rm, "port_is_open", return_value=False),
                mock.patch.object(
                    rm, "start_server", return_value=(fake_proc, ["serve"])
                ),
                mock.patch.object(
                    rm, "wait_for_health", side_effect=TimeoutError("startup timeout")
                ),
                mock.patch.object(rm, "stop_server", side_effect=fake_stop),
                mock.patch.object(rm, "collect_hardware", return_value={}),
            ):
                summary = rm.run_matrix(matrix, args, ROOT)

            self.assertEqual(stop_calls, [fake_proc.pid, fake_proc.pid])
            self.assertEqual(
                [r["status"] for r in summary["models"]], ["failed", "failed"]
            )
            self.assertIn("startup timeout", summary["models"][0]["startup_error"])
            self.assertIn("startup timeout", summary["models"][1]["startup_error"])

    def test_dirty_cleanup_skips_next_model(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            matrix = tmp / "matrix.json"
            matrix.write_text(
                json.dumps({"models": [_entry(tag="first"), _entry(tag="second")]}),
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            args = self._args(out_dir)
            fake_proc = _FakeProc(22223)
            stop_calls = []

            def fake_stop(proc, port, **kwargs):
                stop_calls.append(proc.pid)
                return {
                    "pid": proc.pid,
                    "method": "taskkill",
                    "returncode": 0,
                    "port_closed": False,
                    "process_gone": True,
                    "errors": [],
                }

            with (
                mock.patch.object(rm, "port_is_open", return_value=False),
                mock.patch.object(
                    rm, "start_server", return_value=(fake_proc, ["serve"])
                ),
                mock.patch.object(
                    rm, "wait_for_health", side_effect=TimeoutError("startup timeout")
                ),
                mock.patch.object(rm, "stop_server", side_effect=fake_stop),
                mock.patch.object(rm, "collect_hardware", return_value={}),
            ):
                summary = rm.run_matrix(matrix, args, ROOT)

            self.assertEqual(stop_calls, [fake_proc.pid])
            self.assertEqual(
                [r["status"] for r in summary["models"]], ["failed", "skipped"]
            )
            self.assertIn("cleanup failed", summary["models"][1]["errors"][0])

    def test_dry_run_never_starts_server(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            matrix = tmp / "matrix.json"
            matrix.write_text(json.dumps({"models": [_entry()]}), encoding="utf-8")
            out_dir = tmp / "out"
            buf = io.StringIO()
            with (
                mock.patch.object(
                    rm, "start_server", side_effect=AssertionError("must not start")
                ),
                mock.patch.object(rm, "collect_hardware", return_value={}),
            ):
                with contextlib.redirect_stdout(buf):
                    rc = rm.main(
                        [
                            "--matrix",
                            str(matrix),
                            "--out",
                            str(out_dir),
                            "--dry-run",
                            "--benchmarks",
                            "gsm8k,ifeval_jsonl,bfcl_v3,tool_calling",
                            "--limit",
                            "5",
                            "--speed",
                            "--tool-calling",
                            "--vision-smoke",
                        ]
                    )
            self.assertEqual(rc, 0)
            output = buf.getvalue()
            self.assertIn("DRY_RUN test-native", output)
            self.assertIn("serve:", output)
            self.assertIn("hosohoso.exe", output)
            self.assertIn("run_benchmarks.py", output)
            self.assertIn("eval_suite.py", output)
            self.assertIn("hosohoso_bench", output)
            self.assertFalse((out_dir / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
