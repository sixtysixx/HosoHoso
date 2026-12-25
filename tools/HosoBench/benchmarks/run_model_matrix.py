#!/usr/bin/env python3
"""Manifest-driven benchmark matrix runner for HosoHoso presets and GGUF models.

Runs one model at a time on 127.0.0.1:8099, measures startup and chat speed,
runs quality/tool-calling/vision checks, stops the server, and writes
``<out>/summary.json`` with evidence paths for every number.

Usage:
    python tools/HosoBench/benchmarks/run_model_matrix.py \
        --matrix data/benchmarks/model_matrix.json \
        --out results/benchmarks/full-2026-12-20 \
        --benchmarks mmlu_pro,math500,gsm8k,aime_2025,truthfulqa,ifeval_jsonl,humaneval,bfcl_v3,tool_calling \
        --limit 50 --speed --tool-calling --vision-smoke
    python tools/HosoBench/benchmarks/run_model_matrix.py --matrix data/benchmarks/model_matrix.json --dry-run
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import platform
import re
import signal
import socket
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BIN = ROOT / "bin" / "hosohoso.exe"
BENCH_BIN = ROOT / "bin" / "hosohoso-bench.exe"
LLAMA_BIN_DIR = ROOT / "artifacts" / "llama.cpp" / "build-hoso" / "bin"
LLAMA_BENCH = LLAMA_BIN_DIR / "llama-bench.exe"
LLAMA_PPL = LLAMA_BIN_DIR / "llama-perplexity.exe"
DATASETS_DIR = ROOT / "data" / "benchmarks" / "datasets"
DEFAULT_BASE = "http://127.0.0.1:8099"
DEFAULT_PORT = 8099

try:
    from . import tool_calling as tc
except ImportError:  # executed as a script
    import tool_calling as tc

GENERIC_BENCHMARKS = {
    "mmlu_pro",
    "math500",
    "gsm8k",
    "aime_2025",
    "truthfulqa",
    "bfcl_v3",
    "tool_calling",
}
EVAL_SUITE_BENCHMARKS = {"ifeval_jsonl", "humaneval"}
KNOWN_BENCHMARKS = GENERIC_BENCHMARKS | EVAL_SUITE_BENCHMARKS
REQUIRED_ENTRY_KEYS = (
    "tag",
    "model",
    "backend",
    "alias",
    "max_context",
    "kv",
    "vision",
    "preset",
    "license",
    "sha256",
    "benchmarks",
)
VISION_ON_VALUES = {"on", "dynamic", "true", "yes", "1"}


def python_binary() -> Path:
    candidate = ROOT / ".venv" / "Scripts" / "python.exe"
    if candidate.is_file():
        return candidate
    posix = ROOT / ".venv" / "bin" / "python"
    if posix.is_file():
        return posix
    return Path(sys.executable)


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# manifest and config
# ---------------------------------------------------------------------------
def validate_manifest(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("manifest must be a JSON object")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("manifest must contain a non-empty 'models' list")
    seen: set[str] = set()
    for i, entry in enumerate(models):
        where = f"models[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: expected an object")
        for key in REQUIRED_ENTRY_KEYS:
            if key not in entry:
                raise ValueError(f"{where}: missing required key {key!r}")
        tag = entry["tag"]
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"{where}: tag must be a non-empty string")
        if tag in seen:
            raise ValueError(f"{where}: duplicate tag {tag!r}")
        seen.add(tag)
        if entry["backend"] not in ("native", "gguf"):
            raise ValueError(f"{where}: backend must be 'native' or 'gguf'")
        if not isinstance(entry["model"], str) or not entry["model"].strip():
            raise ValueError(f"{where}: model must be a non-empty string")
        if not isinstance(entry["alias"], str) or not entry["alias"].strip():
            raise ValueError(f"{where}: alias must be a non-empty string")
        max_context = entry["max_context"]
        if (
            isinstance(max_context, bool)
            or not isinstance(max_context, int)
            or max_context <= 0
        ):
            raise ValueError(f"{where}: max_context must be a positive integer")
        if not isinstance(entry["benchmarks"], list) or not all(
            isinstance(b, str) for b in entry["benchmarks"]
        ):
            raise ValueError(f"{where}: benchmarks must be a list of strings")
        unknown = [b for b in entry["benchmarks"] if b not in KNOWN_BENCHMARKS]
        if unknown:
            raise ValueError(f"{where}: unknown benchmarks {unknown}")
    return data


def load_matrix(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_manifest(data)


def resolve_model_path(entry: dict, repo_root: Path) -> Path:
    path = Path(entry["model"])
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def resolve_mmproj_path(entry: dict, repo_root: Path) -> Path | None:
    mmproj = entry.get("mmproj")
    if not mmproj:
        return None
    path = Path(mmproj)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _is_native_nemochonk(entry: dict) -> bool:
    """The native nemochonk adapter is single-slot and rejects --max-running as an unknown flag."""
    if entry.get("backend") != "native":
        return False
    name = Path(str(entry.get("model", ""))).name.lower()
    tag = str(entry.get("tag", "")).lower()
    return "nemochonk" in name or "nemochonk" in tag


def build_server_config(entry: dict, repo_root: Path, port: int = DEFAULT_PORT) -> dict:
    vision = str(entry.get("vision", "off")).strip().lower()
    vision_mode = "dynamic" if vision in VISION_ON_VALUES else "off"
    model_path = resolve_model_path(entry, repo_root)
    model_entry: dict = {
        "model": str(model_path),
        "alias": entry["alias"],
        "vision": vision_mode,
        "gpu": "0",
    }
    if not _is_native_nemochonk(entry):
        model_entry["max-running"] = 1
    return {
        "version": 2,
        "server": {
            "host": "127.0.0.1",
            "port": port,
            "request-lines": False,
        },
        "engine": {
            "max-context": entry["max_context"],
            "kv": entry["kv"],
            "vram-reserve-mib": 1024,
            "ram-reserve-mib": 2048,
        },
        "models": [model_entry],
    }


def startup_timeout_for(entry: dict) -> float:
    if entry.get("startup_timeout"):
        return float(entry["startup_timeout"])
    if entry.get("backend") == "gguf" or "30B" in str(entry.get("model")):
        return 600.0
    return 120.0


# ---------------------------------------------------------------------------
# process and HTTP helpers
# ---------------------------------------------------------------------------
def port_is_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_port_closed(port: int, host: str = "127.0.0.1", timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_is_open(port, host, timeout=0.3):
            return True
        time.sleep(0.25)
    return not port_is_open(port, host, timeout=0.3)


def http_json(
    url: str, method: str = "GET", body: dict | None = None, timeout: float = 60.0
):
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw) if raw else {}


def start_server(entry: dict, config_path: Path, log_path: Path, repo_root: Path):
    config_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(BIN), "serve", "--config", str(config_path)]
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    kwargs: dict = {
        "cwd": str(repo_root),
        "stdout": log_file,
        "stderr": subprocess.STDOUT,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(command, **kwargs)
    except Exception:
        log_file.close()
        raise
    log_file.close()
    return proc, command


def stop_server(
    proc, port: int, host: str = "127.0.0.1", timeout: float = 30.0
) -> dict:
    result = {
        "pid": getattr(proc, "pid", None),
        "method": None,
        "returncode": None,
        "port_closed": None,
        "process_gone": None,
        "errors": [],
    }
    if proc is None:
        result["process_gone"] = True
        result["port_closed"] = not port_is_open(port, host)
        return result
    pid = getattr(proc, "pid", None)
    if os.name == "nt":
        result["method"] = "taskkill"
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"taskkill: {exc}")
    else:
        result["method"] = "killpg"
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"killpg SIGTERM: {exc}")
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"force kill: {exc}")
        try:
            proc.wait(timeout=10)
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"wait: {exc}")
    result["returncode"] = proc.poll()
    result["process_gone"] = proc.poll() is not None
    result["port_closed"] = wait_port_closed(port, host, timeout=timeout)
    return result


def wait_for_health(
    base_url: str,
    timeout: float,
    proc=None,
    poll_interval: float = 1.0,
    log_path: Path | None = None,
) -> tuple[dict, float]:
    started = time.monotonic()
    deadline = started + timeout
    last_error = ""
    while time.monotonic() < deadline:
        if proc is not None:
            code = proc.poll()
            if code is not None:
                tail = ""
                if log_path and log_path.is_file():
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[
                        -1500:
                    ]
                raise RuntimeError(
                    f"server exited early with code {code}: {tail.strip()}"
                )
        try:
            status, body = http_json(base_url.rstrip("/") + "/health", timeout=10)
            if status == 200 and isinstance(body, dict):
                if "loaded" not in body and "loading" not in body:
                    return body, time.monotonic() - started
                if body.get("loaded") is True and body.get("loading") is not True:
                    return body, time.monotonic() - started
                last_error = "model loading"
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(poll_interval)
    raise TimeoutError(
        f"server did not become healthy within {timeout:.0f}s ({last_error})"
    )


# ---------------------------------------------------------------------------
# speed / vision
# ---------------------------------------------------------------------------
SPEED_PROMPT = (
    "Write one concise paragraph explaining why the daytime sky is blue. "
    "Answer directly."
)


def _decode_tokens_per_second(
    usage: dict, timings: dict, latency_s: float, completion_tokens
):
    if isinstance(timings, dict):
        for key in ("predicted_per_second", "decode_tps"):
            value = timings.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return float(value)
        predicted_ms = timings.get("predicted_ms")
        if (
            isinstance(predicted_ms, (int, float))
            and predicted_ms > 0
            and completion_tokens
        ):
            return float(completion_tokens) / (float(predicted_ms) / 1000.0)
        generated = timings.get("generated")
        decode_ms = timings.get("decode_ms")
        if (
            isinstance(generated, (int, float))
            and isinstance(decode_ms, (int, float))
            and decode_ms > 0
        ):
            return float(generated) / (float(decode_ms) / 1000.0)
    if completion_tokens and latency_s > 0:
        return float(completion_tokens) / latency_s
    return None


def measure_speed(
    base_url: str,
    model: str,
    reps: int = 3,
    max_tokens: int = 128,
    timeout: float = 300.0,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    records = []
    errors = []
    for rep in range(reps):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": SPEED_PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        started = time.monotonic()
        try:
            status, data = http_json(url, method="POST", body=body, timeout=timeout)
            latency = time.monotonic() - started
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            decode_tps = _decode_tokens_per_second(
                usage, timings, latency, completion_tokens
            )
            records.append(
                {
                    "rep": rep,
                    "status": status,
                    "latency_s": round(latency, 4),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "decode_tps": round(decode_tps, 3)
                    if decode_tps is not None
                    else None,
                    "usage": usage,
                    "timings": timings,
                }
            )
        except Exception as exc:  # noqa: BLE001
            latency = time.monotonic() - started
            errors.append(f"rep {rep}: {exc}")
            records.append(
                {
                    "rep": rep,
                    "latency_s": round(latency, 4),
                    "error": str(exc),
                }
            )

    def median_of(key: str):
        values = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        return round(statistics.median(values), 4) if values else None

    return {
        "prompt": SPEED_PROMPT,
        "max_tokens": max_tokens,
        "reps": records,
        "errors": errors,
        "median": {
            "latency_s": median_of("latency_s"),
            "prompt_tokens": median_of("prompt_tokens"),
            "completion_tokens": median_of("completion_tokens"),
            "decode_tps": median_of("decode_tps"),
        },
    }


def _make_png(width: int = 64, height: int = 64) -> bytes:
    """A deterministic RGB PNG for the vision smoke test (stdlib only)."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend((x * 4 % 256, y * 4 % 256, 128))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def vision_smoke(base_url: str, model: str, timeout: float = 300.0) -> dict:
    image_b64 = base64.b64encode(_make_png()).decode("ascii")
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in one word."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            }
        ],
        "max_tokens": 256,
        "reasoning_effort": "low",
        "temperature": 0.0,
        "stream": False,
    }
    started = time.monotonic()
    try:
        status, data = http_json(
            base_url.rstrip("/") + "/v1/chat/completions",
            method="POST",
            body=body,
            timeout=timeout,
        )
        latency = time.monotonic() - started
        if isinstance(data, dict) and data.get("error"):
            return {
                "ok": False,
                "latency_s": round(latency, 4),
                "error": str(data["error"]),
                "response": None,
            }
        choice = ((data or {}).get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content")
        ok = status == 200 and isinstance(message, dict) and content is not None
        return {
            "ok": bool(ok),
            "latency_s": round(latency, 4),
            "error": None if ok else "response had no message content",
            "response": content,
            "image": {"width": 64, "height": 64, "format": "png"},
        }
    except Exception as exc:  # noqa: BLE001
        latency = time.monotonic() - started
        return {
            "ok": False,
            "latency_s": round(latency, 4),
            "error": str(exc),
            "response": None,
        }


# ---------------------------------------------------------------------------
# subprocess benchmark helpers
# ---------------------------------------------------------------------------
def run_command(command: list[str], cwd: Path, timeout: float) -> dict:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {
            "command": command,
            "returncode": proc.returncode,
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "timed_out": False,
            "duration_s": round(time.monotonic() - started, 3),
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": exc.stdout or "" if isinstance(exc.stdout, str) else "",
            "stderr": exc.stderr or "" if isinstance(exc.stderr, str) else "",
            "timed_out": True,
            "duration_s": round(time.monotonic() - started, 3),
            "error": f"timeout after {timeout:.0f}s",
        }
    except OSError as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "timed_out": False,
            "duration_s": round(time.monotonic() - started, 3),
            "error": str(exc),
        }


def run_llama_bench(
    entry: dict, repo_root: Path, out_dir: Path, timeout: float
) -> dict:
    model_path = resolve_model_path(entry, repo_root)
    dest_dir = out_dir / "llama-bench"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{entry['tag']}.json"
    command = [
        str(LLAMA_BENCH),
        "-m",
        str(model_path),
        "-p",
        "512",
        "-n",
        "128",
        "-r",
        "3",
        "-o",
        "json",
    ]
    result = run_command(command, repo_root, timeout)
    dest.write_text(result["stdout"], encoding="utf-8")
    parsed = None
    if result["returncode"] == 0:
        try:
            parsed = json.loads(result["stdout"])
        except json.JSONDecodeError as exc:
            result["error"] = f"llama-bench JSON parse error: {exc}"
    return {
        "status": "ok"
        if result["returncode"] == 0
        else ("timeout" if result["timed_out"] else "error"),
        "command": command,
        "returncode": result["returncode"],
        "timed_out": result["timed_out"],
        "duration_s": result["duration_s"],
        "error": result["error"]
        or (result["stderr"][-1000:] if result["returncode"] else None),
        "path": str(dest),
        "results": parsed,
    }


def run_community_bench(
    entry: dict, repo_root: Path, out_dir: Path, timeout: float
) -> dict:
    model_path = resolve_model_path(entry, repo_root)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    base_command = [
        str(BENCH_BIN),
        "--community",
        "--model",
        str(model_path),
        "--submitter",
        "hosohoso",
        "--community-dir",
        str(repo_root / "results" / "community"),
        "--fixtures",
        str(repo_root / "data" / "bench"),
        "--logs",
        str(logs_dir),
        "--power-label",
        "4080S",
    ]
    result = run_command(base_command, repo_root, timeout)
    command = base_command
    attempts = [
        {
            "command": base_command,
            "returncode": result["returncode"],
            "timed_out": result["timed_out"],
            "error": result["error"],
            "stderr_tail": result["stderr"][-500:],
        }
    ]
    combined = result["stdout"] + result["stderr"]
    if (
        result["returncode"] not in (0, None)
        and "--power-label is for an integrated GPU" in combined
    ):
        fallback = []
        skip = False
        for word in base_command:
            if skip:
                skip = False
                continue
            if word == "--power-label":
                skip = True
                continue
            fallback.append(word)
        result = run_command(fallback, repo_root, timeout)
        command = fallback
        attempts.append(
            {
                "command": fallback,
                "returncode": result["returncode"],
                "timed_out": result["timed_out"],
                "error": result["error"],
                "stderr_tail": result["stderr"][-500:],
            }
        )
    log_path = logs_dir / f"{entry['tag']}-community.log"
    log_path.write_text(
        result["stdout"]
        + ("\n--- stderr ---\n" + result["stderr"] if result["stderr"] else ""),
        encoding="utf-8",
    )
    status = (
        "ok"
        if result["returncode"] == 0
        else ("timeout" if result["timed_out"] else "error")
    )
    return {
        "status": status,
        "command": command,
        "attempts": attempts,
        "returncode": result["returncode"],
        "timed_out": result["timed_out"],
        "duration_s": result["duration_s"],
        "error": result["error"]
        or (result["stderr"][-1000:] if result["returncode"] else None),
        "log": str(log_path),
        "output_tail": result["stdout"][-2000:],
    }


def _parse_ppl(text: str):
    matches = re.findall(r"PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", text, re.I)
    if matches:
        return float(matches[-1])
    matches = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", text)
    return float(matches[-1]) if matches else None


def run_ppl_checks(
    entry: dict, repo_root: Path, out_dir: Path, timeout: float
) -> tuple[dict | None, dict | None]:
    model_path = resolve_model_path(entry, repo_root)
    ppl_row = None
    quality_row = None
    if entry["backend"] == "gguf":
        ppl_dir = out_dir / "ppl"
        ppl_dir.mkdir(parents=True, exist_ok=True)
        log_path = ppl_dir / f"{entry['tag']}.log"
        cal_path = repo_root / "artifacts" / "hosohoso" / "calibration.txt"
        if not cal_path.is_file():
            fallback = repo_root / "artifacts" / "swaggifier" / "calibration.txt"
            if fallback.is_file():
                cal_path = fallback
        command = [
            str(LLAMA_PPL),
            "-m",
            str(model_path),
            "-f",
            str(cal_path),
            "-c",
            "2048",
            "-ngl",
            "99",
        ]
        result = run_command(command, repo_root, timeout)
        text = result["stdout"] + "\n" + result["stderr"]
        log_path.write_text(text, encoding="utf-8")
        ppl = _parse_ppl(text) if result["returncode"] == 0 else None
        ppl_row = {
            "status": "ok"
            if result["returncode"] == 0
            else ("timeout" if result["timed_out"] else "error"),
            "ppl": ppl,
            "command": command,
            "returncode": result["returncode"],
            "timed_out": result["timed_out"],
            "error": result["error"],
            "log": str(log_path),
        }
    else:
        reference = _matching_reference(entry, repo_root)
        if reference is None:
            quality_row = {
                "status": "NOT MEASURED",
                "reason": "no matching reference .safetensors under models/",
            }
        else:
            logs_dir = out_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            command = [
                str(BENCH_BIN),
                "--engine",
                str(BIN),
                "--model",
                str(model_path),
                "--quality",
                str(reference),
                "--logs",
                str(logs_dir),
            ]
            result = run_command(command, repo_root, timeout)
            log_path = logs_dir / f"{entry['tag']}-quality.log"
            log_path.write_text(
                result["stdout"] + "\n" + result["stderr"], encoding="utf-8"
            )
            quality_row = {
                "status": "ok"
                if result["returncode"] == 0
                else ("timeout" if result["timed_out"] else "error"),
                "command": command,
                "reference": str(reference),
                "returncode": result["returncode"],
                "timed_out": result["timed_out"],
                "error": result["error"],
                "log": str(log_path),
                "output_tail": result["stdout"][-2000:],
            }
    return ppl_row, quality_row


def _matching_reference(entry: dict, repo_root: Path) -> Path | None:
    models_dir = repo_root / "models"
    if not models_dir.is_dir():
        return None
    stem = Path(entry["model"]).name.split("-")[0].lower()
    for path in sorted(models_dir.glob("*.safetensors")):
        if stem and stem in path.name.lower():
            return path
    return None


# ---------------------------------------------------------------------------
# benchmark commands and aggregation
# ---------------------------------------------------------------------------
def effective_limit(entry: dict, args) -> int:
    return int(entry.get("sample_limit", args.limit))


def effective_max_tokens(entry: dict, args) -> int:
    value = entry.get("max_tokens", getattr(args, "max_tokens", 0))
    return int(value) if value else 0


def benchmark_selection(entry: dict, args) -> list[str]:
    if args.benchmarks:
        selected = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    else:
        selected = list(entry.get("benchmarks") or [])
    if args.tool_calling:
        for name in ("bfcl_v3", "tool_calling"):
            if name not in selected:
                selected.append(name)
    unknown = [b for b in selected if b not in KNOWN_BENCHMARKS]
    if unknown:
        raise ValueError(f"unknown benchmarks: {unknown}")
    return selected


def build_commands(
    entry: dict, args, repo_root: Path, out_dir: Path, base_url: str
) -> dict:
    selected = benchmark_selection(entry, args)
    generic = [b for b in selected if b in GENERIC_BENCHMARKS]
    eval_suite = [b for b in selected if b in EVAL_SUITE_BENCHMARKS]
    model_path = resolve_model_path(entry, repo_root)
    config_path = out_dir / "configs" / f"{entry['tag']}.json"
    commands: dict = {
        "config": str(config_path),
        "server": [str(BIN), "serve", "--config", str(config_path)],
    }
    limit = effective_limit(entry, args)
    max_tokens = effective_max_tokens(entry, args)
    if generic:
        cmd = [
            str(python_binary()),
            str(repo_root / "tools" / "benchmarks" / "run_benchmarks.py"),
            "--base-url",
            base_url.rstrip("/") + "/v1",
            "--model",
            entry["alias"],
            "--datasets",
            ",".join(generic),
            "--limit",
            str(limit),
            "--out",
            str(out_dir / "eval" / f"{entry['tag']}.json"),
        ]
        if max_tokens:
            cmd += ["--max-tokens", str(max_tokens)]
        commands["run_benchmarks"] = cmd
    commands["eval_suite"] = {}
    for bench in eval_suite:
        cmd = [
            str(python_binary()),
            str(repo_root / "scripts" / "eval_suite.py"),
            "--bench",
            bench,
            "--tag",
            entry["tag"],
            "--model",
            entry["alias"],
            "--base-url",
            base_url,
            "--limit",
            str(limit),
            "--out",
            str(out_dir / "eval" / f"{entry['tag']}_{bench}.json"),
        ]
        if max_tokens:
            cmd += ["--max-tokens", str(max_tokens)]
        commands["eval_suite"][bench] = cmd
    if entry["backend"] == "native":
        commands["hosohoso_bench"] = [
            str(BENCH_BIN),
            "--community",
            "--model",
            str(model_path),
            "--submitter",
            "hosohoso",
            "--community-dir",
            str(repo_root / "results" / "community"),
            "--fixtures",
            str(repo_root / "data" / "bench"),
            "--logs",
            str(out_dir / "logs"),
            "--power-label",
            "4080S",
        ]
    else:
        commands["llama_bench"] = [
            str(LLAMA_BENCH),
            "-m",
            str(model_path),
            "-p",
            "512",
            "-n",
            "128",
            "-r",
            "3",
            "-o",
            "json",
        ]
    return commands


def _aggregate_generic_report(report: dict) -> tuple[dict, dict]:
    by_benchmark: dict[str, dict] = {}
    tool_cases = []
    tool_scored = tool_correct = 0
    for record in report.get("results") or []:
        bench = record.get("benchmark") or "unknown"
        bucket = by_benchmark.setdefault(
            bench,
            {"total": 0, "scored": 0, "correct": 0, "errors": 0, "accuracy": None},
        )
        bucket["total"] += 1
        if record.get("error") is not None:
            bucket["errors"] += 1
        if record.get("score") is not None:
            bucket["scored"] += 1
            if record["score"] == 1:
                bucket["correct"] += 1
        if record.get("task_type") == "tool_call":
            tool_scored += 1 if record.get("score") is not None else 0
            tool_correct += 1 if record.get("score") == 1 else 0
        if bench == "tool_calling":
            tool_cases.append(
                {
                    "id": record.get("id"),
                    "score": record.get("score"),
                    "detail": record.get("detail"),
                    "tool_calls": record.get("tool_calls"),
                    "error": record.get("error"),
                }
            )
    for bucket in by_benchmark.values():
        bucket["accuracy"] = (
            bucket["correct"] / bucket["scored"] if bucket["scored"] else None
        )
    tool_summary = {
        "scored": tool_scored,
        "correct": tool_correct,
        "accuracy": (tool_correct / tool_scored) if tool_scored else None,
        "cases": tool_cases,
    }
    return by_benchmark, tool_summary


# ---------------------------------------------------------------------------
# hardware
# ---------------------------------------------------------------------------
def _total_ram_gb():
    try:
        if os.name == "nt":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 1)
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round(pages * page_size / (1024**3), 1)
    except Exception:  # noqa: BLE001
        return None


def collect_hardware(repo_root: Path) -> dict:
    info: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _total_ram_gb(),
        "gpus": [],
        "hosohoso_version": None,
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,power.limit",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if parts and parts[0]:
                    info["gpus"].append(
                        {
                            "name": parts[0],
                            "memory_total": parts[1] if len(parts) > 1 else None,
                            "driver_version": parts[2] if len(parts) > 2 else None,
                            "power_limit": parts[3] if len(parts) > 3 else None,
                        }
                    )
    except Exception as exc:  # noqa: BLE001
        info["gpu_error"] = str(exc)
    try:
        proc = subprocess.run(
            [str(BIN), "--version"], capture_output=True, text=True, timeout=20
        )
        if proc.returncode == 0:
            info["hosohoso_version"] = (
                proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else None
            )
    except Exception:  # noqa: BLE001
        pass
    return info


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def _row_base(entry: dict) -> dict:
    return {
        "tag": entry["tag"],
        "status": "pending",
        "alias": entry["alias"],
        "model": entry["model"],
        "backend": entry["backend"],
        "preset": entry["preset"],
        "license": entry["license"],
        "sha256": entry["sha256"],
        "max_context": entry["max_context"],
        "kv": entry["kv"],
        "vision": entry["vision"],
        "sample_limit": None,
        "max_tokens": None,
        "startup_seconds": None,
        "health": None,
        "startup_error": None,
        "speed": {"chat": None, "hosohoso_bench": None, "llama_bench": None},
        "benchmarks": {},
        "accuracy_by_benchmark": {},
        "tool_call_accuracy": None,
        "tool_calling": {"cases": []},
        "vision_ok": None,
        "vision_smoke": None,
        "ppl": None,
        "quality": None,
        "errors": [],
        "not_measured": [],
        "commands": {},
        "evidence": {},
        "cleanup": None,
    }


def dry_run_entry(
    entry: dict, args, repo_root: Path, out_dir: Path, base_url: str
) -> None:
    commands = build_commands(entry, args, repo_root, out_dir, base_url)
    print(f"DRY_RUN {entry['tag']}")
    print(f"  config: {commands['config']}")
    print("  serve: " + subprocess.list2cmdline(commands["server"]))
    if "run_benchmarks" in commands:
        print(
            "  run_benchmarks: " + subprocess.list2cmdline(commands["run_benchmarks"])
        )
    for bench, cmd in commands.get("eval_suite", {}).items():
        print(f"  eval_suite[{bench}]: " + subprocess.list2cmdline(cmd))
    if "hosohoso_bench" in commands:
        print(
            "  hosohoso_bench: " + subprocess.list2cmdline(commands["hosohoso_bench"])
        )
    if "llama_bench" in commands:
        print("  llama_bench: " + subprocess.list2cmdline(commands["llama_bench"]))
    vision = str(entry.get("vision", "off")).strip().lower()
    if args.vision_smoke and vision in VISION_ON_VALUES:
        print(f"  vision_smoke: POST {base_url}/v1/chat/completions (data-URI PNG)")
    else:
        print("  vision_smoke: NOT MEASURED (vision off or --vision-smoke not set)")
    cleanup = "taskkill /PID <pid> /T /F" if os.name == "nt" else "killpg <pid>"
    print(f"  cleanup: {cleanup}")


def run_entry(
    entry: dict,
    args,
    repo_root: Path,
    out_dir: Path,
    base_url: str,
) -> dict:
    row = _row_base(entry)
    row["sample_limit"] = effective_limit(entry, args)
    row["max_tokens"] = effective_max_tokens(entry, args) or None
    commands = build_commands(entry, args, repo_root, out_dir, base_url)
    row["commands"] = commands
    selected = benchmark_selection(entry, args)
    for bench in KNOWN_BENCHMARKS:
        if bench not in selected:
            row["not_measured"].append(f"benchmark:{bench}")
    if not args.speed:
        row["not_measured"].append("speed")
    if not args.vision_smoke:
        row["not_measured"].append("vision_smoke")
    if not args.ppl:
        row["not_measured"].append("ppl")
    if not args.tool_calling:
        row["not_measured"].append("tool_calling_flag")

    config_path = out_dir / "configs" / f"{entry['tag']}.json"
    config = build_server_config(entry, repo_root, port=args.port)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    row["evidence"]["config"] = str(config_path)
    log_path = out_dir / "logs" / f"{entry['tag']}-server.log"
    row["evidence"]["server_log"] = str(log_path)

    proc = None
    try:
        proc, _ = start_server(entry, config_path, log_path, repo_root)
        health, startup_seconds = wait_for_health(
            base_url,
            startup_timeout_for(entry),
            proc=proc,
            log_path=log_path,
        )
        row["startup_seconds"] = round(startup_seconds, 3)
        row["health"] = health
    except Exception as exc:  # noqa: BLE001
        row["status"] = "failed"
        row["startup_error"] = str(exc)
        row["errors"].append(f"startup: {exc}")
        if proc is not None:
            row["cleanup"] = stop_server(proc, args.port)
        return row

    try:
        # --- speed ---------------------------------------------------------
        if args.speed:
            speed_dir = out_dir / "speed"
            speed_dir.mkdir(parents=True, exist_ok=True)
            chat_speed = measure_speed(
                base_url,
                entry["alias"],
                reps=args.speed_reps,
                max_tokens=128,
                timeout=args.bench_timeout,
            )
            row["speed"]["chat"] = chat_speed
            speed_path = speed_dir / f"{entry['tag']}.json"
            speed_path.write_text(
                json.dumps(chat_speed, indent=2) + "\n", encoding="utf-8"
            )
            row["evidence"]["speed"] = str(speed_path)
            if chat_speed["errors"]:
                row["errors"].extend(chat_speed["errors"])

        # --- quality benchmarks -------------------------------------------
        if "run_benchmarks" in commands:
            cmd = commands["run_benchmarks"]
            res = run_command(cmd, repo_root, timeout=args.bench_timeout)
            report_path = out_dir / "eval" / f"{entry['tag']}.json"
            if res["returncode"] == 0 and report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                by_benchmark, tool_summary = _aggregate_generic_report(report)
                for bench, bucket in by_benchmark.items():
                    bucket["evidence"] = str(report_path)
                    row["benchmarks"][bench] = bucket
                row["accuracy_by_benchmark"].update(
                    {
                        bench: bucket["accuracy"]
                        for bench, bucket in by_benchmark.items()
                    }
                )
                if tool_summary["scored"]:
                    row["tool_call_accuracy"] = tool_summary["accuracy"]
                    row["tool_calling"] = tool_summary
                row["evidence"]["eval"] = str(report_path)
            else:
                error = res["error"] or (
                    res["stderr"][-1000:]
                    if res["stderr"]
                    else f"exit {res['returncode']}"
                )
                row["errors"].append(f"run_benchmarks: {error}")
                for bench in [b for b in selected if b in GENERIC_BENCHMARKS]:
                    row["benchmarks"][bench] = {
                        "status": "ERROR"
                        if not res["timed_out"]
                        else "SKIPPED (timeout)",
                        "error": error,
                        "evidence": None,
                    }

        for bench, cmd in commands.get("eval_suite", {}).items():
            res = run_command(cmd, repo_root, timeout=args.bench_timeout)
            out_path = Path(cmd[cmd.index("--out") + 1])
            if res["returncode"] == 0 and out_path.is_file():
                result = json.loads(out_path.read_text(encoding="utf-8"))
                if bench == "ifeval_jsonl":
                    row["benchmarks"][bench] = {
                        "strict_accuracy": result.get("strict_accuracy"),
                        "loose_accuracy": result.get("loose_accuracy"),
                        "strict_wilson_95": result.get("strict_wilson_95"),
                        "loose_wilson_95": result.get("loose_wilson_95"),
                        "strict_correct": result.get("strict_correct"),
                        "loose_correct": result.get("loose_correct"),
                        "total": result.get("total"),
                        "accuracy": result.get("strict_accuracy"),
                        "evidence": str(out_path),
                    }
                    row["accuracy_by_benchmark"][bench] = result.get("strict_accuracy")
                else:
                    row["benchmarks"][bench] = {
                        "pass_at_1": result.get("pass_at_1"),
                        "accuracy": result.get("pass_at_1", result.get("accuracy")),
                        "correct": result.get("correct"),
                        "total": result.get("total"),
                        "timeouts": result.get("timeouts"),
                        "errors": result.get("errors"),
                        "evidence": str(out_path),
                    }
                    row["accuracy_by_benchmark"][bench] = result.get(
                        "pass_at_1", result.get("accuracy")
                    )
                row["evidence"][bench] = str(out_path)
            else:
                error = res["error"] or (
                    res["stderr"][-1000:]
                    if res["stderr"]
                    else f"exit {res['returncode']}"
                )
                row["errors"].append(f"{bench}: {error}")
                row["benchmarks"][bench] = {
                    "status": "SKIPPED (timeout)" if res["timed_out"] else "ERROR",
                    "error": error,
                    "evidence": None,
                }

        # --- vision smoke --------------------------------------------------
        vision = str(entry.get("vision", "off")).strip().lower()
        if args.vision_smoke and vision in VISION_ON_VALUES:
            smoke = vision_smoke(base_url, entry["alias"], timeout=args.bench_timeout)
            row["vision_smoke"] = smoke
            row["vision_ok"] = smoke["ok"]
            if not smoke["ok"]:
                row["errors"].append(f"vision_smoke: {smoke.get('error')}")
        else:
            reason = (
                "vision off"
                if vision not in VISION_ON_VALUES
                else "--vision-smoke not set"
            )
            row["vision_smoke"] = {
                "ok": None,
                "status": "NOT MEASURED",
                "reason": reason,
            }
            if "vision_smoke" not in row["not_measured"]:
                row["not_measured"].append("vision_smoke")
    except Exception as exc:  # noqa: BLE001
        row["status"] = "failed"
        row["errors"].append(f"runner: {exc}")
    finally:
        row["cleanup"] = stop_server(proc, args.port)
        if row["cleanup"]:
            if not row["cleanup"].get("port_closed"):
                row["errors"].append("cleanup: port still open")
            if not row["cleanup"].get("process_gone"):
                row["errors"].append("cleanup: process still alive")

    # Offline GPU tools run only after the live server has stopped and released the port.
    cleanup = row["cleanup"] or {}
    offline_ok = (
        row["startup_seconds"] is not None
        and cleanup.get("port_closed", True)
        and cleanup.get("process_gone", True)
    )
    if offline_ok and args.speed:
        if entry["backend"] == "native":
            bench = run_community_bench(
                entry, repo_root, out_dir, timeout=args.bench_timeout
            )
            row["speed"]["hosohoso_bench"] = bench
            row["evidence"]["hosohoso_bench_log"] = bench.get("log")
            if bench["status"] != "ok":
                row["errors"].append(
                    f"hosohoso_bench: {bench['status']} {bench.get('error') or ''}".strip()
                )
        else:
            bench = run_llama_bench(
                entry, repo_root, out_dir, timeout=args.bench_timeout
            )
            row["speed"]["llama_bench"] = bench
            row["evidence"]["llama_bench"] = bench.get("path")
            if bench["status"] != "ok":
                row["errors"].append(
                    f"llama_bench: {bench['status']} {bench.get('error') or ''}".strip()
                )
    elif args.speed:
        row["not_measured"].append("offline_bench")

    if offline_ok and args.ppl:
        ppl_row, quality_row = run_ppl_checks(
            entry, repo_root, out_dir, timeout=args.bench_timeout
        )
        row["ppl"] = ppl_row
        row["quality"] = quality_row
        if ppl_row:
            row["evidence"]["ppl_log"] = ppl_row.get("log")
            if ppl_row["status"] != "ok":
                row["errors"].append(f"ppl: {ppl_row['status']}")
        if quality_row:
            if quality_row.get("status") == "NOT MEASURED":
                row["not_measured"].append("quality")
            else:
                row["evidence"]["quality_log"] = quality_row.get("log")
                if quality_row["status"] != "ok":
                    row["errors"].append(f"quality: {quality_row['status']}")
    else:
        reason = "--ppl not set" if not args.ppl else "server did not run"
        row["ppl"] = {"status": "NOT MEASURED", "reason": reason}
        row["quality"] = {"status": "NOT MEASURED", "reason": reason}
        if "quality" not in row["not_measured"]:
            row["not_measured"].append("quality")

    if row["status"] != "failed":
        row["status"] = "ok" if not row["errors"] else "partial"
    return row


def run_matrix(matrix_path: Path, args, repo_root: Path = ROOT) -> dict:
    manifest = load_matrix(matrix_path)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (repo_root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"
    entries = manifest["models"]
    if getattr(args, "models", None):
        wanted = {tag.strip() for tag in args.models.split(",") if tag.strip()}
        entries = [e for e in entries if e["tag"] in wanted]
        missing = wanted - {e["tag"] for e in entries}
        if missing:
            raise ValueError(f"unknown matrix tags: {sorted(missing)}")

    if args.tool_calling:
        tc.write_dataset(DATASETS_DIR / "tool_calling.jsonl")

    hardware = collect_hardware(repo_root)
    summary = {
        "run_tag": out_dir.name,
        "generated_at": now_iso(),
        "matrix": str(matrix_path),
        "hardware": hardware,
        "settings": {
            "benchmarks": args.benchmarks,
            "limit": args.limit,
            "speed": bool(args.speed),
            "speed_reps": args.speed_reps,
            "tool_calling": bool(args.tool_calling),
            "vision_smoke": bool(args.vision_smoke),
            "ppl": bool(args.ppl),
            "base_url": base_url,
            "port": args.port,
            "bench_timeout_s": args.bench_timeout,
            "dry_run": bool(args.dry_run),
        },
        "models": [],
    }

    if args.dry_run:
        for entry in entries:
            dry_run_entry(entry, args, repo_root, out_dir, base_url)
        return summary

    summary_path = out_dir / "summary.json"
    selected_tags = {e["tag"] for e in entries}
    existing_rows: dict[str, dict] = {}
    if getattr(args, "resume", False) and summary_path.is_file():
        try:
            old = json.loads(summary_path.read_text(encoding="utf-8"))
            existing_rows = {
                row["tag"]: row
                for row in old.get("models", [])
                if isinstance(row, dict) and isinstance(row.get("tag"), str)
            }
        except (OSError, json.JSONDecodeError):
            existing_rows = {}
    rows_by_tag: dict[str, dict] = {}
    aborted_reason = None
    for index, entry in enumerate(entries):
        if entry["tag"] not in selected_tags and entry["tag"] in existing_rows:
            rows_by_tag[entry["tag"]] = existing_rows[entry["tag"]]
            continue
        if aborted_reason is not None:
            row = _row_base(entry)
            row["status"] = "skipped"
            row["errors"].append(aborted_reason)
            rows_by_tag[entry["tag"]] = row
            summary["models"] = [
                rows_by_tag.get(e["tag"], existing_rows.get(e["tag"]))
                for e in manifest["models"]
                if e["tag"] in rows_by_tag or e["tag"] in existing_rows
            ]
            summary_path.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            continue
        if port_is_open(args.port):
            aborted_reason = (
                f"port {args.port} is still in use before starting {entry['tag']}"
            )
            row = _row_base(entry)
            row["status"] = "skipped"
            row["errors"].append(aborted_reason)
            rows_by_tag[entry["tag"]] = row
            summary["models"] = [
                rows_by_tag.get(e["tag"], existing_rows.get(e["tag"]))
                for e in manifest["models"]
                if e["tag"] in rows_by_tag or e["tag"] in existing_rows
            ]
            summary_path.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            continue
        row = run_entry(entry, args, repo_root, out_dir, base_url)
        rows_by_tag[entry["tag"]] = row
        summary["models"] = [
            rows_by_tag.get(e["tag"], existing_rows.get(e["tag"]))
            for e in manifest["models"]
            if e["tag"] in rows_by_tag or e["tag"] in existing_rows
        ]
        summary["generated_at"] = now_iso()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        cleanup = row.get("cleanup") or {}
        if (
            cleanup.get("port_closed") is not True
            or cleanup.get("process_gone") is not True
        ):
            # Never run a second model on a dirty GPU/port state.
            if index + 1 < len(entries):
                aborted_reason = f"cleanup failed for {entry['tag']}; refusing to start the next model"
    summary["models"] = [
        rows_by_tag.get(e["tag"], existing_rows.get(e["tag"]))
        for e in manifest["models"]
        if e["tag"] in rows_by_tag or e["tag"] in existing_rows
    ]
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the HosoHoso model/preset benchmark matrix."
    )
    parser.add_argument(
        "--matrix", default=str(ROOT / "data" / "benchmarks" / "model_matrix.json")
    )
    parser.add_argument(
        "--out", default=str(ROOT / "results" / "benchmarks" / "matrix")
    )
    parser.add_argument(
        "--benchmarks",
        default="mmlu_pro,math500,gsm8k,aime_2025,truthfulqa,ifeval_jsonl,humaneval,bfcl_v3,tool_calling",
        help="comma-separated benchmark list",
    )
    parser.add_argument(
        "--models", default="", help="optional comma-separated manifest tags to run"
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--max-tokens", type=int, default=0, help="override run_benchmarks --max-tokens"
    )
    parser.add_argument(
        "--speed", action="store_true", help="measure startup/speed and run bench tools"
    )
    parser.add_argument("--speed-reps", type=int, default=3)
    parser.add_argument(
        "--tool-calling",
        action="store_true",
        help="include deterministic tool-calling suite",
    )
    parser.add_argument(
        "--vision-smoke",
        action="store_true",
        help="send a data-URI PNG to vision models",
    )
    parser.add_argument(
        "--ppl", action="store_true", help="run llama-perplexity/quality checks"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--bench-timeout",
        type=float,
        default=900.0,
        help="timeout per benchmark command (s)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without starting servers"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep existing summary rows for manifest models not selected by --models",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    matrix_path = Path(args.matrix)
    if not matrix_path.is_absolute():
        matrix_path = (Path.cwd() / matrix_path).resolve()
    summary = run_matrix(matrix_path, args, ROOT)
    if args.dry_run:
        return 0
    print(
        json.dumps(
            {
                "run_tag": summary["run_tag"],
                "models": len(summary["models"]),
                "summary": str(
                    (
                        Path(args.out)
                        if Path(args.out).is_absolute()
                        else (ROOT / args.out).resolve()
                    )
                    / "summary.json"
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
