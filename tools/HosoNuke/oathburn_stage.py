#!/usr/bin/env python3
"""Optional uncensoring stage: run Oathburn on a Hugging Face checkpoint.

Oathburn (https://github.com/Oathbreaker-AI/oathburn) is a maintained fork of
Heretic that automatically finds refusal directions and saves an abliterated
Hugging Face checkpoint without training. This stage runs it non-interactively
and writes a config TOML plus progress/report JSON beside the saved checkpoint.

The saved directory can then be converted with:

    python tools/HosoBuild/convert.py --checkpoint <SAVE_DIR> --out model.hosohoso

or converted to a BF16 GGUF and fed to tools/HosoCompress/auto_compress.py.

Safety: abliteration removes refusal behavior. It is a research and red-team
tool; you are responsible for use and license compliance.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OATHBURN_URL = "https://github.com/Oathbreaker-AI/oathburn"
DEFAULT_TRIALS = 20
EXPORT_STRATEGIES = ("merge", "adapter")
QUANTIZATIONS = ("none", "bnb_4bit")
CHECKPOINT_ACTIONS = ("continue", "restart")


class OathburnError(RuntimeError):
    pass


def _toml_string(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def resolve_oathburn_command(binary=None) -> list[str]:
    if binary:
        return [str(binary)] if isinstance(binary, str) else [str(x) for x in binary]
    env = os.environ.get("OATHBURN_BIN")
    if env:
        return [env]
    found = shutil.which("oathburn")
    if found:
        return [found]
    if importlib.util.find_spec("oathburn") is not None:
        return [sys.executable, "-c", "from oathburn.main import main; main()"]
    raise OathburnError(
        "Oathburn is not installed. Install it with `pip install -U oathburn` "
        "(or `uv tool install oathburn`), or set OATHBURN_BIN / --oathburn-bin. "
        f"See {OATHBURN_URL}"
    )


def checkpoint_is_ready(save_dir: Path) -> bool:
    save_dir = Path(save_dir)
    if not (save_dir / "config.json").is_file():
        return False
    if (save_dir / "model.safetensors.index.json").is_file():
        return True
    return any(save_dir.glob("*.safetensors"))


def build_config(
    model: str,
    save_dir: Path,
    *,
    trials: int = DEFAULT_TRIALS,
    time_limit: int | None = None,
    quantization: str = "none",
    export_strategy: str = "merge",
    checkpoint_action: str = "restart",
    trial_index: int = 0,
) -> str:
    if trials < 1:
        raise OathburnError("--trials must be >= 1")
    if quantization not in QUANTIZATIONS:
        raise OathburnError(
            f"quantization must be one of {QUANTIZATIONS}, got {quantization!r}"
        )
    if export_strategy not in EXPORT_STRATEGIES:
        raise OathburnError(
            f"export_strategy must be one of {EXPORT_STRATEGIES}, got {export_strategy!r}"
        )
    if checkpoint_action not in CHECKPOINT_ACTIONS:
        raise OathburnError(
            f"checkpoint_action must be one of {CHECKPOINT_ACTIONS}, got {checkpoint_action!r}"
        )
    if time_limit is not None and time_limit < 1:
        raise OathburnError("--time-limit must be >= 1 second")
    save_dir = Path(save_dir).resolve()
    progress = save_dir / "oathburn-progress.jsonl"
    report = save_dir / "oathburn-report.json"
    lines = [
        f"model = {_toml_string(model)}",
        f"n_trials = {int(trials)}",
        f"n_startup_trials = {min(30, int(trials))}",
        f"quantization = {_toml_string(quantization)}",
        f"trial_index = {int(trial_index)}",
        'model_action = "save"',
        f"save_directory = {_toml_string(str(save_dir))}",
        f"export_strategy = {_toml_string(export_strategy)}",
        f"checkpoint_action = {_toml_string(checkpoint_action)}",
        f"progress_file = {_toml_string(str(progress))}",
        f"report_file = {_toml_string(str(report))}",
        'study_checkpoint_dir = "checkpoints"',
    ]
    if time_limit is not None:
        lines.append(f"optimization_time_limit = {int(time_limit)}")
    return "\n".join(lines) + "\n"


def run_oathburn(
    model: str,
    save_dir: Path | str,
    *,
    trials: int = DEFAULT_TRIALS,
    time_limit: int | None = None,
    quantization: str = "none",
    export_strategy: str = "merge",
    checkpoint_action: str = "restart",
    trial_index: int = 0,
    force: bool = False,
    dry_run: bool = False,
    binary=None,
    config_path: Path | str | None = None,
    timeout: float | None = None,
) -> dict:
    save_dir = Path(save_dir).resolve()
    model_value = str(Path(model).resolve()) if Path(model).exists() else str(model)
    command = resolve_oathburn_command(binary)
    config_file = (
        Path(config_path).resolve()
        if config_path
        else save_dir / "oathburn-config.toml"
    )
    report_file = save_dir / "oathburn-report.json"
    progress_file = save_dir / "oathburn-progress.jsonl"
    log_path = save_dir / "oathburn.log"
    result: dict = {
        "stage": "oathburn",
        "source_url": OATHBURN_URL,
        "model": model_value,
        "save_directory": str(save_dir),
        "config": str(config_file),
        "command": command,
        "trials": int(trials),
        "time_limit": time_limit,
        "quantization": quantization,
        "export_strategy": export_strategy,
        "checkpoint_action": checkpoint_action,
        "trial_index": trial_index,
        "log": str(log_path),
        "report_file": str(report_file),
        "progress_file": str(progress_file),
        "reuse": False,
        "dry_run": bool(dry_run),
        "status": "planned",
        "returncode": None,
        "report": None,
    }
    if not force and checkpoint_is_ready(save_dir):
        print(f"reusing existing Oathburn checkpoint: {save_dir}", flush=True)
        report = None
        if report_file.is_file():
            try:
                report = json.loads(report_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                report = None
        result.update(
            {"reuse": True, "status": "reused", "returncode": 0, "report": report}
        )
        return result

    config_text = build_config(
        model_value,
        save_dir,
        trials=trials,
        time_limit=time_limit,
        quantization=quantization,
        export_strategy=export_strategy,
        checkpoint_action=checkpoint_action,
        trial_index=trial_index,
    )
    if dry_run:
        print(f"dry-run: would write {config_file}", flush=True)
        print(
            f"dry-run: OATHBURN_CONFIG_FILE={config_file} {' '.join(command)}",
            flush=True,
        )
        result["config_text"] = config_text
        return result

    save_dir.mkdir(parents=True, exist_ok=True)
    config_file.write_text(config_text, encoding="utf-8")
    env = os.environ.copy()
    env["OATHBURN_CONFIG_FILE"] = str(config_file)
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8", errors="replace") as log_fh:
        log_fh.write(f"\n=== oathburn stage {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_fh.write(f"model: {model_value}\nsave_directory: {save_dir}\n")
        log_fh.flush()
        try:
            proc = subprocess.run(
                command,
                cwd=str(save_dir),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            result.update(
                {
                    "status": "timeout",
                    "returncode": None,
                    "duration_s": round(time.monotonic() - started, 3),
                    "error": f"timeout after {timeout}s",
                }
            )
            raise OathburnError(
                f"Oathburn timed out after {timeout}s; see {log_path}"
            ) from None
        except OSError as exc:
            result.update({"status": "error", "returncode": None, "error": str(exc)})
            raise OathburnError(
                f"cannot run Oathburn ({' '.join(command)}): {exc}"
            ) from exc
    duration = round(time.monotonic() - started, 3)
    result["duration_s"] = duration
    result["returncode"] = rc
    if rc != 0:
        tail = ""
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[
                -1500:
            ].strip()
        except OSError:
            pass
        result["status"] = "error"
        result["error"] = f"exit {rc}"
        raise OathburnError(f"Oathburn failed (rc={rc}); see {log_path}: {tail}")
    if not checkpoint_is_ready(save_dir):
        result["status"] = "error"
        result["error"] = "no saved Hugging Face checkpoint found"
        raise OathburnError(
            f"Oathburn finished but no saved Hugging Face checkpoint was found in {save_dir}"
        )
    report = None
    if report_file.is_file():
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = None
    result.update({"status": "ok", "report": report})
    print(f"Oathburn checkpoint saved: {save_dir}", flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Oathburn (https://github.com/Oathbreaker-AI/oathburn) non-interactively on a Hugging Face model/checkpoint."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model ID or local checkpoint directory",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="directory for the uncensored Hugging Face checkpoint",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help=f"Oathburn trials (default {DEFAULT_TRIALS})",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=None,
        help="Oathburn optimization time limit in seconds",
    )
    parser.add_argument(
        "--quantization",
        choices=QUANTIZATIONS,
        default="none",
        help="Oathburn load quantization",
    )
    parser.add_argument(
        "--export-strategy",
        choices=EXPORT_STRATEGIES,
        default="merge",
        help="Oathburn export strategy",
    )
    parser.add_argument(
        "--checkpoint-action", choices=CHECKPOINT_ACTIONS, default="restart"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rerun even when --out-dir already holds a checkpoint",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned config and command without running",
    )
    parser.add_argument(
        "--oathburn-bin",
        help="Oathburn executable (default: oathburn on PATH or installed module)",
    )
    parser.add_argument("--config", help="path for the generated Oathburn config TOML")
    parser.add_argument(
        "--timeout", type=float, default=None, help="subprocess timeout in seconds"
    )
    args = parser.parse_args(argv)
    try:
        result = run_oathburn(
            args.model,
            args.out_dir,
            trials=args.trials,
            time_limit=args.time_limit,
            quantization=args.quantization,
            export_strategy=args.export_strategy,
            checkpoint_action=args.checkpoint_action,
            force=args.force,
            dry_run=args.dry_run,
            binary=args.oathburn_bin,
            config_path=args.config,
            timeout=args.timeout,
        )
    except OathburnError as exc:
        print(f"oathburn_stage: error: {exc}", file=sys.stderr)
        return 1
    print("OATHBURN_DONE " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
