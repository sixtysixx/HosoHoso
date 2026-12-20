#!/usr/bin/env python3
"""Launch the Ada server through Swaggifier's own server and swaggifier_config.json.

The default configuration is swaggifier_config.json, which serves NemoChonk Nano (GGUF through Swaggifier's llama.cpp
backend) with the model's full 1,048,576-token context. --swaggifier selects configs/qwen4_ada.json (the Qwen4 .swaggifier
pack and the native Swaggifier engine). --config FILE uses any Swaggifier v2 JSON config. Extra arguments are passed to
`swaggifier serve`.

Examples:
    python tools/serve_ada.py
    python tools/serve_ada.py --swaggifier
    python tools/serve_ada.py --config swaggifier_config.json --print-command
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "swaggifier_config.json"
QWEN4_CONFIG = ROOT / "configs" / "qwen4_ada.json"


def resolve_config(config: str | None, swaggifier: bool) -> Path:
    if config:
        p = Path(config).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        return p
    return QWEN4_CONFIG if swaggifier else DEFAULT_CONFIG


def engine_binary(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("SWAGGIFIER_BIN")
    if env:
        return Path(env).expanduser().resolve()
    return ROOT / "bin" / "swaggifier.exe"


def build_command(config_path: Path, extra: list[str], binary: Path | None = None) -> list[str]:
    if not config_path.is_file():
        raise SystemExit(f"config not found: {config_path}")
    exe = binary or engine_binary()
    if not exe.is_file():
        raise SystemExit(f"Swaggifier engine not found: {exe}")
    return [str(exe), "serve", "--config", str(config_path), *extra]


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="Swaggifier v2 JSON config (default: swaggifier_config.json)")
    ap.add_argument("--swaggifier", action="store_true", help="Use configs/qwen4_ada.json (Qwen4 .swaggifier pack)")
    ap.add_argument("--engine-bin", help="Swaggifier engine binary (default: bin/swaggifier.exe)")
    ap.add_argument("--print-command", action="store_true", help="Print the command and exit")
    return ap.parse_known_args(list(sys.argv[1:] if argv is None else argv))


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(argv)
    config_path = resolve_config(args.config, args.swaggifier)
    binary = engine_binary(args.engine_bin) if args.engine_bin else None
    cmd = build_command(config_path, extra, binary)
    if args.print_command:
        print(" ".join(cmd))
        return 0
    env = os.environ.copy()
    cuda = env.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
    if Path(cuda).is_dir():
        env["CUDA_PATH"] = cuda
        env["PATH"] = os.pathsep.join([str(Path(cuda) / "bin" / "x64"), str(Path(cuda) / "bin"), env.get("PATH", "")])
    print("serve_ada:", " ".join(cmd), flush=True)
    try:
        return subprocess.call(cmd, cwd=str(ROOT), env=env)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        raise SystemExit(f"failed to start server: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
