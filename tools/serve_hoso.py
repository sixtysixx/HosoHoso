#!/usr/bin/env python3
"""Launch the HosoHoso server with the local hosohoso_config.json configuration.

The default configuration is hosohoso_config.json (create it from
hosohoso_config.example.json); it serves the Qwen4-35B-A3B-NVFP4 .hosohoso pack
with 262,144-token context and dynamic vision. --hosohoso is an alias for the
same config. --config FILE uses any HosoHoso v2 JSON config. Extra arguments are
passed to `hosohoso serve`.

Examples:
    python tools/serve_hoso.py
    python tools/serve_hoso.py --hosohoso
    python tools/serve_hoso.py --config hosohoso_config.json --print-command
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "hosohoso_config.json"
QWEN4_CONFIG = DEFAULT_CONFIG


def resolve_config(config: str | None, hosohoso: bool) -> Path:
    if config:
        p = Path(config).expanduser()
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        return p
    return QWEN4_CONFIG


def engine_binary(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("HOSOHOSO_BIN")
    if env:
        return Path(env).expanduser().resolve()
    return ROOT / "bin" / "hosohoso.exe"


def build_command(
    config_path: Path, extra: list[str], binary: Path | None = None
) -> list[str]:
    if not config_path.is_file():
        raise SystemExit(f"config not found: {config_path}")
    exe = binary or engine_binary()
    if not exe.is_file():
        raise SystemExit(f"HosoHoso engine not found: {exe}")
    return [str(exe), "serve", "--config", str(config_path), *extra]


def parse_args(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", help="HosoHoso v2 JSON config (default: hosohoso_config.json)"
    )
    ap.add_argument("--hosohoso", action="store_true", help="Use hosohoso_config.json")
    ap.add_argument(
        "--engine-bin", help="HosoHoso engine binary (default: bin/hosohoso.exe)"
    )
    ap.add_argument(
        "--print-command", action="store_true", help="Print the command and exit"
    )
    return ap.parse_known_args(list(sys.argv[1:] if argv is None else argv))


def cuda_home() -> Path | None:
    env = os.environ.get("CUDA_PATH")
    if env and Path(env).is_dir():
        return Path(env)
    program_files = os.environ.get("ProgramFiles")
    if not program_files:
        return None
    root = Path(program_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if not root.is_dir():
        return None
    versions = [
        p for p in root.iterdir() if p.is_dir() and (p / "bin" / "nvcc.exe").is_file()
    ]
    if not versions:
        return None
    return max(
        versions, key=lambda p: tuple(int(n) for n in re.findall(r"\d+", p.name))
    )


def venv_python() -> Path | None:
    """The repository .venv interpreter when it exists and is not the current interpreter."""
    vpy = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not vpy.is_file():
        return None
    try:
        if vpy.resolve() == Path(sys.executable).resolve():
            return None
    except OSError:
        pass
    return vpy


def main(argv: list[str] | None = None) -> int:
    if os.environ.get("HOSOHOSO_VENV_REEXEC") != "1":
        vpy = venv_python()
        if vpy is not None:
            env = os.environ.copy()
            env["HOSOHOSO_VENV_REEXEC"] = "1"
            return subprocess.call(
                [
                    str(vpy),
                    str(Path(__file__).resolve()),
                    *(sys.argv[1:] if argv is None else argv),
                ],
                env=env,
            )
    args, extra = parse_args(argv)
    config_path = resolve_config(args.config, args.hosohoso)
    binary = engine_binary(args.engine_bin) if args.engine_bin else None
    cmd = build_command(config_path, extra, binary)
    if args.print_command:
        print(" ".join(cmd))
        return 0
    env = os.environ.copy()
    cuda = cuda_home()
    if cuda is not None:
        env["CUDA_PATH"] = str(cuda)
        env["PATH"] = os.pathsep.join(
            [str(cuda / "bin" / "x64"), str(cuda / "bin"), env.get("PATH", "")]
        )
    print("serve_hoso:", " ".join(cmd), flush=True)
    try:
        return subprocess.call(cmd, cwd=str(ROOT), env=env)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        raise SystemExit(f"failed to start server: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
