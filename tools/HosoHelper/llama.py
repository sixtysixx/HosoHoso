"""Locating llama.cpp executables built beside or installed with HosoHoso."""

from __future__ import annotations

import os
import shutil


def llama_tool(llama_dir, name: str) -> str:
    """Path to a llama.cpp tool by bare name: --llama-dir first, then PATH, with .exe on Windows."""
    base = name[:-4] if name.lower().endswith(".exe") else name
    exe = base + (".exe" if os.name == "nt" else "")
    if llama_dir:
        candidate = os.path.join(llama_dir, exe)
        if os.path.isfile(candidate):
            return candidate
    found = shutil.which(base)
    if found:
        return found
    return os.path.join(llama_dir or ".", exe)
