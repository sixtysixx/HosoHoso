"""Shared helpers for the GGUF-source .hosohoso pack scripts."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file, streamed in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(64 << 20):
            h.update(b)
    return h.hexdigest()


def json_safe(v):
    """Metadata with bytes decoded as UTF-8 text and keys stringified, ready for json.dumps."""
    if isinstance(v, dict):
        return {str(k): json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v
