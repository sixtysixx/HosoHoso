"""docs/models/models.json, which other sites read: well formed, and one entry for every model of the engine's model registry."""

import json
import re
from pathlib import Path

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
ROOT = Path(__file__).resolve().parents[4]
MODELS = json.loads((ROOT / "docs/models/models.json").read_text(encoding="utf-8"))[
    "models"
]
KEYS = {
    "id",
    "name",
    "type",
    "maxContext",
    "input",
    "maxGpus",
    "expertsInRam",
    "pack",
    "guide",
}


def engine_names():
    table = (
        (ROOT / "engine/src/models/registry_table.cpp")
        .read_text(encoding="utf-8")
        .split("// registry:begin", 1)[1]
        .split("// registry:end", 1)[0]
    )
    return set(re.findall(r'^\s*\{"([^"]+)", "', table, re.M))


def test_one_entry_per_engine_model():
    ids = [m["id"] for m in MODELS]
    assert len(ids) == len(set(ids))
    assert set(ids) == engine_names()


def test_entries():
    for m in MODELS:
        assert set(m) == KEYS, m["id"]
        assert m["type"] in ("moe", "dense"), m["id"]
        assert m["input"][0] == "text" and set(m["input"]) <= {
            "text",
            "image",
            "video",
            "audio",
        }, m["id"]
        assert (
            m["maxContext"] > 0
            and m["maxGpus"] >= 1
            and isinstance(m["expertsInRam"], bool)
        ), m["id"]
        assert m["pack"] is None or m["pack"].startswith("https://huggingface.co/"), m[
            "id"
        ]
        assert (ROOT / "docs/models" / m["guide"]).is_file(), m["id"]
