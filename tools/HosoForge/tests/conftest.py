from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hosoforge.convert import convert_model  # noqa: E402

TINY_DIR = (
    pathlib.Path(__file__).resolve().parents[1] / "hosoforge" / "examples" / "tiny"
)


@pytest.fixture(scope="session")
def tiny_dir() -> pathlib.Path:
    if not (TINY_DIR / "tiny.gguf").is_file():
        from hosoforge.examples.tiny.build_tiny import build

        build(TINY_DIR)
    return TINY_DIR


@pytest.fixture(scope="session")
def tiny_gguf(tiny_dir: pathlib.Path) -> pathlib.Path:
    return tiny_dir / "tiny.gguf"


@pytest.fixture(scope="session")
def tiny_config(tiny_dir: pathlib.Path) -> pathlib.Path:
    return tiny_dir / "config.json"


@pytest.fixture(scope="session")
def tiny_calib(tiny_dir: pathlib.Path) -> pathlib.Path:
    return tiny_dir / "calibration.txt"


@pytest.fixture(scope="session")
def tiny_moe(
    tmp_path_factory: pytest.TempPathFactory,
    tiny_gguf: pathlib.Path,
    tiny_calib: pathlib.Path,
) -> pathlib.Path:
    out = tmp_path_factory.mktemp("tiny_moe") / "tiny_moe.gguf"
    convert_model(
        tiny_gguf,
        out,
        experts=4,
        top_k=2,
        shared_fraction=0.1,
        calib=tiny_calib,
        router_mode="analytical",
        skip_vision=True,
        seed=7,
    )
    return out
