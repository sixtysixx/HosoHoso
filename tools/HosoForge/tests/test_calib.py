from __future__ import annotations

import pathlib

import numpy as np
import pytest

from hosoforge.arch import detect_architecture
from hosoforge.calib import (
    calibrate,
    calibrate_forward,
    load_calibration_stats,
    read_calibration_tokens,
    save_calibration_stats,
    tokenize_calibration,
)
from hosoforge.gguf_io import GGUFReader
from hosoforge.memory import MemoryTracker


def test_tokenize_calibration_and_file(tiny_dir: pathlib.Path) -> None:
    assert tokenize_calibration("1, 2,3", 64, max_tokens=8) == [1, 2, 3]
    assert tokenize_calibration("5 4 3", 64, max_tokens=2) == [5, 4]
    # Out-of-range ints fall back to byte hashing.
    hashed = tokenize_calibration("100", 64, max_tokens=4)
    assert len(hashed) == 3 and all(0 <= t < 64 for t in hashed)
    text_tokens = read_calibration_tokens(
        tiny_dir / "calibration.txt", 64, max_tokens=128
    )
    assert len(text_tokens) == 128
    assert all(0 <= t < 64 for t in text_tokens)
    assert text_tokens == read_calibration_tokens(
        tiny_dir / "calibration.txt", 64, max_tokens=128
    )
    with pytest.raises(FileNotFoundError):
        read_calibration_tokens(tiny_dir / "nope.txt", 64)


def test_calibration_forward_streaming_stats(tiny_gguf: pathlib.Path) -> None:
    tokens = list(range(1, 33))
    tracker = MemoryTracker()
    with GGUFReader(tiny_gguf) as r:
        info = detect_architecture(r)
        res = calibrate_forward(r, info, tokens, seed=3, sketch_dim=8, tracker=tracker)
        assert res.token_count == 32
        assert res.n_layers == 2
        assert res.n_ff == 256
        assert res.sketch_dim == 8
        assert len(res.layer_stats) == 2
        for layer in res.layer_stats:
            assert layer.freq.shape == (256,)
            assert layer.mean_abs.shape == (256,)
            assert layer.max_abs.shape == (256,)
            assert layer.contribution.shape == (256,)
            assert layer.coact is not None and layer.coact.shape == (256, 8)
            assert float(layer.freq.min()) >= 0.0 and float(layer.freq.max()) <= 1.0
            assert np.all(layer.max_abs >= layer.mean_abs - 1e-6)
            fm = layer.feature_matrix()
            assert fm.shape == (256, 9)
            np.testing.assert_allclose(np.linalg.norm(fm, axis=1), 1.0, atol=1e-5)
        # Bounded streaming: only one layer's FFN is live at a time.
        assert tracker.max_concurrent_layers == 1
        assert tracker.report()["max_live_layers"] == 1
        assert tracker.peak_live_ffn_bytes > 0
        res2 = calibrate_forward(r, info, tokens, seed=3, sketch_dim=8)
        for a, b in zip(res.layer_stats, res2.layer_stats):
            np.testing.assert_array_equal(a.freq, b.freq)
            np.testing.assert_array_equal(a.mean_abs, b.mean_abs)
            np.testing.assert_array_equal(a.coact, b.coact)


def test_calibration_forward_different_seed_and_empty_tokens(
    tiny_gguf: pathlib.Path,
) -> None:
    with GGUFReader(tiny_gguf) as r:
        info = detect_architecture(r)
        res = calibrate_forward(r, info, list(range(1, 17)), seed=1, sketch_dim=4)
        with pytest.raises(Exception, match="no tokens"):
            calibrate_forward(r, info, [], seed=1)
    assert res.token_count == 16


def test_calibration_stats_npz_json_roundtrip_and_usage(
    tiny_gguf: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    tokens = list(range(1, 20))
    with GGUFReader(tiny_gguf) as r:
        info = detect_architecture(r)
        res = calibrate_forward(r, info, tokens, seed=5, sketch_dim=4)
        npz = tmp_path / "calib_stats.npz"
        js = tmp_path / "calib_stats.json"
        save_calibration_stats(res, npz)
        save_calibration_stats(res, js)
        loaded_npz = load_calibration_stats(npz, r, info)
        loaded_js = load_calibration_stats(js, r, info)
        assert loaded_npz.token_count == 19
        assert loaded_npz.sketch_dim == 4
        for orig, a, b in zip(
            res.layer_stats, loaded_npz.layer_stats, loaded_js.layer_stats
        ):
            np.testing.assert_allclose(orig.freq, a.freq)
            np.testing.assert_allclose(orig.mean_abs, a.mean_abs)
            np.testing.assert_allclose(orig.max_abs, a.max_abs)
            np.testing.assert_allclose(orig.contribution, a.contribution)
            np.testing.assert_allclose(a.freq, b.freq, atol=1e-7)
        from_stats = calibrate(r, info, calib_stats=npz, seed=0)
        assert from_stats.source == str(npz)
    assert json_raw_has_keys(js)


def json_raw_has_keys(path: pathlib.Path) -> bool:
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    return all(
        k in data for k in ("freq_0", "mean_abs_0", "max_abs_0", "contribution_0")
    )
