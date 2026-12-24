from __future__ import annotations

import numpy as np
import pytest

from hosoforge.gguf_io import (
    GGUFError,
    decode_tensor,
    encode_tensor,
    quantize_q2_0_bytes,
    tensor_nbytes,
)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "Q8_0", "Q4_0", "Q2_0"])
def test_quant_roundtrip(dtype: str) -> None:
    rng = np.random.default_rng(3)
    width = 64 if dtype == "Q2_0" else 32
    arr = rng.standard_normal((3, width)).astype(np.float32)
    raw = encode_tensor(arr, dtype)
    gguf_shape = [width, 3]
    assert len(raw) == tensor_nbytes(gguf_shape, dtype)
    out = decode_tensor(np.frombuffer(raw, dtype=np.uint8), gguf_shape, dtype)
    assert out.shape == arr.shape
    if dtype == "F32":
        np.testing.assert_array_equal(out, arr)
    elif dtype in ("F16", "BF16"):
        assert float(np.max(np.abs(out - arr))) < 0.02
    elif dtype == "Q8_0":
        assert float(np.max(np.abs(out - arr))) < 0.05
    elif dtype == "Q4_0":
        assert float(np.max(np.abs(out - arr))) < 0.7
    else:
        assert float(np.max(np.abs(out - arr))) <= 2.0
        assert float(np.max(np.abs(out))) <= float(np.max(np.abs(arr))) * 1.1


def test_q2_0_block_layout_matches_reference_contract() -> None:
    arr = np.arange(64, dtype=np.float32) / 64.0 - 0.5
    raw = quantize_q2_0_bytes(arr)
    assert len(raw) == 18
    out = decode_tensor(np.frombuffer(raw, dtype=np.uint8), [64], "Q2_0").reshape(64)
    assert out.shape == (64,)
    # Max absolute value sets d, and codes are {-1, 0, +1, +2} * d.
    d = float(np.max(np.abs(arr)))
    codes = np.rint(out / d).astype(int)
    assert set(codes.tolist()).issubset({-1, 0, 1, 2})


def test_block_alignment_errors() -> None:
    with pytest.raises(GGUFError, match="multiple of 32"):
        encode_tensor(np.zeros((2, 30), dtype=np.float32), "Q8_0")
    with pytest.raises(GGUFError, match="multiple of 64"):
        encode_tensor(np.zeros((2, 32), dtype=np.float32), "Q2_0")
    with pytest.raises(GGUFError, match="known ggml type"):
        tensor_nbytes([2, 2], "NOPE")
