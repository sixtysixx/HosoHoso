#!/usr/bin/env python3
"""Diagonal-Hessian GPTQ-lite prototype (plan Step 5, gated).

Full GPTQ needs H = E[xx^T]; imatrix exposes only diag(H) (in_sum2/count).
With diagonal H, OBS/Cholesky compensation has zero off-diagonal terms and
degenerates to per-channel weighted rounding. Prototype on blk.0.attn_q.weight:
  (a) plain round-to-nearest via gguf-py quantize->dequantize to its AutoImp type
  (b) diagonal-weighted rounding: per quantization block, scale chosen to
      minimize sum_i H_ii * (w_i - what_i)^2 (columns weighted by H_ii;
      under diagonal H the sum is order-independent).
Reports output MSE E||(W-What)x||^2 = sum_i H_ii * sum_rows err^2 for both.
"""

from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
_HOSOHOSO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HOSOHOSO_ROOT not in sys.path:
    sys.path.insert(0, _HOSOHOSO_ROOT)
from HosoHelper.gguf_io import parse_gguf, read_tensor
from HosoCompress.awq_scale import load_per_channel


def weighted_q8_0(W, hdiag, grid=np.arange(0.70, 1.001, 0.01)):
    """W: (out, in) float32. Q8_0 blocks of 32 along input dim."""
    out, inn = W.shape
    assert inn % 32 == 0
    Wb = W.reshape(out, inn // 32, 32)
    Hb = hdiag.reshape(inn // 32, 32)
    base_scale = np.max(np.abs(Wb), axis=2) / 127.0
    base_scale = np.where(base_scale == 0, 1.0, base_scale)
    best_err = np.full(base_scale.shape, np.inf)
    best = np.empty_like(Wb)
    for m in grid:
        s = base_scale * m
        q = np.clip(np.round(Wb / s[:, :, None]), -127, 127)
        deq = q * s[:, :, None]
        err = np.sum(Hb[None, :, :] * (Wb - deq) ** 2, axis=2)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best = np.where(better[:, :, None], deq, best)
    return best.reshape(out, inn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="BF16/F32/F16 source GGUF")
    ap.add_argument(
        "--imatrix", required=True, help="imatrix GGUF with in_sum2/counts entries"
    )
    ap.add_argument(
        "--types",
        required=True,
        help="tensor-type map from auto_compress.py (<out>.types.txt)",
    )
    ap.add_argument(
        "--tensor",
        default="blk.0.attn_q.weight",
        help="tensor name to test (default: blk.0.attn_q.weight)",
    )
    ap.add_argument(
        "--gguf-py", required=True, help="path to llama.cpp gguf-py directory"
    )
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    import gguf

    types = {}
    for line in open(args.types):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            types[k] = v
    qtype_name = types[args.tensor]
    print(f"tensor={args.tensor} AutoImp type={qtype_name}")
    assert qtype_name == "Q8_0", f"prototype implemented for Q8_0, got {qtype_name}"

    tensors, data_start = parse_gguf(args.model)
    by_name = {t["name"]: t for t in tensors}
    with open(args.model, "rb") as f:
        W = read_tensor(f, by_name[args.tensor], data_start).astype(np.float32)
    act = load_per_channel(args.imatrix)[args.tensor]
    # load_per_channel returns sqrt(in_sum2/count) = sqrt(H_ii); H_ii = act^2
    hdiag = (act.astype(np.float64) ** 2).astype(np.float32)
    print(f"W shape={W.shape} H diag len={hdiag.size} mean={hdiag.mean():.6g}")

    # (a) plain RTN via gguf-py
    q = gguf.quants.quantize(W, gguf.GGMLQuantizationType.Q8_0)
    Wa = gguf.quants.dequantize(q, gguf.GGMLQuantizationType.Q8_0).astype(np.float32)
    # (b) diagonal-weighted rounding
    Wb = weighted_q8_0(W, hdiag)

    def mse(What):
        err = (W.astype(np.float64) - What.astype(np.float64)) ** 2
        return float(np.sum(err * hdiag[None, :].astype(np.float64)))

    ma, mb = mse(Wa), mse(Wb)
    red = 100.0 * (ma - mb) / ma if ma > 0 else 0.0
    print(f"MSE plain RTN (gguf-py Q8_0): {ma:.6g}")
    print(f"MSE diagonal-weighted:        {mb:.6g}")
    print(f"reduction: {red:.3f}%")
    print("GAIN_GE_1PCT" if red >= 1.0 else "NO_GAIN_LT_1PCT")


if __name__ == "__main__":
    main()
