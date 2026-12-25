"""Additive vector-quantization probe on Qwen4's routed experts (M5.1 of the weight-methods plan).

  qwen4_vq_probe.py --checkpoint DIR [--layers 0,20,39] [--fit-experts 8] [--eval-experts 8] [--rounds 3]

Per sampled layer: fit two 256-entry codebooks (M=2 x 8 bits per 8-value subvector = 2.0 bpw effective) on subvectors
pooled from the gate/up/down matrices of --fit-experts experts (alternating k-means on the residual), then encode the
gate/up/down matrices of --eval-experts other experts with coordinate descent over the codebook pair and measure the
relative squared error sum((Wq - W)^2) / sum(W^2).  The NVFP4 baseline is checkpoint.nvfp4_quantize (uniform weights)
dequantized back on the same held-out matrices.  M5 proceeds only when VQ relative MSE <= NVFP4 baseline at <= 2.2 bpw.
Input weighting is isotropic (the routing-only stats have no cx_l/ch_l correlations).
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2]),
    str(Path(__file__).resolve().parent),
]
import checkpoint as C

ROLES = ("gate_proj", "up_proj", "down_proj")
E2M1 = C.E2M1
E4M3 = C.E4M3
SUB = 8  # values per subvector
K = 256  # codebook entries (8 bits)
M = 2  # additive codebooks -> 2 * 8 / 8 = 2.0 bits per weight


def _nvfp4_relmse(x: np.ndarray) -> float:
    codes, sc, s2 = C.nvfp4_quantize(x)
    v = np.empty(x.shape, np.float32)
    v[:, 0::2] = E2M1[codes & 15]
    v[:, 1::2] = E2M1[codes >> 4]
    v *= np.repeat(E4M3[sc], 16, axis=1)
    v *= np.float32(s2)
    return float(
        np.sum((v.astype(np.float64) - x) ** 2) / np.sum(x.astype(np.float64) ** 2)
    )


def _dequant(ck: C.Checkpoint, layer: int, e: int, role: str) -> np.ndarray:
    p = f"model.language_model.layers.{layer}.mlp.experts.{e}.{role}.weight"
    s = p + "_scale_inv"
    wp, wo, _, (rows, cols), _ = ck.t[p]
    sp, so, sdt, ssh, _ = ck.t[s]
    codes = np.fromfile(wp, dtype=np.uint8, count=rows * cols, offset=wo).reshape(
        rows, cols
    )
    sc = np.fromfile(
        sp, dtype="<f4" if sdt == "F32" else "<u2", count=ssh[0] * ssh[1], offset=so
    )
    if sdt == "BF16":
        sc = C.S._bf16_to_f32(sc.view("<u2"))
    return C.fp8_block_dequant(codes, sc.reshape(ssh), np.arange(rows), cols)


def _assign(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid for each row of x [N, 8] among c [K, 8]."""
    d = (x * x).sum(1)[:, None] - 2.0 * (x @ c.T) + (c * c).sum(1)[None, :]
    return np.argmin(d, axis=1)


def _kmeans(x: np.ndarray, k: int, iters: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    c = x[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(iters):
        idx = _assign(x, c)
        cnt = np.bincount(idx, minlength=k).astype(np.float64)
        new = np.zeros_like(c, dtype=np.float64)
        np.add.at(new, idx, x)
        nz = cnt > 0
        new[nz] /= cnt[nz, None]
        new[~nz] = x[rng.choice(n, size=int((~nz).sum()), replace=False)]
        c = new.astype(np.float32)
    return c


def _refit(x: np.ndarray, idx: np.ndarray, c: np.ndarray) -> np.ndarray:
    cnt = np.bincount(idx, minlength=K).astype(np.float64)
    new = np.zeros((K, SUB), np.float64)
    np.add.at(new, idx, x)
    nz = cnt > 0
    new[nz] /= cnt[nz, None]
    new[~nz] = c[~nz]
    return new.astype(np.float32)


def _fit(x: np.ndarray, rng: np.random.Generator, rounds: int):
    c0 = _kmeans(x, K, 12, rng)
    i0 = _assign(x, c0)
    c1 = _kmeans(x - c0[i0], K, 12, rng)
    i1 = _assign(x - c0[i0], c1)
    for _ in range(rounds):
        i0 = _assign(x - c1[i1], c0)
        c0 = _refit(x - c1[i1], i0, c0)
        i1 = _assign(x - c0[i0], c1)
        c1 = _refit(x - c0[i0], i1, c1)
    return c0, c1


def _encode(x: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    """Coordinate descent over the codebook pair; returns the reconstruction [N, 8]."""
    # two starting points for j: 0 and the nearest single-codebook entry
    j_a = np.zeros(x.shape[0], np.int64)
    j_b = _assign(x, c1)
    best = np.full(x.shape[0], np.inf, np.float64)
    bi = np.zeros(x.shape[0], np.int64)
    bj = np.zeros(x.shape[0], np.int64)
    for j0 in (j_a, j_b):
        i = _assign(x - c1[j0], c0)
        j = _assign(x - c0[i], c1)
        for _ in range(3):
            i = _assign(x - c1[j], c0)
            j = _assign(x - c0[i], c1)
        rec = c0[i] + c1[j]
        err = ((x - rec) ** 2).sum(1)
        upd = err < best
        best[upd] = err[upd]
        bi[upd] = i[upd]
        bj[upd] = j[upd]
    return c0[bi] + c1[bj]


def _layer_job(args):
    layer, ck_path, fit_experts, eval_experts, rounds, seed = args
    ck = C.Checkpoint(ck_path)
    rng = np.random.default_rng(seed + layer)
    n_exp = int(ck.text["num_experts"])
    order = rng.permutation(n_exp)
    fit_ids = [int(x) for x in order[:fit_experts]]
    eval_ids = [int(x) for x in order[fit_experts : fit_experts + eval_experts]]

    pool = []
    for e in fit_ids:
        for r in ROLES:
            pool.append(_dequant(ck, layer, e, r).reshape(-1, SUB))
    allx = np.concatenate(pool, axis=0)
    if allx.shape[0] > 262144:
        allx = allx[rng.choice(allx.shape[0], size=262144, replace=False)]
    c0, c1 = _fit(allx, rng, rounds)

    acc = {r: [0.0, 0.0, 0.0] for r in ROLES}
    for e in eval_ids:
        for r in ROLES:
            x = _dequant(ck, layer, e, r)
            xs = x.reshape(-1, SUB)
            rec = _encode(xs, c0, c1).reshape(x.shape)
            vq_err = float(np.sum((rec.astype(np.float64) - x) ** 2))
            nv_err = _nvfp4_relmse(x) * float(np.sum(x.astype(np.float64) ** 2))
            w2 = float(np.sum(x.astype(np.float64) ** 2))
            acc[r][0] += vq_err
            acc[r][1] += nv_err
            acc[r][2] += w2
    return layer, acc


def _parse(s: str):
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--layers", default="0,20,39")
    ap.add_argument("--fit-experts", type=int, default=8)
    ap.add_argument("--eval-experts", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    layers = _parse(a.layers)
    jobs = [
        (l, a.checkpoint, a.fit_experts, a.eval_experts, a.rounds, a.seed)
        for l in layers
    ]
    tot = {r: [0.0, 0.0, 0.0] for r in ROLES}
    with multiprocessing.Pool(min(a.workers, len(layers))) as pool:
        for layer, acc in pool.imap_unordered(_layer_job, jobs):
            print(
                f"layer {layer:2d}: "
                + "  ".join(
                    f"{r} relmse vq {acc[r][0] / acc[r][2]:.5f} nvfp4 {acc[r][1] / acc[r][2]:.5f} ratio {acc[r][0] / acc[r][1]:.2f}"
                    for r in ROLES
                ),
                flush=True,
            )
            for r in ROLES:
                for i in range(3):
                    tot[r][i] += acc[r][i]
    print()
    for r in ROLES:
        v, n, w = tot[r]
        print(
            f"{r:10s}: relative MSE VQ {v / w:.5f}, NVFP4 {n / w:.5f}, ratio VQ/NVFP4 {v / n:.2f}"
        )
    v = sum(tot[r][0] for r in ROLES)
    n = sum(tot[r][1] for r in ROLES)
    w = sum(tot[r][2] for r in ROLES)
    ratio = v / n
    print(
        f"overall: relative MSE VQ {v / w:.5f}, NVFP4 {n / w:.5f}, ratio {ratio:.2f} at {M * 8 / SUB:.1f} bpw"
    )
    print(
        "M5.1 verdict: "
        + (
            "PROCEED (VQ MSE <= NVFP4 baseline)"
            if ratio <= 1.0
            else "STOP (VQ MSE above NVFP4 baseline at 2.0 bpw)"
        )
    )


if __name__ == "__main__":
    main()
