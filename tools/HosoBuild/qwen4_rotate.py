"""Hadamard residual-stream rotation prototype for Qwen4 (M2.1/M2.2 of the weight-methods plan).

  qwen4_rotate.py --self-test

Builds the seeded normalized Hadamard rotation R = H_n * diag(signs) * P / sqrt(n) for the widths present (hidden 2048,
ff 512) and documents the fold list over the checkpoint's tensors.  The --self-test runs the exact hyper-connection and
PLE arithmetic of the engine kernels (engine/src/models/qwen4exp/kernels/gr.cu + native_gr_postops.cu,
native_ple_postops_body.inc) on random data, applying the QuaRot-style fold (RMSNorm gamma folded into the following
linear, rotated activations), and reports where the fold stops being function-preserving.

Fold list (Qwen4-MoE checkpoint, hidden 2048, hc streams 4, hc rank 256):
  embed_tokens.weight [V, 2048]            W <- W R^T
  lm_head.weight [V, 2048]                 W <- W R^T
  hc_norm (4 x 2048 raw, effective 1+g)    gamma is elementwise, so it must fold into its consumers (down, inject) or
                                           be rotated as part of the stream; the engine's pre_gated also multiplies the
                                           normalized stream by it elementwise, so no single rotation keeps it.
  hc input_mix_weight_down [256, 8192]     W <- W diag(g) (I4 (x) R)^T   (consumes xhat)
  hc input_mix_weight_up [8192, 256]       W <- (I4 (x) R) W             (produces per-feature gate logits)
  hc block_inject_weight [4, 8192]         W <- W diag(g) (I4 (x) R)^T
  input projections [*, 2048]              W <- W R^T   (attn q/k/v, indexer qk, GDN in_proj_qkv/z/a/b,
                                                       expert gate/up, shared gate/up, router, shared_expert_gate)
  output projections [2048, *]             W <- R W     (attn o, GDN out_proj, expert down, shared down)
  PLE key_proj [8192, 2048]                W <- (I4 (x) R) W ; norm_key / norm_query / norm_conv per stream
  PLE value_proj [2048, 2048]              W <- R W
  PLE conv1d.weight [8192, 1, 4]           NOT foldable: per-channel temporal conv on residual coordinates
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2]),
    str(Path(__file__).resolve().parent),
]


def hadamard(n: int) -> np.ndarray:
    if n < 1 or n & (n - 1):
        raise ValueError(f"Hadamard order must be a power of two, not {n}")
    h = np.array([[1.0]], np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def random_hadamard(n: int, seed: int = 0) -> np.ndarray:
    """R = H_n * diag(signs) * P / sqrt(n): orthogonal, R R^T = I."""
    rng = np.random.default_rng(seed)
    h = hadamard(n)
    signs = rng.choice(np.array([-1.0, 1.0], np.float32), size=n)
    perm = rng.permutation(n)
    r = (h * signs[None, :])[:, perm] / np.float32(np.sqrt(n))
    return r.astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float64)


def hc_parts(
    R: np.ndarray,
    g_eff: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    w_inject: np.ndarray,
    eps: float = 1e-6,
):
    """Exact gr_read arithmetic: R [hc, n] residual, g_eff [hc, n] effective norm gamma, down [lr, hc*n], up
    [hc*n, lr], inject [hc, hc*n].  Returns (xhat, xn, lo, gate, mixed, inject)."""
    hc, n = R.shape
    xhat = R / np.sqrt((R.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + eps)
    xhat = xhat.astype(np.float32)
    xn = (xhat * g_eff).astype(np.float32)
    flat = xn.reshape(-1)
    lo = _silu((w_down @ flat) / np.float32(hc))
    gate = (w_up @ lo).reshape(hc, n).astype(np.float32)
    mixed = (_sigmoid(gate) * xn).sum(axis=0).astype(np.float32) / np.float32(hc)
    inject = (w_inject @ flat).astype(np.float32)
    return xhat, xn, lo, gate, mixed.astype(np.float32), inject


def self_test(seed: int = 0):
    rng = np.random.default_rng(seed)
    hc, n, lr = 4, 2048, 256
    r = random_hadamard(n, seed)
    r4 = np.kron(np.eye(hc, dtype=np.float32), r)  # (I_hc (x) R), [hc*n, hc*n]
    R = rng.standard_normal((hc, n)).astype(np.float32)
    g = (1.0 + 0.02 * rng.standard_normal((hc, n))).astype(np.float32)
    w_down = (0.01 * rng.standard_normal((lr, hc * n))).astype(np.float32)
    w_up = (0.2 * rng.standard_normal((hc * n, lr))).astype(
        np.float32
    )  # gate logits O(1), sigmoid nonlinear
    w_inject = (0.01 * rng.standard_normal((hc, hc * n))).astype(np.float32)

    xhat, xn, lo, gate, mixed, inject = hc_parts(R, g, w_down, w_up, w_inject)

    # ---- rotated residual stream R' = R R^T; xhat' = (I (x) R) xhat (RMSNorm is rotation-invariant)
    Rf = (R @ r.T).astype(np.float32)
    xhat_f = (
        Rf / np.sqrt((Rf.astype(np.float64) ** 2).mean(axis=1, keepdims=True) + 1e-6)
    ).astype(np.float32)
    xhat_flat_f = (r4 @ xhat.reshape(-1)).astype(np.float32)
    print(
        f"RMSNorm xhat equivariance error: {np.linalg.norm(xhat_f.reshape(-1) - xhat_flat_f) / np.linalg.norm(xhat_flat_f):.2e}"
    )

    # ---- the linear consumers fold exactly: W_down' = W_down diag(g) r4^T, W_up' = r4 W_up, W_inject' = W_inject diag(g) r4^T
    diag_g = g.reshape(-1).astype(np.float64)
    w_down_f = (w_down @ (r4.T * diag_g[:, None])).astype(np.float32)
    w_inject_f = (w_inject @ (r4.T * diag_g[:, None])).astype(np.float32)
    lo_f = _silu((w_down_f @ xhat_flat_f) / np.float32(hc))
    inject_f = (w_inject_f @ xhat_flat_f).astype(np.float32)
    print(
        f"folded down/up lo error: {np.linalg.norm(lo_f - lo) / np.linalg.norm(lo):.2e}; "
        f"inject error: {np.linalg.norm(inject_f - inject) / np.linalg.norm(inject):.2e}"
    )

    # ---- the elementwise sigmoid gate in pre_gated is the obstruction: even with the rotated logits gate' = r4 gate
    # and rotated value xn' = r4 xn (the best case), mean_c sigmoid(gate') * xn' != r4 (mean_c sigmoid(gate) * xn)
    gate_want = (r4 @ gate.reshape(-1)).reshape(hc, n)
    xn_want = (r4 @ xn.reshape(-1)).reshape(hc, n)
    mixed_f = (_sigmoid(gate_want) * xn_want).sum(axis=0).astype(
        np.float32
    ) / np.float32(hc)
    mixed_want = (r @ mixed).reshape(-1)
    err = float(np.linalg.norm(mixed_f - mixed_want) / np.linalg.norm(mixed_want))
    print(
        f"HC pre_gated fold: mixed relative error {err:.4f} (0 = exact; 1 = uncorrelated)"
    )

    # ---- PLE conv: per-channel temporal conv on the residual stream; a dense rotation mixes channels and the
    # diagonal conv cannot represent R conv(R^T x) (its off-diagonal channel couplings are not stored)
    D, K = 64, 4
    conv_w = rng.standard_normal((D, K)).astype(np.float32)
    x_t = rng.standard_normal((K, D)).astype(np.float32)  # [tap, channel]
    conv_out = (x_t.T * conv_w).sum(axis=1)
    rp = random_hadamard(D, seed + 1)
    want = rp @ conv_out
    # best diagonal weights on the rotated channels (diagonal of rp diag(conv_w[:,k]) rp^T)
    conv_rot = np.empty((D, K), np.float32)
    for k in range(K):
        conv_rot[:, k] = np.diag(rp @ np.diag(conv_w[:, k]) @ rp.T)
    x_rot = x_t @ rp.T  # [tap, rotated channel]
    got = (x_rot.T * conv_rot).sum(axis=1)
    cerr = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    print(
        f"PLE conv1d per-channel fold relative error: {cerr:.4f} (diagonal weights cannot represent the rotated conv)"
    )
    return err, cerr


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="check fold equivariance of the hyper-connection and PLE",
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.self_test:
        err, cerr = self_test(a.seed)
        ok = err < 1e-4 and cerr < 1e-4
        print(
            "M2 fold parity self-test: "
            + (
                "PASS"
                if ok
                else "FAIL (hyper-connection elementwise sigmoid gate and PLE per-channel conv "
                "are not rotation-equivariant)"
            )
        )
    else:
        r = random_hadamard(2048, a.seed)
        print(
            f"R 2048: shape {r.shape}, orthogonality error {np.abs(r @ r.T - np.eye(2048)).max():.2e}"
        )


if __name__ == "__main__":
    main()
