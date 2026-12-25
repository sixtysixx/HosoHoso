#!/usr/bin/env python3
"""GPTQ-style error feedback pre-quantization for MoE GGUF packs (e.g. Qwen4-35B-A3B).

Uses covariance statistics (cx_l, ch_l, hh_l) from qwen4_expert_stats_gguf.py
(STATS.npz) to run column-by-column GPTQ error feedback on routed-expert
weights before GGUF packing:

  1. Parse the reference GGUF; select routed-expert tensors
     (ffn_gate_exps / ffn_up_exps / ffn_gate_up_exps / ffn_down_exps).
  2. Build the input Hessian H = E[x x^T] per expert:
       - gate/up experts: cx_l (hidden x hidden), shared across experts
       - down experts:    hh_l[e] (ff x ff) per expert, falling back to
         ch_l (ff x ff) when hh_l is absent
  3. Damp + invert H (diagonal fallback when singular), then for each
     column j: quantize the column with symmetric per-column scales,
     compute the OBS error err = (q_j - w_j) / Hinv[j,j], and adjust the
     remaining unquantized columns W[:, j+1:] -= err * Hinv[j, j+1:].
  4. Write the adjusted weights back to --out (a copy of the source GGUF).

Tensors without matching stats are left untouched (plain RTN by
llama-quantize). With a diagonal Hessian the loop degenerates to plain
round-to-nearest (no cross-column compensation).

Usage:
  python gptq_feedback.py --model model-bf16.gguf \
      --stats stats.npz --out model-bf16-gptq.gguf
  python gptq_feedback.py --self-test
"""

from __future__ import annotations
import argparse
import json
import os
import re
import shutil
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
from HosoHelper.gguf_io import parse_gguf, read_tensor, write_tensor

_LAYER_RE = re.compile(r"blk\.(\d+)\.")
_GATE_UP_NAMES = ("ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps")
_DOWN_NAMES = ("ffn_down_exps",)
_QUANTIZABLE_TYPES = (0, 1, 30)  # F32, F16, BF16


def _expert_slice(W: np.ndarray, e: int) -> np.ndarray:
    """Return the (out, in) matrix for expert e of a (..., n_exp, in) tensor."""
    if W.ndim == 2:
        return W
    return W[..., e, :]


class _StatsCache:
    """Loads each STATS.npz array once as float64; keeps only the last per-layer heavy (hh_) array."""

    def __init__(self, npz):
        self._npz = npz
        self._files = set(npz.files)
        self._arrays: dict[str, np.ndarray] = {}

    def __contains__(self, key: str) -> bool:
        return key in self._files

    def array(self, key: str) -> np.ndarray:
        arr = self._arrays.get(key)
        if arr is not None:
            return arr
        if key.startswith("hh_"):
            for k in [k for k in self._arrays if k.startswith("hh_")]:
                del self._arrays[k]
        arr = np.asarray(self._npz[key], dtype=np.float64)
        self._arrays[key] = arr
        return arr

    def close(self) -> None:
        self._npz.close()


def _stat_array(stats, key: str) -> np.ndarray:
    if isinstance(stats, _StatsCache):
        return stats.array(key)
    return np.asarray(stats[key], dtype=np.float64)


def get_hessian(stats, name: str, expert_idx: int, in_dim: int) -> np.ndarray | None:
    """Return H = E[x x^T] for a tensor from STATS.npz, or None.

    Prefers the full 2D covariance (cx_l / hh_l / ch_l); falls back to a
    diagonal Hessian built from x2_l / h2_l per-expert second moments.
    """
    if stats is None:
        return None
    m = _LAYER_RE.search(name)
    if not m:
        return None
    layer = int(m.group(1))

    def diag(key: str) -> np.ndarray | None:
        if key not in stats:
            return None
        v = _stat_array(stats, key)
        if v.ndim == 2:
            v = v[expert_idx] if v.shape[0] > expert_idx else v.mean(axis=0)
        if v.ndim == 1 and v.shape[0] == in_dim:
            return np.diag(v)
        return None

    if any(k in name for k in _GATE_UP_NAMES):
        key = f"cx_{layer}"
        if key in stats:
            H = _stat_array(stats, key)
            if H.ndim == 2 and H.shape == (in_dim, in_dim):
                return H
        return diag(f"x2_{layer}")
    if any(k in name for k in _DOWN_NAMES):
        key = f"hh_{layer}"
        if key in stats:
            H = _stat_array(stats, key)
            if (
                H.ndim == 3
                and H.shape[0] > expert_idx
                and H.shape[1:] == (in_dim, in_dim)
            ):
                return H[expert_idx]
            if H.ndim == 2 and H.shape == (in_dim, in_dim):
                return H
        H = diag(f"ch_{layer}")
        if H is not None:
            return H
        return diag(f"h2_{layer}")
    return None


def quantize_column(w: np.ndarray, qmax: int = 127) -> np.ndarray:
    """Symmetric per-column round-to-nearest quantization."""
    s = float(np.max(np.abs(w))) / float(qmax)
    if s <= 0.0:
        return np.zeros_like(w)
    q = np.clip(np.round(w / s), -qmax, qmax)
    return q * s


def hessian_factor(H: np.ndarray, damp: float = 0.01) -> np.ndarray:
    """Upper Cholesky factor of the damped inverse covariance (Hinv = U^T U)."""
    H = np.asarray(H, dtype=np.float64)
    inn = H.shape[0]
    d = float(np.mean(np.diag(H)))
    Hd = H + damp * d * np.eye(inn)
    try:
        Hinv = np.linalg.inv(Hd)
        Hinv = 0.5 * (Hinv + Hinv.T)
        return np.linalg.cholesky(Hinv).T  # upper Cholesky factor of H^-1: H^-1 = U^T U
    except np.linalg.LinAlgError:
        return np.diag(1.0 / np.maximum(np.diag(Hd), 1e-8))


def apply_feedback(
    W: np.ndarray,
    H: np.ndarray,
    qmax: int = 127,
    damp: float = 0.01,
    group_size: int = 32,
    U: np.ndarray | None = None,
    block: int = 64,
) -> np.ndarray:
    """Column-by-column GPTQ error feedback on a 2D (out, in) weight matrix.

    H is the input covariance E[x x^T]. Columns are quantized in order with
    fixed per-(row, input-group) symmetric scales (matching GGUF block
    quantization); each column's quantization error is distributed over the
    remaining unquantized columns along the inverse-Hessian direction,
    minimizing tr(H (Wq - W)^T (Wq - W)) instead of the plain weight error.
    With a diagonal Hessian this degenerates to plain round-to-nearest
    (no cross-column compensation). `U` is an optional prepared factor from
    hessian_factor() (shared across experts); columns update in blocks so the
    tail update is one matrix product instead of one outer product per column.
    """
    W = W.astype(np.float64).copy()
    out, inn = W.shape
    if U is None:
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (inn, inn):
            return W.astype(np.float32)
        U = hessian_factor(H, damp)

    # Fixed per-(row, input-group) scales from the ORIGINAL weights (matches
    # GGUF block quantization; group-wise scales keep compensation bounded).
    ng = (inn + group_size - 1) // group_size
    pad = ng * group_size - inn
    Wp = np.pad(W, [(0, 0), (0, pad)]) if pad else W
    scales = np.maximum(
        np.max(np.abs(Wp.reshape(out, ng, group_size)), axis=2) / float(qmax), 1e-8
    )

    Wq = np.empty_like(W)
    for b in range(0, inn, block):
        e = min(inn, b + block)
        errs = np.empty((out, e - b), dtype=np.float64)
        for j in range(b, e):
            w = W[:, j]
            g = j // group_size
            q = np.clip(np.round(w / scales[:, g]), -qmax, qmax) * scales[:, g]
            Wq[:, j] = q
            err = (w - q) / U[j, j]
            errs[:, j - b] = err
            if j + 1 < e:
                W[:, j + 1 : e] -= np.outer(err, U[j, j + 1 : e])
        if e < inn:
            W[:, e:] -= errs @ U[b:e, e:]
    return Wq.astype(np.float32)


def hessian_mse(W: np.ndarray, What: np.ndarray, H: np.ndarray) -> float:
    """Activation-weighted output error: tr(H (Wq-W)^T (Wq-W)) / out."""
    E = What.astype(np.float64) - W.astype(np.float64)
    return float(np.sum((E @ H) * E)) / E.shape[0]


def _self_test() -> int:
    rng = np.random.default_rng(0)
    out_d, in_d = 64, 128
    W = (rng.standard_normal((out_d, in_d)) * 0.05).astype(np.float32)
    W[:, :8] *= 8.0  # outlier input channels

    # Correlated activations: x = A z -> H = E[x x^T] has off-diagonal terms.
    A = (rng.standard_normal((in_d, in_d)) * 0.1).astype(np.float64)
    A[:, :8] *= 3.0
    H = A @ A.T / in_d + 1e-3 * np.eye(in_d)

    base = hessian_mse(W, _rtn(W), H)
    Wq = apply_feedback(W, H, 127)
    fed = hessian_mse(W, Wq, H)

    # Diagonal Hessian: feedback must not regress vs plain RTN.
    Hd = np.diag(np.diag(H))
    base_diag = hessian_mse(W, _rtn(W), Hd)
    fed_diag = hessian_mse(W, apply_feedback(W, Hd, 127), Hd)

    ok = fed < base and fed_diag <= base_diag * (1 + 1e-6)
    print(
        json.dumps(
            {
                "self_test": True,
                "rtn_weighted_mse": base,
                "gptq_feedback_weighted_mse": fed,
                "improvement_pct": (1.0 - fed / base) * 100.0 if base > 0 else 0.0,
                "diag_rtn_mse": base_diag,
                "diag_feedback_mse": fed_diag,
                "ok": ok,
            },
            indent=2,
        )
    )
    return 0 if ok else 1


def _rtn(W: np.ndarray, group_size: int = 32, qmax: int = 127) -> np.ndarray:
    """Plain round-to-nearest with fixed per-(row, input-group) scales."""
    out = np.empty_like(W)
    inn = W.shape[1]
    ng = (inn + group_size - 1) // group_size
    pad = ng * group_size - inn
    Wp = np.pad(W, [(0, 0), (0, pad)]) if pad else W
    scales = np.maximum(
        np.max(np.abs(Wp.reshape(W.shape[0], ng, group_size)), axis=2) / float(qmax),
        1e-8,
    )
    for j in range(inn):
        g = j // group_size
        out[:, j] = (
            np.clip(np.round(W[:, j] / scales[:, g]), -qmax, qmax) * scales[:, g]
        )
    return out


def _select_tensors(tensors, patterns):
    selected = []
    for t in tensors:
        name = t["name"]
        if patterns and not any(p in name for p in patterns):
            continue
        if not any(k in name for k in _GATE_UP_NAMES + _DOWN_NAMES):
            continue
        if t["type_id"] not in _QUANTIZABLE_TYPES:
            continue
        if len(t["dims"]) < 2:
            continue
        selected.append(t)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default=None, help="BF16/F32/F16 reference GGUF")
    ap.add_argument(
        "--stats",
        default=None,
        help="STATS.npz from qwen4_expert_stats_gguf.py (cx_l/ch_l/hh_l)",
    )
    ap.add_argument(
        "--out", default=None, help="output GGUF copy with fed-back weights"
    )
    ap.add_argument(
        "--tensors",
        default=None,
        help="comma-separated name substrings to process (default: all routed experts)",
    )
    ap.add_argument(
        "--qmax",
        type=int,
        default=127,
        help="symmetric quantization max (default: 127)",
    )
    ap.add_argument(
        "--damp",
        type=float,
        default=0.01,
        help="Hessian damping as fraction of mean(diag(H)) (default: 0.01)",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="run synthetic self-test confirming MSE reduction",
    )
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(_self_test())

    if not (args.model and args.stats and args.out):
        ap.error("--model, --stats and --out are required (or use --self-test)")

    stats = _StatsCache(np.load(args.stats))
    print(f"loaded stats: {len(stats._files)} arrays from {args.stats}")
    tensors, data_start = parse_gguf(args.model)
    patterns = (
        [p.strip() for p in args.tensors.split(",") if p.strip()]
        if args.tensors
        else None
    )
    selected = _select_tensors(tensors, patterns)
    print(f"selected {len(selected)} candidate tensors for GPTQ feedback")

    shutil.copyfile(args.model, args.out)
    report = []
    factor_cache: dict[tuple, np.ndarray] = {}
    with open(args.out, "r+b") as f:
        for t in selected:
            name = t["name"]
            W = read_tensor(f, t, data_start)
            if W.ndim < 2:
                continue
            W = W.astype(np.float32)
            in_dim = W.shape[-1]
            n_exp = W.shape[-2] if W.ndim == 3 else 1
            m = _LAYER_RE.search(name)
            shared_key = (
                (m.group(1), in_dim)
                if (m and any(k in name for k in _GATE_UP_NAMES))
                else None
            )
            processed = 0
            for e in range(n_exp):
                H = get_hessian(stats, name, e, in_dim)
                if H is None:
                    continue
                W2 = _expert_slice(W, e)
                base = hessian_mse(W2, _rtn(W2), H)
                U = factor_cache.get(shared_key) if shared_key is not None else None
                if U is None:
                    U = hessian_factor(H, args.damp)
                    if shared_key is not None:
                        factor_cache[shared_key] = U
                Wq = apply_feedback(W2, H, args.qmax, args.damp, U=U)
                fed = hessian_mse(W2, Wq, H)
                if W.ndim == 3:
                    W[..., e, :] = Wq
                else:
                    W = Wq
                processed += 1
                report.append(
                    {
                        "tensor": name,
                        "expert": e,
                        "shape": list(W2.shape),
                        "base_mse": base,
                        "feedback_mse": fed,
                        "improvement_pct": (1.0 - fed / base) * 100.0
                        if base > 0
                        else 0.0,
                    }
                )
                print(
                    f" {name}[{e}]: H-weighted MSE {base:.6g} -> {fed:.6g} "
                    f"({report[-1]['improvement_pct']:+.2f}%)"
                )
            if processed:
                write_tensor(f, t, data_start, W)
    stats.close()

    n = len(report)
    if n:
        avg = sum(r["improvement_pct"] for r in report) / n
        print(
            json.dumps({"tensors_processed": n, "avg_improvement_pct": avg}, indent=2)
        )
    else:
        print("no tensors had matching covariance stats; output is an unmodified copy")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
