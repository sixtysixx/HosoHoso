#!/usr/bin/env python3
"""Offline post-quantization scale tuning for HosoHoso / .hosohoso packs.

Given a BF16/F32 GGUF (or a standalone tensor) and optional calibration statistics
from `qwen4_expert_stats_gguf.py` (STATS.npz), this script optimizes per-row /
per-group scale vectors for symmetric group-wise quantization so the quantized weights
match the reference weights (weighted by input activation importance where available).

The tuned scales are written to an `.npz` file (keyed by tensor name) for downstream
packers (e.g. NVFP4 / int8-row converters), and can optionally be applied in-place to
GGUF scale tensors named `<tensor>.scale` (F32).

Pipeline:
  1. Parse the reference GGUF; select 2D/3D quantizable weight tensors.
  2. Build per-tensor input importance from STATS.npz:
       - gate/up experts (blk.L.ffn_gate_exps / ffn_up_exps / ffn_gate_up_exps):
         diag(cx_L) over hidden channels
       - down experts (blk.L.ffn_down_exps): diag(ch_L) over intermediate channels
  3. Optimize group scales with PyTorch Adam (falls back to weighted least-squares
     iterations in NumPy when torch is unavailable):
       W_hat = clamp(round(W / s), -qmax, qmax) * s
       loss  = mean((W_hat - W)^2 * importance)
  4. Save scales to `--out` (.npz) and optional JSON report.

Usage:
  python tools/HosoTune/scale_tuning.py --model model.gguf \
      --stats stats.npz --out scales.npz --group-size 32 --steps 100

  python tools/HosoTune/scale_tuning.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import re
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
_SKIP_NAMES = ("per_layer_token_embd", "token_embd.weight", "output.weight")


def _group_reshape(W: np.ndarray, group_size: int):
    """Reshape last axis into (ngroups, group_size), zero-padding if needed."""
    in_dim = W.shape[-1]
    ng = (in_dim + group_size - 1) // group_size
    pad = ng * group_size - in_dim
    if pad:
        Wp = np.pad(W, [(0, 0)] * (W.ndim - 1) + [(0, pad)], mode="constant")
    else:
        Wp = W
    return Wp.reshape(Wp.shape[:-1] + (ng, group_size)), ng, pad


def _pad_importance(
    importance: np.ndarray, group_size: int, ng: int, pad: int
) -> np.ndarray:
    imp = np.asarray(importance, dtype=np.float32)
    if pad:
        imp = np.pad(imp, [(0, 0)] * (imp.ndim - 1) + [(0, pad)], mode="constant")
    return imp.reshape(imp.shape[:-1] + (ng, group_size))


def initial_scales(W: np.ndarray, group_size: int = 32, qmax: int = 127) -> np.ndarray:
    """Amax-based symmetric group scales, shape W.shape[:-1] + (ngroups, 1)."""
    Wp, _, _ = _group_reshape(W, group_size)
    s = np.max(np.abs(Wp), axis=-1, keepdims=True) / float(qmax)
    return np.maximum(s, 1e-8).astype(np.float32)


def quantize_dequantize(
    W: np.ndarray, scales: np.ndarray, group_size: int = 32, qmax: int = 127
) -> np.ndarray:
    Wp, _, pad = _group_reshape(W, group_size)
    q = np.clip(np.round(Wp / scales), -qmax, qmax)
    Wq = (q * scales).reshape(Wp.shape[:-2] + (-1,))
    if pad:
        Wq = Wq[..., : Wq.shape[-1] - pad]
    return Wq


def weighted_mse(
    W: np.ndarray, W_hat: np.ndarray, importance: np.ndarray | None = None
) -> float:
    err = (W_hat.astype(np.float64) - W.astype(np.float64)) ** 2
    if importance is not None:
        imp = np.asarray(importance, dtype=np.float64)
        if imp.ndim == 1:
            imp = imp.reshape((1,) * (W.ndim - 1) + (-1,))
        err = err * imp
    return float(np.mean(err))


def tune_scales_numpy(
    W: np.ndarray,
    importance: np.ndarray | None = None,
    group_size: int = 32,
    qmax: int = 127,
    steps: int = 50,
) -> np.ndarray:
    """Weighted least-squares scale refinement (closed form per group per step)."""
    Wp, ng, pad = _group_reshape(W, group_size)
    s = initial_scales(W, group_size, qmax)
    imp_g = None
    if importance is not None:
        imp_g = _pad_importance(importance, group_size, ng, pad)
        imp_g = np.broadcast_to(imp_g, Wp.shape)
    for _ in range(max(1, steps)):
        q = np.clip(np.round(Wp / s), -qmax, qmax)
        wgt = imp_g if imp_g is not None else 1.0
        num = np.sum((Wp * q) * wgt, axis=-1, keepdims=True)
        den = np.sum((q * q) * wgt, axis=-1, keepdims=True)
        s_new = np.maximum(num / np.maximum(den, 1e-12), 1e-8).astype(np.float32)
        if np.allclose(s_new, s, rtol=1e-6, atol=1e-9):
            s = s_new
            break
        s = s_new
    return s


def tune_scales_torch(
    W: np.ndarray,
    importance: np.ndarray | None = None,
    group_size: int = 32,
    qmax: int = 127,
    steps: int = 100,
    lr: float = 1e-2,
    device: str = "cpu",
) -> np.ndarray:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    Wp, ng, pad = _group_reshape(W, group_size)
    Wt = torch.from_numpy(np.ascontiguousarray(Wp, dtype=np.float32)).to(device)
    imp_t = None
    if importance is not None:
        imp_g = _pad_importance(importance, group_size, ng, pad)
        imp_t = torch.from_numpy(np.ascontiguousarray(imp_g, dtype=np.float32)).to(
            device
        )
        imp_t = imp_t.expand_as(Wt)

    s0 = torch.clamp(Wt.abs().amax(dim=-1, keepdim=True) / float(qmax), min=1e-8)
    log_s = torch.nn.Parameter(torch.log(s0))
    opt = torch.optim.Adam([log_s], lr=lr)
    for _ in range(max(1, steps)):
        opt.zero_grad()
        s = torch.exp(log_s)
        q = torch.clamp(torch.round(Wt / s), -qmax, qmax)
        W_hat = q * s
        err = (W_hat - Wt) ** 2
        if imp_t is not None:
            err = err * imp_t
        loss = err.mean()
        loss.backward()
        opt.step()
    return torch.exp(log_s).detach().cpu().numpy().astype(np.float32)


def tune_scales(
    W: np.ndarray,
    importance: np.ndarray | None = None,
    group_size: int = 32,
    qmax: int = 127,
    steps: int = 100,
    lr: float = 1e-2,
    device: str = "cpu",
    use_torch: bool = True,
) -> np.ndarray:
    if use_torch:
        try:
            return tune_scales_torch(W, importance, group_size, qmax, steps, lr, device)
        except ImportError:
            pass
    return tune_scales_numpy(W, importance, group_size, qmax, max(1, steps // 2))


def _tensor_importance(name: str, stats, hidden_in: int) -> np.ndarray | None:
    """Return per-input-channel importance for a tensor from STATS.npz, or None."""
    if stats is None:
        return None
    m = _LAYER_RE.search(name)
    if not m:
        return None
    layer = int(m.group(1))
    if any(k in name for k in _GATE_UP_NAMES):
        key = f"cx_{layer}"
    elif any(k in name for k in _DOWN_NAMES):
        key = f"ch_{layer}"
    else:
        return None
    if key not in stats:
        return None
    C = np.asarray(stats[key], dtype=np.float32)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        return None
    diag = np.diag(C).astype(np.float32)
    if diag.shape[0] != hidden_in:
        return None
    diag = np.maximum(diag, 1e-8)
    diag = diag / float(np.mean(diag))
    return diag


def _select_tensors(
    tensors,
    patterns: list[str] | None,
    max_tensors: int | None,
    include_large: bool,
    max_bytes: int,
):
    selected = []
    for t in tensors:
        name = t["name"]
        if any(s in name for s in _SKIP_NAMES):
            continue
        if len(t["dims"]) < 2:
            continue
        if t["type_id"] not in (0, 1, 30):  # F32, F16, BF16 only
            continue
        if patterns and not any(p in name for p in patterns):
            continue
        nbytes = 1
        for d in t["dims"]:
            nbytes *= d
        nbytes *= {0: 4, 1: 2, 30: 2}[t["type_id"]]
        if not include_large and nbytes > max_bytes:
            continue
        selected.append(t)
        if max_tensors and len(selected) >= max_tensors:
            break
    return selected


def _self_test() -> int:
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
    W[:, :8] *= 8.0  # outlier input channels
    importance = np.ones(128, dtype=np.float32)
    importance[:8] = 4.0

    s0 = initial_scales(W, group_size=32, qmax=127)
    base_mse = weighted_mse(W, quantize_dequantize(W, s0, 32, 127), importance)
    s1 = tune_scales(W, importance, group_size=32, qmax=127, steps=80)
    tuned_mse = weighted_mse(W, quantize_dequantize(W, s1, 32, 127), importance)

    ok = tuned_mse <= base_mse
    print(
        json.dumps(
            {
                "self_test": True,
                "baseline_weighted_mse": base_mse,
                "tuned_weighted_mse": tuned_mse,
                "improvement_pct": (1.0 - tuned_mse / base_mse) * 100.0
                if base_mse > 0
                else 0.0,
                "ok": ok,
            },
            indent=2,
        )
    )
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", help="BF16/F32/F16 reference GGUF")
    ap.add_argument(
        "--stats", default=None, help="STATS.npz from qwen4_expert_stats_gguf.py"
    )
    ap.add_argument("--out", default=None, help="output scales .npz")
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument(
        "--qmax",
        type=int,
        default=127,
        help="symmetric quantization max (127 for int8)",
    )
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument(
        "--device",
        default="auto",
        help="torch device: auto (cuda if available else cpu), cpu, or cuda[:idx]",
    )
    ap.add_argument("--max-tensors", type=int, default=None)
    ap.add_argument(
        "--max-tensor-gb",
        type=float,
        default=2.0,
        help="skip tensors larger than this (default 2 GiB)",
    )
    ap.add_argument("--include-large", action="store_true")
    ap.add_argument("--no-torch", action="store_true", help="force NumPy LSQ path")
    ap.add_argument(
        "--apply-gguf",
        default=None,
        help="quantized GGUF with <tensor>.scale F32 tensors to update",
    )
    ap.add_argument(
        "--out-gguf", default=None, help="destination GGUF for --apply-gguf"
    )
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(_self_test())

    if not args.model or not args.out:
        ap.error("--model and --out are required (or use --self-test)")

    stats = None
    if args.stats:
        stats = np.load(args.stats)
        print(f"loaded stats: {len(stats.files)} arrays from {args.stats}")

    tensors, data_start = parse_gguf(args.model)
    patterns = (
        [p.strip() for p in args.tensors.split(",") if p.strip()]
        if args.tensors
        else None
    )
    selected = _select_tensors(
        tensors,
        patterns,
        args.max_tensors,
        args.include_large,
        int(args.max_tensor_gb * (1024**3)),
    )
    print(f"selected {len(selected)} tensors for scale tuning")

    scales_out = {}
    if args.device == "auto":
        try:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    report = []
    with open(args.model, "rb") as f:
        for t in selected:
            W = read_tensor(f, t, data_start).astype(np.float32)
            if W.ndim < 2:
                continue
            in_dim = W.shape[-1]
            imp = _tensor_importance(t["name"], stats, in_dim)
            s0 = initial_scales(W, args.group_size, args.qmax)
            base_mse = weighted_mse(
                W, quantize_dequantize(W, s0, args.group_size, args.qmax), imp
            )
            s1 = tune_scales(
                W,
                imp,
                args.group_size,
                args.qmax,
                args.steps,
                args.lr,
                args.device,
                use_torch=not args.no_torch,
            )
            tuned_mse = weighted_mse(
                W, quantize_dequantize(W, s1, args.group_size, args.qmax), imp
            )
            scales_out[t["name"]] = s1
            rec = {
                "tensor": t["name"],
                "shape": list(W.shape),
                "groups": int(s1.shape[-2]),
                "baseline_mse": base_mse,
                "tuned_mse": tuned_mse,
                "improvement_pct": (1.0 - tuned_mse / base_mse) * 100.0
                if base_mse > 0
                else 0.0,
                "used_stats": imp is not None,
            }
            report.append(rec)
            print(
                f"  {t['name']}: MSE {base_mse:.6g} -> {tuned_mse:.6g} ({rec['improvement_pct']:+.2f}%)"
            )

    np.savez(args.out, **scales_out)
    print(f"wrote {args.out} ({len(scales_out)} tensors)")
    report_path = args.out + ".json"
    with open(report_path, "w") as rf:
        json.dump(
            {
                "model": args.model,
                "stats": args.stats,
                "group_size": args.group_size,
                "qmax": args.qmax,
                "steps": args.steps,
                "tensors": report,
            },
            rf,
            indent=2,
        )
    print(f"wrote {report_path}")

    if args.apply_gguf:
        if not args.out_gguf:
            ap.error("--apply-gguf requires --out-gguf")
        import shutil

        shutil.copyfile(args.apply_gguf, args.out_gguf)
        qtensors, qdata_start = parse_gguf(args.out_gguf)
        qby = {t["name"]: t for t in qtensors}
        applied = 0
        with open(args.out_gguf, "r+b") as f:
            for name, scales in scales_out.items():
                st = qby.get(name + ".scale")
                if st is None or st["type_id"] != 0:
                    continue
                if int(np.prod(st["dims"])) != scales.size:
                    continue
                write_tensor(f, st, qdata_start, scales.reshape(-1))
                applied += 1
        print(f"applied scales to {applied} <tensor>.scale tensors in {args.out_gguf}")
        if applied == 0:
            print(
                "note: K-quant GGUFs embed scales in blocks; use the .npz with the pack converter instead"
            )


if __name__ == "__main__":
    main()
