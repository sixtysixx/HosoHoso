"""Ternary (BitNet-style) PTQ feasibility probe on Qwen4's routed experts (M6.1 of the weight-methods plan).

  qwen4_ternary_probe.py --checkpoint DIR [--layers 0-39] [--workers N] [--threshold 0.7]

For each sampled layer, expert and role (gate_proj, up_proj, down_proj) the block-FP8 weights are dequantized to
float32, ternary-rounded per row (scale = mean(|w|) over the row, |w| > threshold * scale -> sign(w) * scale, else 0)
and compared with the NVFP4 baseline (checkpoint.nvfp4_quantize without calibration weights, dequantized back).  The
reported number is relative squared error sum((Wq - W)^2) / sum(W^2) accumulated per role; M6 proceeds only when
ternary / NVFP4 <= 2.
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


def _entries(ck: C.Checkpoint, layer: int):
    out = []
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    for e in range(int(ck.text["num_experts"])):
        ex = []
        for r in ROLES:
            w = prefix + f"{e}.{r}.weight"
            s = prefix + f"{e}.{r}.weight_scale_inv"
            wp, wo, wdt, wsh, _ = ck.t[w]
            sp, so, sdt, ssh, _ = ck.t[s]
            ex.append((str(wp), wo, wdt, wsh, str(sp), so, sdt, ssh))
        out.append(ex)
    return out


def _dequant(ent):
    wp, wo, wdt, (rows, cols), sp, so, sdt, ssh = ent
    codes = np.fromfile(wp, dtype=np.uint8, count=rows * cols, offset=wo).reshape(
        rows, cols
    )
    sc = np.fromfile(
        sp, dtype="<f4" if sdt == "F32" else "<u2", count=ssh[0] * ssh[1], offset=so
    )
    if sdt == "BF16":
        sc = C.S._bf16_to_f32(sc.view("<u2"))
    return C.fp8_block_dequant(codes, sc.reshape(ssh), np.arange(rows), cols)


def _nvfp4_dequant(x: np.ndarray) -> np.ndarray:
    codes, sc, s2 = C.nvfp4_quantize(x)
    rows, cols = x.shape
    v = np.empty((rows, cols), np.float32)
    v[:, 0::2] = E2M1[codes & 15]
    v[:, 1::2] = E2M1[codes >> 4]
    v *= np.repeat(E4M3[sc], 16, axis=1)
    v *= np.float32(s2)
    return v


def _layer_job(args):
    layer, entries, threshold = args
    acc = {
        r: [0.0, 0.0, 0.0] for r in ROLES
    }  # [ternary sq err, nvfp4 sq err, w sq sum]
    for ex in entries:
        for r, ent in zip(ROLES, ex):
            x = _dequant(ent)
            if not np.isfinite(x).all():
                return f"layer {layer} {r}: non-finite weight"
            scale = np.abs(x).mean(axis=1, keepdims=True)
            q = np.where(
                x > threshold * scale,
                scale,
                np.where(x < -threshold * scale, -scale, 0.0),
            ).astype(np.float32)
            b = _nvfp4_dequant(x)
            w2 = float(np.sum(x.astype(np.float64) ** 2))
            acc[r][0] += float(np.sum((q.astype(np.float64) - x) ** 2))
            acc[r][1] += float(np.sum((b.astype(np.float64) - x) ** 2))
            acc[r][2] += w2
    return layer, acc


def _parse_layers(s: str) -> list[int]:
    if "-" in s and "," not in s:
        lo, hi = s.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--workers", type=int, default=min(24, multiprocessing.cpu_count()))
    ap.add_argument("--threshold", type=float, default=0.7)
    a = ap.parse_args()

    ck = C.Checkpoint(a.checkpoint)
    layers = _parse_layers(a.layers)
    jobs = [(l, _entries(ck, l), a.threshold) for l in layers]
    tot = {r: [0.0, 0.0, 0.0] for r in ROLES}
    with multiprocessing.Pool(a.workers) as pool:
        for res in pool.imap_unordered(_layer_job, jobs):
            if isinstance(res, str):
                raise SystemExit(res)
            l, acc = res
            print(
                f"layer {l:2d}: "
                + "  ".join(
                    f"{r} relmse tern {acc[r][0] / acc[r][2]:.5f} nvfp4 {acc[r][1] / acc[r][2]:.5f} ratio {acc[r][0] / acc[r][1]:.2f}"
                    for r in ROLES
                ),
                flush=True,
            )
            for r in ROLES:
                for i in range(3):
                    tot[r][i] += acc[r][i]
    print()
    ratios = []
    for r in ROLES:
        t, n, w = tot[r]
        ratio = t / n
        ratios.append(ratio)
        print(
            f"{r:10s}: relative MSE ternary {t / w:.5f}, NVFP4 {n / w:.5f}, ratio ternary/NVFP4 {ratio:.2f}"
        )
    overall = sum(tot[r][0] for r in ROLES) / sum(tot[r][1] for r in ROLES)
    print(f"overall ternary/NVFP4 MSE ratio: {overall:.2f}")
    print(
        "M6.1 verdict: "
        + (
            "PROCEED (ratio <= 2)"
            if overall <= 2.0
            else "STOP (ternary PTQ not viable without QAT)"
        )
    )


if __name__ == "__main__":
    main()
