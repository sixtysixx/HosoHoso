"""Rank-99% energy probe of Qwen4's dense 2D projections (M3.1 of the weight-methods plan).

  qwen4_lowrank_probe.py --checkpoint DIR [--samples 4] [--threshold 0.5]

For each dense projection kind (attention q/k/v/o, the indexer's fused qk, the gated delta-net's in_proj_qkv /
in_proj_z / out_proj, the shared expert's gate/up/down), samples up to --samples layers, computes the singular values
of the BF16 matrix and reports the rank holding 99% (and 95%) of the squared energy against min(rows, cols).  A kind
qualifies for M3 when rank99 / min(rows, cols) <= --threshold on every sampled layer; the plan stops M3 when no kind
qualifies.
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
import checkpoint as C

KINDS = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.in_proj_z.weight",
    "linear_attn.out_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--samples", type=int, default=4, help="layers sampled per projection kind"
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="rank99 / min(rows, cols) at or below this qualifies",
    )
    a = ap.parse_args()

    ck = C.Checkpoint(a.checkpoint)
    layers = int(ck.text["num_hidden_layers"])
    prefix = "model.language_model.layers."
    print(
        f"{'kind':40s} {'layer':>5s} {'shape':>13s} {'min':>5s} {'r99':>5s} {'r99/min':>7s} {'r95/min':>7s}"
    )
    qualified, total = [], 0
    for kind in KINDS:
        present = [l for l in range(layers) if prefix + f"{l}.{kind}" in ck.t]
        if not present:
            continue
        total += 1
        step = max(1, len(present) // a.samples)
        chosen = present[::step][: a.samples]
        ratios = []
        for l in chosen:
            name = prefix + f"{l}.{kind}"
            x = ck.values(name)
            if x.ndim != 2:
                raise SystemExit(f"{name}: shape {x.shape}, expected 2D")
            s = np.linalg.svd(x.astype(np.float32), compute_uv=False)
            e = np.cumsum(s.astype(np.float64) ** 2)
            e /= e[-1]
            r99 = int(np.searchsorted(e, 0.99) + 1)
            r95 = int(np.searchsorted(e, 0.95) + 1)
            m = min(x.shape)
            ratios.append(r99 / m)
            print(
                f"{kind:40s} {l:5d} {str(x.shape):>13s} {m:5d} {r99:5d} {r99 / m:7.3f} {r95 / m:7.3f}",
                flush=True,
            )
        if max(ratios) <= a.threshold:
            qualified.append((kind, min(ratios), max(ratios)))
    print()
    if qualified:
        print(
            f"QUALIFY ({len(qualified)}/{total} kinds, every sampled layer <= {a.threshold:.2f}):"
        )
        for kind, lo, hi in qualified:
            print(f"  {kind}: rank99/min {lo:.3f}..{hi:.3f}")
        print("M3.1 verdict: PROCEED")
    else:
        print(
            f"QUALIFY (0/{total} kinds): every sampled projection needs > {a.threshold:.2f} x min(rows, cols) for 99% energy"
        )
        print("M3.1 verdict: STOP (no qualifying dense projection)")


if __name__ == "__main__":
    main()
