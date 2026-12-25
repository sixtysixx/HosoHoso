#!/usr/bin/env python3
"""AWQ-style per-channel scaling, norm-folded, pre-quantize (in-place patch).

Model-generic entry point with one implemented tensor profile: Inkling-2-Mini.
Other layouts (e.g. Qwen4) are rejected with a clear error before any output is
written.

For y = W.x where x = rmsnorm(h)*g: W[:,i] *= s_i and g_i /= s_i leaves the
model function unchanged in exact arithmetic. Scales s_i = act_rms_i^alpha
normalized to geomean 1, act_rms from imatrix in_sum2/count per input channel.
Consumer sets follow llama-src/src/models/inkling2.cpp for the Inkling-2-Mini
profile (attn_norm / *_inp_norm -> q,k,v,rel,sink_proj,gate(+conv_proj
non-SWA); ffn_norm -> gate_inp,gate_up).
Never scales attn_output or ffn_down_exps (no preceding norm / post-SiLU).
"""

from __future__ import annotations
import argparse
import math
import os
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


def load_per_channel(path):
    """{base_name: act_rms vector over input channels (GGUF dims[0])}."""
    tensors, data_start = parse_gguf(path)
    by_name = {t["name"]: t for t in tensors}
    out = {}
    with open(path, "rb") as f:
        for name, t in by_name.items():
            if not name.endswith(".in_sum2"):
                continue
            base = name[: -len(".in_sum2")]
            ct = by_name.get(base + ".counts")
            if ct is None:
                continue
            f.seek(data_start + ct["offset"])
            count = (
                float(np.frombuffer(f.read(4), dtype=np.float32)[0])
                if ct["type_id"] == 0
                else 0.0
            )
            if count <= 0:
                continue
            n = math.prod(t["dims"])
            f.seek(data_start + t["offset"])
            vals = np.frombuffer(f.read(n * 4), dtype=np.float32).astype(np.float64)
            arr = vals.reshape(
                tuple(reversed(t["dims"]))
            )  # last axis = dims[0] = input channel
            if arr.ndim > 1:
                arr = arr.mean(axis=tuple(range(arr.ndim - 1)))
            out[base] = np.sqrt(np.maximum(arr, 0.0) / count)
    return out


def scales_from(act, alpha, label):
    act = np.asarray(act, dtype=np.float64)
    pos = act[act > 0]
    if pos.size == 0:
        raise SystemExit(f"no positive activations for {label}")
    if np.any(act <= 0):
        print(
            f"WARN {label}: {int(np.sum(act <= 0))} non-positive channels clipped to min positive"
        )
        act = np.where(act > 0, act, pos.min())
    log_s = alpha * np.log(act)
    log_s -= log_s.mean()  # geomean(s) = 1
    return np.exp(log_s)


def rmsnorm(h, g, eps=1e-6):
    return h / math.sqrt(float(np.mean(h.astype(np.float64) ** 2)) + eps) * g


def equiv_check(groups, tensors_by_name, data_start, model_path):
    """Float64 identity check per group on one SWA + one non-SWA layer (+ffn)."""
    rng = np.random.default_rng(0)
    checked = {"swa": False, "ffn": False, "q": False, "k": False, "v": False}
    with open(model_path, "rb") as f:
        for grp in groups:
            kind = grp["kind"]
            if kind == "swa" and checked["swa"]:
                continue
            if kind == "nonswa":
                part = (
                    "q"
                    if grp["norm"].endswith("attn_q_inp_norm.weight")
                    else (
                        "k" if grp["norm"].endswith("attn_k_inp_norm.weight") else "v"
                    )
                )
                if checked[part]:
                    continue
            if kind == "ffn" and checked["ffn"]:
                continue
            g = (
                read_tensor(f, tensors_by_name[grp["norm"]], data_start)
                .astype(np.float64)
                .reshape(-1)
            )
            s = grp["s"]
            h = rng.standard_normal(g.size)
            x = rmsnorm(h, g)
            x2 = rmsnorm(h, g / s)
            for cname in grp["consumers"]:
                W = read_tensor(f, tensors_by_name[cname], data_start).astype(
                    np.float64
                )
                if W.ndim == 3:  # experts: check expert 0 slice (same op per expert)
                    W = W[0]
                y = W @ x
                y2 = (W * s) @ x2
                denom = max(float(np.max(np.abs(y))), 1e-12)
                rel = float(np.max(np.abs(y - y2))) / denom
                assert rel < 1e-5, f"EQUIV FAIL {cname}: rel={rel}"
            print(f"EQUIV_OK {grp['norm']} consumers={grp['consumers']}")
            if kind == "swa":
                checked["swa"] = True
            elif kind == "nonswa":
                checked[part] = True
            else:
                checked["ffn"] = True
            if all(checked.values()):
                break


INKLING2_PROFILE = "Inkling-2-Mini norm/consumer profile"


def inkling2_layer_defs(p, by_name):
    """Consumer groups for one layer under the Inkling-2-Mini profile.

    Fails with a clear error when the layer tensors do not match the profile
    instead of guessing a consumer set for an unknown layout.
    """
    if p + "attn_q_inp_norm.weight" in by_name:
        defs = [
            (
                "nonswa",
                p + "attn_q_inp_norm.weight",
                p + "attn_q.weight",
                [
                    p + "attn_q.weight",
                    p + "attn_rel.weight",
                    p + "attn_sink_proj.weight",
                    p + "attn_gate.weight",
                ],
            ),
            (
                "nonswa",
                p + "attn_k_inp_norm.weight",
                p + "attn_k.weight",
                [p + "attn_k.weight", p + "attn_k_conv_proj.weight"],
            ),
            (
                "nonswa",
                p + "attn_v_inp_norm.weight",
                p + "attn_v.weight",
                [p + "attn_v.weight", p + "attn_v_conv_proj.weight"],
            ),
        ]
    elif p + "attn_norm.weight" in by_name:
        defs = [
            (
                "swa",
                p + "attn_norm.weight",
                p + "attn_q.weight",
                [
                    p + "attn_q.weight",
                    p + "attn_k.weight",
                    p + "attn_v.weight",
                    p + "attn_rel.weight",
                    p + "attn_sink_proj.weight",
                    p + "attn_gate.weight",
                ],
            )
        ]
    else:
        raise SystemExit(
            f"unsupported tensor layout at {p[:-1]} for AWQ scaling: "
            f"no attn_norm.weight or attn_q_inp_norm.weight ({INKLING2_PROFILE})"
        )
    defs.append(
        (
            "ffn",
            p + "ffn_norm.weight",
            p + "ffn_gate_up_exps.weight",
            [p + "ffn_gate_inp.weight", p + "ffn_gate_up_exps.weight"],
        )
    )
    missing = []
    for _, norm, src, consumers in defs:
        for name in [norm, src, *consumers]:
            if name not in by_name:
                missing.append(name)
    if missing:
        raise SystemExit(
            f"unsupported tensor layout at {p[:-1]} for AWQ scaling ({INKLING2_PROFILE}): "
            f"missing {', '.join(missing)}"
        )
    return defs


def main():
    ap = argparse.ArgumentParser(
        description="AWQ-style per-channel scaling for the Inkling-2-Mini tensor profile."
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tensors, data_start = parse_gguf(args.model)
    by_name = {t["name"]: t for t in tensors}
    act = load_per_channel(args.imatrix)
    print(f"imatrix entries={len(act)} alpha={args.alpha}")

    groups = []  # {norm, consumers, s, kind}
    layers = sorted({int(n.split(".")[1]) for n in by_name if n.startswith("blk.")})
    if not layers:
        raise SystemExit(
            f"unsupported tensor layout for AWQ scaling: no blk.<n> tensors found ({INKLING2_PROFILE})"
        )
    for L in layers:
        p = f"blk.{L}."
        defs = inkling2_layer_defs(p, by_name)
        for kind, norm, src, consumers in defs:
            if src not in act:
                raise SystemExit(f"missing imatrix entry for scale source {src}")
            s = scales_from(act[src], args.alpha, src)
            nlen = by_name[norm]["dims"][0]
            assert s.size == nlen, (
                f"scale len {s.size} != norm len {nlen} for {norm} (src {src})"
            )
            for c in consumers:
                assert by_name[c]["dims"][0] == nlen, (
                    f"input dim mismatch {c}: {by_name[c]['dims'][0]} != {nlen}"
                )
            groups.append({"kind": kind, "norm": norm, "consumers": consumers, "s": s})

    equiv_check(groups, by_name, data_start, args.model)

    print(f"copying {args.model} -> {args.out}")
    shutil.copyfile(args.model, args.out)
    assert os.path.getsize(args.out) == os.path.getsize(args.model), (
        "size mismatch after copy"
    )

    with open(args.out, "r+b") as f:
        for grp in groups:
            s32 = grp["s"].astype(np.float32)
            nt = by_name[grp["norm"]]
            g = read_tensor(f, nt, data_start)
            write_tensor(f, nt, data_start, (g.reshape(-1) / s32).reshape(g.shape))
            for cname in grp["consumers"]:
                t = by_name[cname]
                W = read_tensor(f, t, data_start)
                W = W * s32  # broadcast over last axis = input channel
                write_tensor(f, t, data_start, W)
            print(f"patched {grp['norm']} (+{len(grp['consumers'])} consumers)")
    assert os.path.getsize(args.out) == os.path.getsize(args.model), (
        "size changed after patch"
    )
    print("AWQ_SCALE_DONE", args.out)


if __name__ == "__main__":
    main()
