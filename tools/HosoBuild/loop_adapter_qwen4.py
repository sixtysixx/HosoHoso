"""Convert a Looped-Qwen4 sidecar checkpoint (ckpt_best/ckpt_final layout) to
HosoHoso's loop_adapter_mlx.* format. Folding per the MLX reference: for extra
pass p (1..T-1), p_idx=p-1, rem_idx=T-1-p (clamped):
  gs_tanh[p]=tanh(g_state_base+g_state_pass[p_idx]+g_state_rem[rem_idx])
  gm_tanh[p] =tanh(g_mix_base+g_mix_pass[p_idx]+g_mix_rem[rem_idx])
  gamma_tanh[p]=tanh(gamma+gamma_pass[p_idx]+gamma_rem[rem_idx])
  one_plus_dkappa_tanh[p]=1+tanh(delta_kappa+dkappa_pass[p_idx]+dkappa_rem[rem_idx])
Norms are zero-centered in the source; emit 1+w. Projections transposed to BF16.
Usage: python tools/HosoBuild/loop_adapter_qwen4.py CKPT.safetensors CKPT.json OUTDIR
"""

from __future__ import annotations
import json
import pathlib
import struct
import sys
import numpy as np

LT = chr(60)  # little-endian marker, avoids a literal in this source


def read_st(path):
    raw = path.read_bytes()
    (n,) = struct.unpack(LT + "Q", raw[:8])
    header = json.loads(raw[8 : 8 + n].decode("utf-8"))
    base = 8 + n
    out = {}
    for name, e in header.items():
        if name == "__metadata__":
            continue
        lo, hi = e["data_offsets"]
        buf = raw[base + lo : base + hi]
        dt = e["dtype"]
        if dt == "F32":
            arr = np.frombuffer(buf, dtype=LT + "f4").reshape(e["shape"])
        elif dt == "BF16":
            arr = np.frombuffer(buf, dtype="uint16").reshape(e["shape"])
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        out[name] = arr
    return out


def to_bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16
    return r.astype(np.uint16)


def write_st(path, tensors):
    header = {}
    chunks = []
    off = 0
    for name in sorted(tensors):
        arr = tensors[name]
        if arr.dtype == np.uint16:
            dt = "BF16"
        else:
            dt = "F32"
            arr = np.ascontiguousarray(arr, dtype=LT + "f4")
        b = arr.tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(b)],
        }
        chunks.append(b)
        off += len(b)
    hj = json.dumps(header).encode("utf-8")
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack(LT + "Q", len(hj)))
        f.write(hj)
        for c in chunks:
            f.write(c)


def clamp_slot(idx, n):
    return max(0, min(idx, n - 1)) if n > 0 else 0


def fold(base, pas, rem, p_idx, rem_idx):
    v = base.astype(np.float32).copy()
    if pas is not None:
        v = v + pas[clamp_slot(p_idx, pas.shape[0])].astype(np.float32)
        v = v + rem[clamp_slot(rem_idx, rem.shape[0])].astype(np.float32)
    return v


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    st_path, json_path, outdir = map(pathlib.Path, sys.argv[1:4])
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    cfg = meta.get("loop_config", meta)
    T = int(cfg["num_passes"])
    if int(cfg.get("coda_lora_layers", 0)) != 0:
        raise ValueError("coda_lora_layers != 0 unsupported by HosoHoso loader")
    t = read_st(st_path)
    out = {}
    out["workspace_entry.norm_a.weight"] = t["workspace_entry.norm_a.weight"] + 1.0
    out["workspace_entry.norm_s.weight"] = t["workspace_entry.norm_s.weight"] + 1.0
    out["workspace_entry.entry_a_t"] = to_bf16(t["workspace_entry.entry_a"].T)
    out["workspace_entry.entry_b_t"] = to_bf16(t["workspace_entry.entry_b"].T)
    mixers = [int(x) for x in cfg["mixer_layers"]]
    for lid in mixers:
        p = f"cross_pass_mixers.{lid}."
        out[f"mixer.{lid}.norm.weight"] = t[p + "norm.weight"] + 1.0
        out[f"mixer.{lid}.mix_a_t"] = to_bf16(t[p + "mix_a"].T)
        out[f"mixer.{lid}.mix_b_t"] = to_bf16(t[p + "mix_b"].T)
    for p in range(1, T):
        p_idx, rem_idx = p - 1, T - 1 - p
        gs = fold(
            t["workspace_entry.g_state_base"],
            t.get("workspace_entry.g_state_pass"),
            t.get("workspace_entry.g_state_rem"),
            p_idx,
            rem_idx,
        )
        gm = fold(
            t["workspace_entry.g_mix_base"],
            t.get("workspace_entry.g_mix_pass"),
            t.get("workspace_entry.g_mix_rem"),
            p_idx,
            rem_idx,
        )
        out[f"pass.{p}.workspace_entry.gs_tanh"] = np.tanh(gs)
        out[f"pass.{p}.workspace_entry.gm_tanh"] = np.tanh(gm)
        for lid in mixers:
            sp = f"cross_pass_mixers.{lid}."
            g = fold(
                t[sp + "gamma"],
                t.get(sp + "gamma_pass"),
                t.get(sp + "gamma_rem"),
                p_idx,
                rem_idx,
            )
            dk = fold(
                t[sp + "delta_kappa"],
                t.get(sp + "dkappa_pass"),
                t.get(sp + "dkappa_rem"),
                p_idx,
                rem_idx,
            )
            out[f"pass.{p}.mixer.{lid}.gamma_tanh"] = np.tanh(g)
            out[f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"] = 1.0 + np.tanh(dk)
    outdir.mkdir(parents=True, exist_ok=True)
    write_st(outdir / "loop_adapter_mlx.safetensors", out)
    flat = {
        "hidden_size": int(cfg["hidden_size"]),
        "hc_count": int(cfg.get("hc_count", cfg.get("hc", 4))),
        "core_start": int(cfg["core_start"]),
        "core_end": int(cfg["core_end"]),
        "num_passes": T,
        "mixer_layers": mixers,
        "delta_rms_match": bool(cfg.get("delta_rms_match", True)),
        "s_hat_mode": cfg.get("s_hat_mode", "rms_match"),
        "coda_lora_layers": 0,
        "rank": int(cfg.get("entry_rank", cfg.get("mixer_rank", 128))),
    }
    (outdir / "loop_adapter_mlx.json").write_text(
        json.dumps(flat, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(out)} tensors, T={T}, mixers={mixers} -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
