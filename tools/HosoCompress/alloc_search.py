"""Calibration-aware mixed-precision allocation for auto_compress.py.

Independent implementation of the public allocation idea described by Ora
Computing: estimate each tensor's quantization error, then spend the byte
budget where it reduces total error most.  This module is not Ora code and
does not implement Ora's proprietary pruning, QAT, or scale tuning.

The cost model is a group-wise uniform quantizer at each candidate type's
nominal bit width.  With --imatrix-sensitivity the tensor error is weighted
by squared activation RMS, so sensitive input channels matter more.
"""

from __future__ import annotations

import math

from HosoHelper.gguf_io import read_tensor_sample, tensor_bytes

_NOMINAL_BITS = {
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    "Q1_0": 1.0,
    "Q2_0": 2.0,
    "Q2_K": 2.0,
    "Q3_K": 3.0,
    "Q4_0": 4.0,
    "Q4_1": 4.0,
    "Q4_K": 4.0,
    "Q5_0": 5.0,
    "Q5_1": 5.0,
    "Q5_K": 5.0,
    "Q6_K": 6.0,
    "Q8_0": 8.0,
    "IQ1_S": 1.56,
    "IQ1_M": 1.75,
    "IQ2_XXS": 2.06,
    "IQ2_XS": 2.31,
    "IQ2_S": 2.56,
    "IQ3_XXS": 3.06,
    "IQ3_S": 3.44,
    "IQ4_NL": 4.0,
    "IQ4_XS": 4.25,
    "MXFP4": 4.0,
    "NVFP4": 4.0,
    "TQ1_0": 1.69,
    "TQ2_0": 2.0,
}


def nominal_bits(type_name: str, dims) -> float:
    """Nominal value precision of a quantization type, in bits."""
    if type_name in _NOMINAL_BITS:
        return _NOMINAL_BITS[type_name]
    n = math.prod(dims)
    return tensor_bytes(dims, type_name) * 8.0 / max(n, 1)


def quant_mse(sample, bits: float, group_size: int = 32) -> float:
    """Reconstruction MSE of group-wise symmetric uniform quantization."""
    import numpy as np

    if bits >= 16.0:
        return 0.0
    a = np.asarray(sample, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return 0.0
    qmax = max(1.0, 2.0 ** (bits - 1.0) - 1.0)
    ng = (a.size + group_size - 1) // group_size
    pad = ng * group_size - a.size
    if pad:
        a = np.pad(a, (0, pad))
    g = a.reshape(ng, group_size)
    scales = np.maximum(np.max(np.abs(g), axis=1, keepdims=True) / qmax, 1e-30)
    q = np.clip(np.round(g / scales), -qmax, qmax) * scales
    return float(np.mean((g - q) ** 2))


def build_costs(
    path: str,
    tensors: list[dict],
    data_start: int,
    ladders: dict[str, list[str]],
    kind_of,
    act_rms: dict[str, float] | None = None,
    sample_bytes: int = 1 << 17,
    act_diag: dict | None = None,
    kind_weights: dict[str, float] | None = None,
):
    """Return {tensor_name: [(type, bytes, predicted_error), ...]} per ladder rung."""
    import numpy as np

    act_weight: dict[str, float] = {}
    if act_rms:
        vals = [
            float(act_rms[t["name"]])
            for t in tensors
            if float(act_rms.get(t["name"], 0.0)) > 0.0
        ]
        if vals:
            mean = sum(vals) / len(vals)
            if mean > 0.0:
                act_weight = {
                    t["name"]: (float(act_rms[t["name"]]) / mean) ** 2
                    for t in tensors
                    if float(act_rms.get(t["name"], 0.0)) > 0.0
                }
    kw = kind_weights or {}

    costs: dict[str, list[tuple[str, int, float]]] = {}
    with open(path, "rb") as f:
        for t in tensors:
            name = t["name"]
            kind = kind_of(name)
            lad = ladders[kind]
            raw = [(ty, tensor_bytes(t["dims"], ty)) for ty in lad]
            zero = [(ty, nbytes, 0.0) for ty, nbytes in raw]
            if len(lad) < 2 or t["type_id"] not in (0, 1, 30):
                costs[name] = zero
                continue
            sample = read_tensor_sample(f, t, data_start, sample_bytes)
            if sample is None or sample.size == 0:
                costs[name] = zero
                continue
            n = math.prod(t["dims"])
            kmult = float(kw.get(kind, 1.0))
            diag_vec = act_diag.get(name) if act_diag else None
            d_norm = None
            if diag_vec is not None and len(diag_vec) > 0:
                d = np.asarray(diag_vec, dtype=np.float64).reshape(-1)
                d_pos = d[np.isfinite(d) & (d > 0.0)]
                d_mean = float(np.mean(d_pos)) if d_pos.size > 0 else 0.0
                if d_mean > 0.0:
                    d_norm = np.where(np.isfinite(d) & (d > 0.0), d / d_mean, 0.0)
                    weight = float(np.mean(d_norm**2))
                else:
                    weight = act_weight.get(name, 1.0)
            else:
                weight = act_weight.get(name, 1.0)
            total_w = weight * kmult
            if (
                d_norm is not None
                and d_norm.size > 0
                and sample.size % d_norm.size == 0
            ):
                cols = np.asarray(sample, dtype=np.float64).reshape(-1, d_norm.size)
                col_w = d_norm**2

                def _diag_mse(bits: float) -> float:
                    if bits >= 16.0:
                        return 0.0
                    flat = cols.reshape(-1)
                    qmax = max(1.0, 2.0 ** (bits - 1.0) - 1.0)
                    ng = (flat.size + 31) // 32
                    pad = ng * 32 - flat.size
                    if pad:
                        flat = np.pad(flat, (0, pad))
                    g = flat.reshape(ng, 32)
                    sc = np.maximum(
                        np.max(np.abs(g), axis=1, keepdims=True) / qmax, 1e-30
                    )
                    q = (np.clip(np.round(g / sc), -qmax, qmax) * sc).reshape(-1)[
                        : cols.size
                    ]
                    err2 = (cols - q.reshape(cols.shape)) ** 2
                    return float(np.mean(err2 * col_w[None, :]))

                costs[name] = [
                    (ty, nbytes, _diag_mse(nominal_bits(ty, t["dims"])) * n * kmult)
                    for ty, nbytes in raw
                ]
            else:
                costs[name] = [
                    (
                        ty,
                        nbytes,
                        quant_mse(sample, nominal_bits(ty, t["dims"])) * n * total_w,
                    )
                    for ty, nbytes in raw
                ]
    return costs


def allocate_search(
    tensors: list[dict],
    costs: dict[str, list[tuple[str, int, float]]],
    budget_bytes: int,
):
    """Minimize predicted total error under the byte budget.

    Starts at each ladder's minimum and greedily applies the best error
    reduction per byte, then applies exchange steps (one tensor up, one down)
    until no improving move remains.
    """
    levels = {t["name"]: 0 for t in tensors}
    total = sum(costs[t["name"]][0][1] for t in tensors)

    def objective() -> float:
        return sum(costs[t["name"]][levels[t["name"]]][2] for t in tensors)

    def best_fitting_upgrade() -> str | None:
        best_score, best_name = None, None
        remaining = budget_bytes - total
        for t in tensors:
            name = t["name"]
            ent = costs[name]
            lv = levels[name]
            if lv + 1 >= len(ent):
                continue
            gain = ent[lv][2] - ent[lv + 1][2]
            delta = ent[lv + 1][1] - ent[lv][1]
            if gain <= 0.0:
                continue
            if delta > 0:
                if delta > remaining:
                    continue
                score = gain / delta
            else:
                score = float("inf")
            if best_score is None or score > best_score:
                best_score, best_name = score, name
        return best_name

    def best_exchange():
        remaining = budget_bytes - total
        receivers = []
        donors = []
        for t in tensors:
            name = t["name"]
            ent = costs[name]
            lv = levels[name]
            if lv + 1 < len(ent):
                gain = ent[lv][2] - ent[lv + 1][2]
                delta = ent[lv + 1][1] - ent[lv][1]
                if gain > 0.0 and delta > 0:
                    receivers.append((name, delta, gain))
            if lv > 0:
                free = ent[lv][1] - ent[lv - 1][1]
                loss = ent[lv - 1][2] - ent[lv][2]
                if free > 0 and loss >= 0.0:
                    donors.append((name, free, loss))
        eps = 1e-12 * max(1.0, abs(objective()))
        best = None
        for rname, need, gain in receivers:
            for dname, free, loss in donors:
                if dname == rname or need - free > remaining:
                    continue
                net = gain - loss
                if net <= eps:
                    continue
                if best is None or net > best[0]:
                    best = (net, rname, dname)
        return best

    max_rounds = max(16, 8 * len(tensors))
    for _ in range(max_rounds):
        changed = False
        while True:
            name = best_fitting_upgrade()
            if name is None:
                break
            ent = costs[name]
            lv = levels[name]
            total += ent[lv + 1][1] - ent[lv][1]
            levels[name] = lv + 1
            changed = True
        exchange = best_exchange()
        if exchange is not None:
            _, rname, dname = exchange
            re_ent, de_ent = costs[rname], costs[dname]
            rl, dl = levels[rname], levels[dname]
            total += (re_ent[rl + 1][1] - re_ent[rl][1]) + (
                de_ent[dl - 1][1] - de_ent[dl][1]
            )
            levels[rname] = rl + 1
            levels[dname] = dl - 1
            changed = True
        if not changed:
            break

    choice = {t["name"]: costs[t["name"]][levels[t["name"]]][0] for t in tensors}
    total = sum(costs[name][levels[name]][1] for name in levels)
    return choice, total, objective()
