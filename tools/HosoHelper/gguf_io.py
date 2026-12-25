"""Shared GGUF constants and binary I/O helpers."""

from __future__ import annotations
import math
import struct

# ggml type id -> (name, block elements, block bytes)
TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 62),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 128, 34),
}
NAME2ID = {v[0]: k for k, v in TYPES.items()}


def parse_gguf(path: str):
    """Return (tensors, data_start). tensors: list of dicts name/type_id/dims/offset."""
    with open(path, "rb") as f:
        head = f.read(256 * 1024 * 1024)
    magic, ver, nt, nkv = struct.unpack_from("<IIQQ", head, 0)
    assert magic == 0x46554747, "not a GGUF file"
    off = 24
    alignment = 32

    def rdstr(o):
        (n,) = struct.unpack_from("<Q", head, o)
        return head[o + 8 : o + 8 + n].decode(), o + 8 + n

    def skipval(o, t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t == 8:
            _, o = rdstr(o)
            return o
        if t == 9:
            (et,) = struct.unpack_from("<I", head, o)
            o += 4
            (ln,) = struct.unpack_from("<Q", head, o)
            o += 8
            for _ in range(ln):
                o = skipval(o, et)
            return o
        return o + sizes[t]

    for _ in range(nkv):
        k, off = rdstr(off)
        (t,) = struct.unpack_from("<I", head, off)
        off += 4
        if k == "general.alignment":
            (alignment,) = struct.unpack_from("<I", head, off)
        off = skipval(off, t)
    tensors = []
    for _ in range(nt):
        name, off = rdstr(off)
        (nd,) = struct.unpack_from("<I", head, off)
        off += 4
        dims = struct.unpack_from("<" + "Q" * nd, head, off)
        off += 8 * nd
        (ty,) = struct.unpack_from("<I", head, off)
        off += 4
        (toff,) = struct.unpack_from("<Q", head, off)
        off += 8
        tensors.append({"name": name, "type_id": ty, "dims": dims, "offset": toff})
    data_start = (off + alignment - 1) // alignment * alignment
    return tensors, data_start


def tensor_bytes(dims, type_name: str) -> int:
    tid = NAME2ID[type_name]
    _, be, bb = TYPES[tid]
    n = 1
    for d in dims:
        n *= d
    return (n // be) * bb if be > 1 else n * bb


def bf16_to_f32(u):
    import numpy as np

    return (u.astype(np.uint32) << 16).view(np.float32)


def read_tensor_sample(f, t, data_start, sample_bytes=1 << 17):
    """Read up to sample_bytes of an F32/F16/BF16 tensor as flat float32. Returns None for other types."""
    import numpy as np

    if t["type_id"] not in (0, 1, 30):
        return None
    n = math.prod(t["dims"])
    dt = {0: np.float32, 1: np.float16, 30: np.uint16}[t["type_id"]]
    item = np.dtype(dt).itemsize
    count = max(0, min(n * item, max(1, sample_bytes)) // item)
    f.seek(data_start + t["offset"])
    raw = f.read(count * item)
    if not raw:
        return np.empty(0, dtype=np.float32)
    if t["type_id"] == 30:
        return bf16_to_f32(np.frombuffer(raw, dtype=np.uint16))
    return np.frombuffer(raw, dtype=dt).astype(np.float32)


def f32_to_bf16(a):
    import numpy as np

    u = a.astype(np.float32).view(np.uint32).copy()
    u += ((u >> 16) & 1) + 0x7FFF  # round-to-nearest-even
    return (u >> 16).astype(np.uint16)


def read_tensor(f, t, data_start):
    """Return float32 numpy array in C-order (reversed GGUF dims)."""
    import numpy as np

    n = math.prod(t["dims"])
    f.seek(data_start + t["offset"])
    if t["type_id"] == 30:
        a = bf16_to_f32(np.frombuffer(f.read(n * 2), dtype=np.uint16))
    elif t["type_id"] == 1:
        a = np.frombuffer(f.read(n * 2), dtype=np.float16).astype(np.float32)
    elif t["type_id"] == 0:
        a = np.frombuffer(f.read(n * 4), dtype=np.float32).copy()
    else:
        raise SystemExit(f"unsupported type_id {t['type_id']} for {t['name']}")
    return a.reshape(tuple(reversed(t["dims"])))


def write_tensor(f, t, data_start, arr):
    import numpy as np

    flat = arr.reshape(-1)
    if t["type_id"] == 30:
        raw = f32_to_bf16(flat).tobytes()
    elif t["type_id"] == 0:
        raw = flat.astype(np.float32).tobytes()
    else:
        raise SystemExit(f"unsupported type_id {t['type_id']} for {t['name']}")
    f.seek(data_start + t["offset"])
    f.write(raw)


def load_imatrix_activations(path):
    """Per-tensor activation RMS from an imatrix GGUF: sqrt(mean(in_sum2)/count).
    Returns {tensor_name: act_rms} for entries with count>0 and mean(in_sum2)>0."""
    import numpy as np

    tensors, data_start = parse_gguf(path)
    by_name = {t["name"]: t for t in tensors}
    act_rms = {}
    with open(path, "rb") as f:
        for name, t in by_name.items():
            if not name.endswith(".in_sum2"):
                continue
            base = name[: -len(".in_sum2")]
            ct = by_name.get(base + ".counts")
            if ct is None:
                continue
            n = 1
            for d in t["dims"]:
                n *= d
            f.seek(data_start + ct["offset"])
            count = (
                float(np.frombuffer(f.read(4), dtype=np.float32)[0])
                if ct["type_id"] == 0
                else 0.0
            )
            if count <= 0:
                continue
            f.seek(data_start + t["offset"])
            vals = np.frombuffer(f.read(n * 4), dtype=np.float32).astype(np.float64)
            mean_sq = float(np.mean(vals)) if vals.size else 0.0
            if mean_sq <= 0:
                continue
            act_rms[base] = math.sqrt(mean_sq / count)
    return act_rms
