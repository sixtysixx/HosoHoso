"""STQ-Trellis codebooks (PAIR1, SPEC1, STD1) in numpy: the reference the converter decodes with and the engine's
kernels are checked against.

A routed expert of an STQ pack is an EXL3 bank (Hadamard-128 on both sides, fp16 suh / svh, 16 x 16 tail-biting
trellis tiles) whose codebook is a named table:

  pair1   two weights from one codeword: weight 2j and 2j+1 both read the 16-bit window that ends at weight 2j+1's
          last bit.  product = cw * mult (uint32 wrap); w0 = halfSumScaled(product & mask0), w1 =
          halfSumScaled(rotl(product, rot) & mask1).  Window 16 only.
  spec1   one weight per codeword: halfSumScaled((cw * mult) & mask), per-rate rows, window 15 or 16.
  std1    the same with one pair at every rate.

halfSumScaled(h) is f16(f16(lo) + f16(hi)) then * 4096 and one more f16 rounding, the halves read little-endian.

A PAIR1 tile is 2 n bytes (16 n bits) of 256 steps of n / 16 bits; the pack stores an expert's tiles pair-major,
[OT/2][IT][2][n], so an output tile pair's whole K range is one run.  The tables are Sushi's
(engine/src/exl3/codebook_tables.zig, MIT), pinned by the digests the packs name.
"""

from __future__ import annotations

import hashlib

import numpy as np

HAD = 128
SCALE = 4096.0
TILE_VALUES = 256
PAIR_N_LO, PAIR_N_HI = 24, 64

# PAIR1_ROWS, verbatim from Sushi's engine/src/exl3/expert_exl3.zig: (mult, rot, mask0, mask1) per even n = 24 .. 64
PAIR_ROWS = (
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # 24
    (0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # 26
    (0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # 28
    (0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),  # 30
    (0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # 32
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # 34
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # 36
    (0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # 38
    (0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # 40
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 42
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 44
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 46
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 48
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 50
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 52
    (0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # 54
    (0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # 56
    (0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # 58
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # 60
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # 62
    (0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # 64
)

# spec1-w15 / spec1-w16, n = 16 .. 128, one (mult, mask) per even n (Sushi's w15Pairs / w16Pairs)
_SPEC1_W15 = (
    (0x84D1CF89, 0x8FE08947),
    (0x84C1CF49, 0x8FE48A47),
    (0x84D1CFE9, 0x8FE08A47),
    (0x84D1CFC9, 0x8FF08B67),
    (0x84C1CF49, 0x8FE08B47),
    (0x84C1CF99, 0x8FA08B66),
    (0x862C1D37, 0x8FF28C50),
    (0x84641FB7, 0x8FA08C40),
    (0x846C1FA7, 0x8FE08C80),
    (0x844C1FD7, 0x8FFE8C98),
    (0x846C1FA7, 0x8FFE8D10),
    (0x845C1F77, 0x8FFA8E10),
    (0x843C1FA7, 0x8FFE8E40),
    (0x843C1FA7, 0x8FFE8E40),
    (0x842C1FC7, 0x8FFF8F00),
    (0x843C1FB7, 0x8FFE8F10),
    (0x84181FB5, 0x8FE08F80),
    (0x84081F75, 0x8FFA8F72),
    (0x84081F75, 0x8FD68FD0),
    (0x84241F27, 0x8FFC8FC0),
    (0x84081F73, 0x8FE08F80),
    (0x84081F75, 0x8FBE8FF0),
    (0x3FED4CEF, 0x8FE08FE0),
    (0x3FED4CEF, 0x8FC18FF2),
    (0x3FED4CEF, 0x8FF08FF0),
    (0x3FED4CEF, 0x8FE28FF0),
    (0x3FED4CEF, 0x8FE08FE0),
    (0x80081B7B, 0x8FF08FC8),
    (0x80081B7B, 0x8FF48FC0),
    (0x400036CB, 0x8F448FFF),
    (0x400036CB, 0x8FE48FFF),
    (0x400036CB, 0x8F448FF9),
    (0x8000387B, 0x8FE08FF7),
    (0x8000387B, 0x8FC08FEE),
    (0x80003779, 0x8FE88FFE),
    (0x80003779, 0x8FC88FFC),
    (0x80003779, 0x8FCA8FFC),
    (0x80003779, 0x8FCC8FFE),
    (0x80003879, 0x8FFC8FEF),
    (0x50003851, 0x8FF98FFF),
    (0xD0003751, 0x8FF98FFF),
    (0x50003851, 0x8FF98FF6),
    (0xD0003931, 0x8FF98FFF),
    (0xD0003931, 0x8FF98FFA),
    (0xD0003931, 0x8FF48FFA),
    (0x300031B1, 0x8FFB8FFC),
    (0x300031B1, 0x8FFA8FFE),
    (0x300031B1, 0x8FFB8FFC),
    (0xC00031F1, 0x8FFE8FFA),
    (0x400031F1, 0x8FFE8FFE),
    (0x400031F1, 0x8FFE8FFE),
    (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FFC8FFC),
    (0x40003931, 0x8FF88FFE),
    (0x40003931, 0x8FF88FFC),
    (0x80003811, 0x8FFC8FFC),
    (0x80003811, 0x8FFC8FFC),
)
_SPEC1_W16 = (
    (0x84851707, 0x8FFE8AD0),
    (0x7B7F1635, 0x8FFE8BD0),
    (0x79A0E3C5, 0x8FFE8AC0),
    (0x899D2319, 0x8FFE8BD8),
    (0x862D1C19, 0x8FEE8C30),
    (0x862D1D37, 0x8FEE8C30),
    (0x862D1D37, 0x8FFE8C10),
    (0x842F1F37, 0x8FFC8D10),
    (0x840F1F67, 0x8FFC8D10),
    (0x844F1F77, 0x8FFE8D40),
    (0x840D1F37, 0x8FFE8E10),
    (0x84091F33, 0x8FE88E00),
    (0x844D1F77, 0x8FE08E00),
    (0x843C1FA7, 0x8FFE8E40),
    (0x844C1F7F, 0x8FFC8F02),
    (0x841C1FB9, 0x8FE88F04),
    (0x842C1FC7, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FFE8FC1),
    (0x83FC1FA3, 0x8FFE8FD0),
    (0x83FC1FA3, 0x8FEE8FC0),
    (0x84061F77, 0x8FD08F80),
    (0x84081F6F, 0x8FFE8FC0),
    (0x84081F25, 0x8FFE8FE0),
    (0x83F81F6F, 0x8FF48FC0),
    (0x83F81F6F, 0x8FF68FE0),
    (0x83F81F6F, 0x8FEE8FE0),
    (0x7E2BEFF9, 0x8FE18FE6),
    (0x84081F91, 0x8FFE8FD4),
    (0x80081E93, 0x8FEA8FF0),
    (0x84081FB7, 0x8FF28FFD),
    (0x84069F27, 0x8FE48FD0),
    (0x80040719, 0x8FF08FF8),
    (0xD0001BCF, 0x8FFA8FFC),
    (0xD0001BCF, 0x8FF68FFC),
    (0xB0001BEF, 0x8FDE8FF6),
    (0x80001B61, 0x8FFE8FFD),
    (0x80001B9F, 0x8FFE8FF0),
    (0x80001BCF, 0x8FDE8FFC),
    (0x8000189F, 0x8FEE8FE0),
    (0xC0001B27, 0x8FF88FF4),
    (0xD0001A91, 0x8FFE8FF0),
    (0xB0001BEF, 0x8FFE8FE4),
    (0xD0001871, 0x8FDC8FF8),
    (0xD0001871, 0x8FFE8FF8),
    (0xD0001871, 0x8FFC8FFF),
    (0xD0001871, 0x8FFC8FFF),
    (0xB00018EF, 0x8FF48FFC),
    (0x30001867, 0x8FFE8FFE),
    (0xB00018EF, 0x8FFA8FF8),
    (0xB00018EF, 0x8FFE8FF8),
    (0xB00018EF, 0x8FFE8FF9),
    (0xB00018EF, 0x8FFC8FF8),
    (0xB00018EF, 0x8FFE8FF8),
    (0x40001809, 0x8FFE8FFC),
    (0xB00018BF, 0x8FFE8FFC),
    (0x80001871, 0x8FFC8FFA),
)
STD1_PAIR = (0x840C1F37, 0x8FFE8FD0)

# table name -> (codebook, window, first n, rows, digest)
TABLES = {
    "pair1-w16-v1": ("pair1", 16, PAIR_N_LO, PAIR_ROWS, "c089b4eb"),
    "spec1-w15": ("spec1", 15, 16, _SPEC1_W15, "37f72431"),
    "spec1-w16": ("spec1", 16, 16, _SPEC1_W16, "a8acacfc"),
    "std1": ("std1", 15, PAIR_N_LO, (STD1_PAIR,) * len(PAIR_ROWS), "c5dba171"),
}


class StqError(Exception):
    pass


def table(name: str):
    """(codebook, window, first n, rows, digest) of a shipped table."""
    try:
        return TABLES[name]
    except KeyError:
        raise StqError(
            f"codebook table {name!r} is not one this converter holds ({', '.join(sorted(TABLES))})"
        ) from None


def digest_of(codebook: str, n_lo: int, rows) -> str:
    """The digest a pack stamps: sha256 over one text line per row, `<n>,<constants as 8 hex digits>`."""
    text = "".join(
        "%d,%s\n" % (n_lo + 2 * i, ",".join("%08x" % c for c in r))
        for i, r in enumerate(rows)
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:8]


def half_sum_scaled(h: np.ndarray) -> np.ndarray:
    """halfSumScaled of uint32 words, as fp16 bits (uint16): f16(f16(lo) + f16(hi)) then * 4096, one rounding each."""
    h = np.ascontiguousarray(h, dtype=np.uint32)
    lo = (h & np.uint32(0xFFFF)).astype("<u2").view("<f2").astype(np.float32)
    hi = (h >> np.uint32(16)).astype("<u2").view("<f2").astype(np.float32)
    s = (lo + hi).astype(np.float16).astype(np.float32) * np.float32(SCALE)
    return s.astype(np.float16).view("<u2")


def pair_decode(cw: np.ndarray, n: int) -> np.ndarray:
    """The two fp16 bits of every PAIR1 codeword of rate n, uint16 [..., 2] (w0, w1)."""
    mult, rot, mask0, mask1 = PAIR_ROWS[(n - PAIR_N_LO) // 2]
    product = (np.ascontiguousarray(cw, dtype=np.uint32) * np.uint32(mult)).astype(
        np.uint32
    )
    rotl = ((product << np.uint32(rot)) | (product >> np.uint32(32 - rot))).astype(
        np.uint32
    )
    return np.stack(
        [
            half_sum_scaled(product & np.uint32(mask0)),
            half_sum_scaled(rotl & np.uint32(mask1)),
        ],
        axis=-1,
    )


def spec1_decode(cw: np.ndarray, n: int, window: int) -> np.ndarray:
    """The fp16 bits of every SPEC1 codeword of rate n at `window` (a codeword is masked to the window)."""
    name = "spec1-w15" if window == 15 else "spec1-w16"
    _, _, n_lo, rows, _ = table(name)
    mult, mask = rows[(n - n_lo) // 2]
    cw = np.ascontiguousarray(cw, dtype=np.uint32) & np.uint32((1 << window) - 1)
    return half_sum_scaled((cw * np.uint32(mult)) & np.uint32(mask))


def step_ends(n: int) -> np.ndarray:
    """The bit just past step t's last bit in a PAIR1 tile: ((t + 1) n) >> 4."""
    return ((np.arange(TILE_VALUES, dtype=np.int64) + 1) * n) >> 4


def tile_codewords(tiles: np.ndarray, n: int) -> np.ndarray:
    """uint16 [T, n] PAIR1 tiles -> the 16-bit codeword of every pair, uint16 [T, 128]: pair j's window ends at
    bit ((2j + 2) n) >> 4, read most significant bit first from little-endian uint32 words, tail-biting."""
    tiles = np.ascontiguousarray(tiles, dtype="<u2")
    if tiles.shape[-1] != n:
        raise StqError(f"a PAIR1 tile of {tiles.shape[-1]} uint16 is not rate {n}")
    w = tiles.reshape(-1, n).view("<u4").astype(np.uint64)
    nw = w.shape[1]
    e = ((2 * np.arange(TILE_VALUES // 2, dtype=np.int64) + 2) * n) >> 4
    hi = (e - 1) // 32
    lo = (hi - 1) % nw
    v = (w[:, lo] << np.uint64(32)) | w[:, hi]
    sh = ((hi + 1) * 32 - e).astype(np.uint64)
    return ((v >> sh[None, :]) & np.uint64(0xFFFF)).astype(np.uint16)


def tensor_core_perm() -> np.ndarray:
    """Sushi's tensorCorePerm: the tile element of each weight (row * 16 + column), from the MMA fragment order."""
    p = np.empty(TILE_VALUES, np.int64)
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        for j, (r, c) in enumerate(
            (
                (r0, c0),
                (r0 + 1, c0),
                (r0 + 8, c0),
                (r0 + 9, c0),
                (r0, c0 + 8),
                (r0 + 1, c0 + 8),
                (r0 + 8, c0 + 8),
                (r0 + 9, c0 + 8),
            )
        ):
            p[t * 8 + j] = r * 16 + c
    return p


def tile_weights(tiles: np.ndarray, n: int) -> np.ndarray:
    """The 256 weights of every PAIR1 tile, fp16 bits uint16 [T, 256] in tile order (row * 16 + column)."""
    cw = tile_codewords(tiles, n)
    w = pair_decode(cw, n)  # [T, 128, 2]
    out = np.empty((cw.shape[0], TILE_VALUES), np.uint16)
    perm = tensor_core_perm()
    out[:, perm[0::2]] = w[:, :, 0]
    out[:, perm[1::2]] = w[:, :, 1]
    return out


def pair_major_to_pack(tiles: np.ndarray, it: int, ot: int, n: int) -> np.ndarray:
    """An expert's pair-major tiles [OT/2][IT][2][n] back to the pack order [IT][OT][n] (Sushi's tileMajorInverse)."""
    src = np.ascontiguousarray(tiles).reshape(ot // 2, it, 2, n)
    dst = np.empty((it, ot, n), dtype=src.dtype)
    for pair in range(ot // 2):
        for tk in range(it):
            for o in range(2):
                dst[tk, pair * 2 + o] = src[pair, tk, o]
    return dst


def weight(
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    n: int,
    codebook: str = "pair1",
    window: int = 16,
) -> np.ndarray:
    """W = diag(suh) Hk inner Hn diag(svh), float64 [k, n], of a trellis [k/16, n/16, words] (pack order)."""
    from exl3 import hadamard

    kt, nt, words = trellis.shape
    if words != n:
        raise StqError(f"a trellis tile of {words} uint16 is not rate {n}")
    if codebook == "pair1":
        inner = (
            tile_weights(trellis.reshape(-1, words), n).view("<f2").astype(np.float64)
        )
    elif codebook in ("spec1", "std1"):
        raise StqError(f"{codebook} dense banks are not read here")
    else:
        raise StqError(f"codebook {codebook!r}")
    k, m = kt * 16, nt * 16
    inner = inner.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(k, m)
    if suh.shape != (k,) or svh.shape != (m,) or k % HAD or m % HAD:
        raise StqError(
            f"a matrix of {k} x {m} with vectors {suh.shape} and {svh.shape}"
        )
    h = hadamard()
    w = (h @ inner.reshape(k // HAD, HAD, m)).reshape(k, m)
    w *= suh.astype(np.float64)[:, None]
    w = (w.reshape(k, m // HAD, HAD) @ h).reshape(k, m)
    w *= svh.astype(np.float64)[None, :]
    return w
