"""Streaming GGUF v3 reader, writer, and reference quantizers.

The reader memory-maps the source file.  The writer streams raw tensors from their
source file in chunks and calls a producer for generated tensors one tensor at a time,
so a full model is never materialised in RAM.

Supported reference quantization types: F32, F16, BF16, Q8_0, Q4_0 and Q2_0.
Other GGUF types are copied as raw bytes when they are not FFN projections.
"""

from __future__ import annotations

import dataclasses
import mmap
import pathlib
import struct
import typing as t

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_VERSION = 3

TYPE_IDS: dict[str, int] = {
    "F32": 0,
    "F16": 1,
    "Q4_0": 2,
    "Q4_1": 3,
    "Q5_0": 6,
    "Q5_1": 7,
    "Q8_0": 8,
    "Q8_1": 9,
    "Q2_K": 10,
    "Q3_K": 11,
    "Q4_K": 12,
    "Q5_K": 13,
    "Q6_K": 14,
    "Q8_K": 15,
    "IQ2_XXS": 16,
    "IQ2_XS": 17,
    "IQ3_XXS": 18,
    "IQ1_S": 19,
    "IQ4_NL": 20,
    "IQ3_S": 21,
    "IQ2_S": 22,
    "IQ4_XS": 23,
    "I8": 24,
    "I16": 25,
    "I32": 26,
    "I64": 27,
    "F64": 28,
    "IQ1_M": 29,
    "BF16": 30,
    "TQ1_0": 34,
    "TQ2_0": 35,
    "MXFP4": 39,
    "NVFP4": 40,
    "Q2_0": 42,
    "F8_E4M3": 44,
    "NVFP4_PLANES": 45,
    "MXFP8": 46,
}
TYPE_NAMES: dict[int, str] = {v: k for k, v in TYPE_IDS.items()}

# (elements per block, bytes per block) for size validation.
BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "F64": (1, 8),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110),
    "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56),
    "TQ1_0": (256, 54),
    "TQ2_0": (256, 66),
    "MXFP4": (32, 17),
    "NVFP4": (64, 36),
    "NVFP4_PLANES": (64, 36),
    "MXFP8": (128, 132),
    "Q2_0": (64, 18),
    "F8_E4M3": (1, 1),
}

META_TYPE_IDS: dict[str, int] = {
    "u8": 0,
    "i8": 1,
    "u16": 2,
    "i16": 3,
    "u32": 4,
    "i32": 5,
    "f32": 6,
    "bool": 7,
    "string": 8,
    "array": 9,
    "u64": 10,
    "i64": 11,
    "f64": 12,
}
META_TYPE_NAMES: dict[int, str] = {v: k for k, v in META_TYPE_IDS.items()}
_SCALAR_FORMATS: dict[str, str] = {
    "u8": "<B",
    "i8": "<b",
    "u16": "<H",
    "i16": "<h",
    "u32": "<I",
    "i32": "<i",
    "f32": "<f",
    "bool": "<?",
    "u64": "<Q",
    "i64": "<q",
    "f64": "<d",
}


class GGUFError(RuntimeError):
    """Base error for malformed or unsupported GGUF data."""


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def tensor_nbytes(shape: t.Sequence[int], type_name: str) -> int:
    if type_name not in BLOCK_GEOMETRY:
        raise GGUFError(f"unknown ggml type {type_name!r}")
    if not shape or any(int(d) <= 0 for d in shape):
        raise GGUFError(f"invalid tensor shape {list(shape)}")
    elements = 1
    for d in shape:
        elements *= int(d)
    block_elems, block_bytes = BLOCK_GEOMETRY[type_name]
    if elements % block_elems:
        raise GGUFError(
            f"{type_name} needs a multiple of {block_elems} elements, shape {list(shape)} has {elements}"
        )
    return elements // block_elems * block_bytes


@dataclasses.dataclass
class TensorInfo:
    name: str
    shape: list[int]  # GGUF order: dim 0 is contiguous in the file
    type_id: int
    offset: int  # relative to the data section
    nbytes: int = 0

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type_id, f"type{self.type_id}")

    @property
    def elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def numpy_shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.shape))


class GGUFReader:
    """Memory-mapped GGUF v3 reader.  Metadata types are preserved on copy."""

    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        if not self.path.is_file():
            raise GGUFError(f"GGUF not found: {self.path}")
        self._fh = self.path.open("rb")
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._fh.close()
            raise
        self.version = 0
        self.alignment = 32
        self.metadata: dict[str, t.Any] = {}
        self.meta_types: dict[str, str] = {}
        self.tensor_infos: list[TensorInfo] = []
        self.data_start = 0
        self._parse()

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fh = getattr(self, "_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
            self._fh = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------- parse
    def _read_exact(self, n: int) -> bytes:
        data = self._fh.read(n)
        if len(data) != n:
            raise GGUFError(f"{self.path}: truncated GGUF header")
        return data

    def _read_u32(self) -> int:
        return struct.unpack("<I", self._read_exact(4))[0]

    def _read_u64(self) -> int:
        return struct.unpack("<Q", self._read_exact(8))[0]

    def _read_string(self) -> str:
        n = self._read_u64()
        if n > 1 << 31:
            raise GGUFError(f"{self.path}: string length {n} is too large")
        return self._read_exact(n).decode("utf-8", "replace")

    def _read_value(self, type_id: int) -> tuple[t.Any, str]:
        if type_id not in META_TYPE_NAMES:
            raise GGUFError(f"{self.path}: unknown GGUF metadata type id {type_id}")
        name = META_TYPE_NAMES[type_id]
        if name == "string":
            return self._read_string(), "string"
        if name == "array":
            elem_id = self._read_u32()
            count = self._read_u64()
            if count > 1 << 32:
                raise GGUFError(f"{self.path}: array count {count} is too large")
            if elem_id not in META_TYPE_NAMES:
                raise GGUFError(f"{self.path}: unknown array element type {elem_id}")
            ename = META_TYPE_NAMES[elem_id]
            if ename == "array":
                vals = [self._read_value(elem_id)[0] for _ in range(count)]
            elif ename == "string":
                vals = [self._read_string() for _ in range(count)]
            else:
                fmt = _SCALAR_FORMATS[ename]
                size = struct.calcsize(fmt)
                raw = self._read_exact(size * count)
                vals = list(struct.unpack(f"<{count}{fmt[1:]}", raw)) if count else []
            return vals, f"array:{ename}"
        fmt = _SCALAR_FORMATS[name]
        size = struct.calcsize(fmt)
        raw = self._read_exact(size)
        return struct.unpack(fmt, raw)[0], name

    def _parse(self) -> None:
        magic = self._read_u32()
        if magic != GGUF_MAGIC:
            raise GGUFError(f"{self.path}: not a GGUF file (magic {magic:#x})")
        self.version = self._read_u32()
        if self.version != GGUF_VERSION:
            raise GGUFError(
                f"{self.path}: GGUF v{self.version} is not supported, expected v3"
            )
        n_tensors = self._read_u64()
        n_kv = self._read_u64()
        for _ in range(n_kv):
            key = self._read_string()
            (type_id,) = struct.unpack("<I", self._read_exact(4))
            value, type_str = self._read_value(type_id)
            self.metadata[key] = value
            self.meta_types[key] = type_str
        alignment = self.metadata.get("general.alignment", 32)
        self.alignment = (
            int(alignment) if isinstance(alignment, (int, float)) and alignment else 32
        )
        if self.alignment <= 0:
            raise GGUFError(f"{self.path}: invalid alignment {self.alignment}")
        for _ in range(n_tensors):
            name = self._read_string()
            n_dims = self._read_u32()
            if n_dims == 0 or n_dims > 8:
                raise GGUFError(
                    f"{self.path}: tensor {name!r} has invalid dimension count {n_dims}"
                )
            dims = list(struct.unpack(f"<{n_dims}Q", self._read_exact(8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", self._read_exact(12))
            type_name = TYPE_NAMES.get(type_id)
            nbytes = 0
            if type_name is not None and type_name in BLOCK_GEOMETRY:
                nbytes = tensor_nbytes(dims, type_name)
            self.tensor_infos.append(
                TensorInfo(
                    name, [int(d) for d in dims], int(type_id), int(offset), nbytes
                )
            )
        pos = self._fh.tell()
        self.data_start = align_up(pos, self.alignment)
        # Validate tensor extents.
        last_end = 0
        for ti in self.tensor_infos:
            if ti.type_name not in BLOCK_GEOMETRY:
                # Unknown types cannot be checked; keep offset but do not claim a size.
                continue
            if ti.offset % self.alignment:
                # Many official GGUFs align offsets; some small hand-written files do not.
                pass
            end = ti.offset + ti.nbytes
            if end > self._mm.__len__() - self.data_start:
                raise GGUFError(
                    f"{self.path}: tensor {ti.name!r} extends past the end of the file"
                )
            last_end = max(last_end, end)
        self.by_name: dict[str, TensorInfo] = {t.name: t for t in self.tensor_infos}
        if len(self.by_name) != len(self.tensor_infos):
            raise GGUFError(f"{self.path}: duplicate tensor names")

    # ---------------------------------------------------------------- access
    def __contains__(self, name: str) -> bool:
        return name in self.by_name

    def tensor(self, name: str) -> TensorInfo:
        try:
            return self.by_name[name]
        except KeyError:
            raise GGUFError(f"{self.path}: missing tensor {name!r}") from None

    def raw_abs_offset(self, name: str) -> int:
        return self.data_start + self.tensor(name).offset

    def raw_bytes(self, name: str) -> bytes:
        ti = self.tensor(name)
        start = self.data_start + ti.offset
        return bytes(self._mm[start : start + ti.nbytes])

    def raw_array(self, name: str) -> np.ndarray:
        """Zero-copy uint8 view of a tensor's raw bytes."""
        ti = self.tensor(name)
        start = self.data_start + ti.offset
        return np.frombuffer(self._mm, dtype=np.uint8, count=ti.nbytes, offset=start)

    def dequantize(self, name: str) -> np.ndarray:
        ti = self.tensor(name)
        if ti.type_name not in ("F32", "F16", "BF16", "Q8_0", "Q4_0", "Q2_0"):
            raise GGUFError(
                f"{name}: reading {ti.type_name} as float is not supported; use a float or reference-quant source"
            )
        raw = self.raw_array(name)
        return decode_tensor(raw, ti.shape, ti.type_name)

    def read_matrix_f32(self, name: str) -> np.ndarray:
        """Read a 2-D weight matrix as float32 in logical (rows, in_features) order."""
        ti = self.tensor(name)
        if len(ti.shape) != 2:
            raise GGUFError(f"{name}: expected a 2-D matrix, got shape {ti.shape}")
        arr = self.dequantize(name)
        return np.ascontiguousarray(
            arr.reshape(int(ti.shape[1]), int(ti.shape[0])), dtype=np.float32
        )

    def metadata_typed(self) -> tuple[dict[str, t.Any], dict[str, str]]:
        return dict(self.metadata), dict(self.meta_types)


# -------------------------------------------------------------------- quantizers
def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    # round to nearest even
    lsb = (u >> 16) & np.uint32(1)
    bias = np.uint32(0x7FFF) + lsb
    return ((u + bias) >> 16).astype(np.uint16)


def quantize_f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def quantize_f16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr.astype(np.float16), dtype="<f2").tobytes()


def quantize_bf16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(_f32_to_bf16(arr), dtype="<u2").tobytes()


def quantize_q8_0_bytes(arr: np.ndarray) -> bytes:
    a = np.asarray(arr, dtype=np.float32)
    if a.shape[-1] % 32:
        raise GGUFError(
            f"Q8_0 needs rows of a multiple of 32 values, got {a.shape[-1]}"
        )
    blocks = a.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / np.float32(127.0)
    inv = np.zeros_like(d)
    np.divide(np.float32(1.0), d, out=inv, where=d != 0)
    q = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d.astype("<f2")).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q4_0_bytes(arr: np.ndarray) -> bytes:
    a = np.asarray(arr, dtype=np.float32)
    if a.shape[-1] % 32:
        raise GGUFError(
            f"Q4_0 needs rows of a multiple of 32 values, got {a.shape[-1]}"
        )
    blocks = a.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax / np.float32(7.0)
    inv = np.zeros_like(d)
    np.divide(np.float32(1.0), d, out=inv, where=d != 0)
    q = np.clip(np.rint(blocks * inv[:, None]) + 8, 0, 15).astype(np.uint8)
    packed = (q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d.astype("<f2")).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def quantize_q2_0_bytes(arr: np.ndarray) -> bytes:
    a = np.asarray(arr, dtype=np.float32)
    if a.shape[-1] % 64:
        raise GGUFError(
            f"Q2_0 needs rows of a multiple of 64 values, got {a.shape[-1]}"
        )
    blocks = a.reshape(-1, 64)
    amax = np.max(np.abs(blocks), axis=1)
    d = amax.astype(np.float32)
    inv = np.zeros_like(d)
    np.divide(np.float32(1.0), d, out=inv, where=d != 0)
    code = np.clip(np.rint(blocks * inv[:, None]).astype(np.int32) + 1, 0, 3).astype(
        np.uint8
    )
    packed = np.zeros((blocks.shape[0], 16), dtype=np.uint8)
    for j in range(64):
        packed[:, j // 4] |= (code[:, j] << ((j % 4) * 2)).astype(np.uint8)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d.astype("<f2")).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def encode_tensor(arr: np.ndarray, type_name: str) -> bytes:
    """Encode a logical numpy array (last axis is GGUF dim 0) to raw GGUF bytes."""
    if type_name == "F32":
        return quantize_f32_bytes(arr)
    if type_name == "F16":
        return quantize_f16_bytes(arr)
    if type_name == "BF16":
        return quantize_bf16_bytes(arr)
    if type_name == "Q8_0":
        return quantize_q8_0_bytes(arr)
    if type_name == "Q4_0":
        return quantize_q4_0_bytes(arr)
    if type_name == "Q2_0":
        return quantize_q2_0_bytes(arr)
    raise GGUFError(f"encoding {type_name} is not supported")


def decode_tensor(
    raw: np.ndarray, shape: t.Sequence[int], type_name: str
) -> np.ndarray:
    """Decode raw GGUF bytes to a logical numpy array (reversed GGUF shape)."""
    raw_u8 = np.asarray(raw, dtype=np.uint8)
    elements = 1
    for d in shape:
        elements *= int(d)
    logical_shape = tuple(reversed([int(d) for d in shape]))
    if type_name == "F32":
        out = raw_u8.view("<f4")
    elif type_name == "F16":
        out = raw_u8.view("<f2").astype(np.float32)
    elif type_name == "BF16":
        out = _bf16_to_f32(raw_u8.view("<u2"))
    elif type_name == "Q8_0":
        blocks = raw_u8.reshape(-1, 34)
        d = blocks[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
        q = blocks[:, 2:].view(np.int8).astype(np.float32)
        out = q * d[:, None]
    elif type_name == "Q4_0":
        blocks = raw_u8.reshape(-1, 18)
        d = blocks[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
        packed = blocks[:, 2:]
        lo = (packed & 0x0F).astype(np.float32) - 8.0
        hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        q = np.concatenate([lo, hi], axis=1)
        out = q * d[:, None]
    elif type_name == "Q2_0":
        blocks = raw_u8.reshape(-1, 18)
        d = blocks[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
        packed = blocks[:, 2:]
        q = np.empty((blocks.shape[0], 64), dtype=np.float32)
        for j in range(64):
            q[:, j] = ((packed[:, j // 4] >> ((j % 4) * 2)) & 0x03).astype(
                np.float32
            ) - 1.0
        out = q * d[:, None]
    else:
        raise GGUFError(f"decoding {type_name} is not supported")
    out = np.ascontiguousarray(out.reshape(-1), dtype=np.float32)
    if out.size != elements:
        raise GGUFError(f"{type_name}: expected {elements} values, got {out.size}")
    return out.reshape(logical_shape)


# -------------------------------------------------------------------- writer
@dataclasses.dataclass
class _WriterTensor:
    name: str
    shape: list[int]
    type_name: str
    nbytes: int
    source_path: pathlib.Path | None = None
    source_offset: int = 0
    producer: t.Callable[[], bytes] | None = None
    data: bytes | None = None


class GGUFWriter:
    """Streaming GGUF v3 writer.

    Add tensors with add_raw_tensor (streamed from a source file) or add_tensor
    (bytes or a callable producing bytes when the data section is written).
    """

    def __init__(self, alignment: int = 32):
        if alignment <= 0:
            raise GGUFError("alignment must be positive")
        self.alignment = int(alignment)
        self.metadata: dict[str, t.Any] = {}
        self.meta_types: dict[str, str] = {}
        self.tensors: list[_WriterTensor] = []

    # ---------------------------------------------------------------- metadata
    def set_meta(self, key: str, value: t.Any, type_str: str | None = None) -> None:
        if type_str is None:
            type_str, value = _infer_meta(value)
        if type_str not in META_TYPE_IDS:
            if type_str.startswith("array:"):
                elem = type_str.split(":", 1)[1]
                if (
                    elem not in META_TYPE_IDS
                    or elem in ("array", "string")
                    and elem == "array"
                ):
                    raise GGUFError(f"unsupported metadata type {type_str!r} for {key}")
                if elem not in ("string",) and elem not in _SCALAR_FORMATS:
                    raise GGUFError(f"unsupported metadata type {type_str!r} for {key}")
            else:
                raise GGUFError(f"unsupported metadata type {type_str!r} for {key}")
        self.metadata[key] = value
        self.meta_types[key] = type_str

    def copy_metadata(
        self,
        metadata: dict[str, t.Any],
        meta_types: dict[str, str],
        overrides: dict[str, tuple[t.Any, str]] | None = None,
    ) -> None:
        for key, value in metadata.items():
            if key == "general.alignment":
                continue
            self.metadata[key] = value
            self.meta_types[key] = meta_types.get(key, _infer_meta(value)[0])
        if overrides:
            for key, (value, type_str) in overrides.items():
                self.set_meta(key, value, type_str)

    # ---------------------------------------------------------------- tensors
    def add_raw_tensor(
        self,
        name: str,
        shape: t.Sequence[int],
        type_name: str,
        source_path: str | pathlib.Path,
        source_offset: int,
    ) -> None:
        self._check_tensor_name(name)
        nbytes = tensor_nbytes(shape, type_name)
        self.tensors.append(
            _WriterTensor(
                name,
                [int(d) for d in shape],
                type_name,
                nbytes,
                source_path=pathlib.Path(source_path),
                source_offset=int(source_offset),
            )
        )

    def add_tensor(
        self,
        name: str,
        shape: t.Sequence[int],
        type_name: str,
        data: bytes | t.Callable[[], bytes] | None = None,
    ) -> None:
        self._check_tensor_name(name)
        nbytes = tensor_nbytes(shape, type_name)
        if callable(data):
            producer = data
            raw = None
        elif data is None:
            producer = None
            raw = None
        else:
            raw = bytes(data)
            producer = None
            if len(raw) != nbytes:
                raise GGUFError(
                    f"{name}: producer returned {len(raw)} bytes, expected {nbytes}"
                )
        self.tensors.append(
            _WriterTensor(
                name,
                [int(d) for d in shape],
                type_name,
                nbytes,
                producer=producer,
                data=raw,
            )
        )

    def _check_tensor_name(self, name: str) -> None:
        if not name:
            raise GGUFError("tensor name must not be empty")
        if any(t.name == name for t in self.tensors):
            raise GGUFError(f"duplicate tensor {name!r}")

    # ---------------------------------------------------------------- serialise
    def _kv_bytes(self) -> bytes:
        out = bytearray()
        for key, value in self.metadata.items():
            type_str = self.meta_types.get(key, _infer_meta(value)[0])
            kb = key.encode("utf-8")
            out += struct.pack("<Q", len(kb)) + kb
            if type_str.startswith("array:"):
                elem = type_str.split(":", 1)[1]
                out += struct.pack("<I", META_TYPE_IDS["array"])
                out += struct.pack("<I", META_TYPE_IDS[elem])
                out += struct.pack("<Q", len(value))
                if elem == "string":
                    for v in value:
                        vb = str(v).encode("utf-8")
                        out += struct.pack("<Q", len(vb)) + vb
                else:
                    fmt = _SCALAR_FORMATS[elem]
                    for v in value:
                        out += struct.pack(fmt, v)
            else:
                out += struct.pack("<I", META_TYPE_IDS[type_str])
                if type_str == "string":
                    vb = str(value).encode("utf-8")
                    out += struct.pack("<Q", len(vb)) + vb
                else:
                    out += struct.pack(_SCALAR_FORMATS[type_str], value)
        return bytes(out)

    def _header_bytes(self) -> bytes:
        out = bytearray()
        out += struct.pack(
            "<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self.tensors), len(self.metadata)
        )
        out += self._kv_bytes()
        offset = 0
        for tensor in self.tensors:
            nb = tensor.name.encode("utf-8")
            out += struct.pack("<Q", len(nb)) + nb
            out += struct.pack("<I", len(tensor.shape))
            out += struct.pack(f"<{len(tensor.shape)}Q", *tensor.shape)
            out += struct.pack("<I", TYPE_IDS[tensor.type_name])
            out += struct.pack("<Q", offset)
            offset = align_up(offset + tensor.nbytes, self.alignment)
        return bytes(out)

    def data_offsets(self) -> list[int]:
        offsets: list[int] = []
        offset = 0
        for tensor in self.tensors:
            offsets.append(offset)
            offset = align_up(offset + tensor.nbytes, self.alignment)
        return offsets

    def estimate_size(self) -> int:
        header = self._header_bytes()
        data_start = align_up(len(header), self.alignment)
        data_size = 0
        for tensor in self.tensors:
            data_size = align_up(data_size + tensor.nbytes, self.alignment)
        return data_start + data_size

    def write(self, path: str | pathlib.Path, validate: bool = True) -> pathlib.Path:
        path = pathlib.Path(path)
        header = self._header_bytes()
        data_start = align_up(len(header), self.alignment)
        with path.open("wb") as out:
            out.write(header)
            out.write(b"\0" * (data_start - len(header)))
            for t in self.tensors:
                written = 0
                if t.source_path is not None:
                    with t.source_path.open("rb") as src:
                        src.seek(t.source_offset)
                        remaining = t.nbytes
                        while remaining > 0:
                            chunk = src.read(min(8 << 20, remaining))
                            if not chunk:
                                raise GGUFError(f"{t.name}: source ended early")
                            out.write(chunk)
                            remaining -= len(chunk)
                            written += len(chunk)
                else:
                    data = t.producer() if t.producer is not None else (t.data or b"")
                    if len(data) != t.nbytes:
                        raise GGUFError(
                            f"{t.name}: producer returned {len(data)} bytes, expected {t.nbytes}"
                        )
                    out.write(data)
                    written = len(data)
                pad = align_up(written, self.alignment) - written
                if pad:
                    out.write(b"\0" * pad)
        if validate:
            _validate_written(path, self)
        return path


def _infer_meta(value: t.Any) -> tuple[str, t.Any]:
    if isinstance(value, bool):
        return "bool", value
    if isinstance(value, int):
        if 0 <= value < (1 << 32):
            return "u32", value
        if -(1 << 31) <= value < (1 << 31):
            return "i32", value
        return "i64", value
    if isinstance(value, float):
        return "f32", float(value)
    if isinstance(value, str):
        return "string", value
    if isinstance(value, (list, tuple)):
        vals = list(value)
        if not vals:
            return "array:i32", vals
        if all(isinstance(v, str) for v in vals):
            return "array:string", vals
        if all(isinstance(v, bool) for v in vals):
            return "array:bool", vals
        if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            if all(0 <= v < (1 << 32) for v in vals):
                return "array:u32", vals
            return "array:i32", vals
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            return "array:f32", [float(v) for v in vals]
        raise GGUFError(
            f"cannot infer GGUF metadata type for {type(value).__name__} array"
        )
    raise GGUFError(f"cannot infer GGUF metadata type for {type(value).__name__}")


def _validate_written(path: pathlib.Path, writer: GGUFWriter) -> None:
    r = GGUFReader(path)
    try:
        if r.version != GGUF_VERSION:
            raise GGUFError(f"written GGUF has version {r.version}")
        if len(r.tensor_infos) != len(writer.tensors):
            raise GGUFError(
                f"written GGUF has {len(r.tensor_infos)} tensors, expected {len(writer.tensors)}"
            )
        expected_offsets = writer.data_offsets()
        for ti, wt, off in zip(r.tensor_infos, writer.tensors, expected_offsets):
            if (
                ti.name != wt.name
                or ti.shape != wt.shape
                or ti.type_id != TYPE_IDS[wt.type_name]
            ):
                raise GGUFError(
                    f"written tensor mismatch: {ti.name} shape {ti.shape} type {ti.type_name}, "
                    f"expected {wt.name} {wt.shape} {wt.type_name}"
                )
            if ti.offset != off:
                raise GGUFError(f"{ti.name}: offset {ti.offset}, expected {off}")
            if ti.nbytes != wt.nbytes:
                raise GGUFError(f"{ti.name}: size {ti.nbytes}, expected {wt.nbytes}")
        if path.stat().st_size < writer.estimate_size():
            raise GGUFError("written file is shorter than its estimated size")
        for key, value in writer.metadata.items():
            if key not in r.metadata:
                raise GGUFError(f"written GGUF lost metadata {key!r}")
    finally:
        r.close()
