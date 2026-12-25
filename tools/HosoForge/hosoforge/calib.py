"""Streaming activation calibration and per-neuron statistics.

The calibration pass processes one transformer layer at a time.  It reads only the
current layer's weights, runs the dense attention + FFN on CPU, and keeps bounded
per-neuron accumulators:

  * activation frequency  f_j = mean_t I(|a_{t,j}| > tau)
  * mean / max magnitude  mu_j, m_j
  * contribution score    c_j = mu_j * ||W_down[:, j]||_2
  * blockwise co-activation sketch  Q_j = sum_t I(|a_{t,j}| > tau) * (A_t R)
    where R is a fixed +/-1 projection with ``sketch_dim`` columns.  No
    d_ff x d_ff matrix is ever materialised.

Pre-dumped activation statistics in JSON or NPZ are accepted instead of a forward
pass (see load_calibration_stats).  Optional torch CPU inference is not required;
the default backend is numpy.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing as t

import numpy as np

from .arch import ArchInfo, ArchitectureError
from .gguf_io import GGUFReader

DEFAULT_SKETCH_DIM = 16
DEFAULT_ACT_TAU = 0.1
CONTRIBUTION_WEIGHT = 0.5
CHUNK_TOKENS = 32
FEATURE_DIM = DEFAULT_SKETCH_DIM + 1


@dataclasses.dataclass
class LayerStats:
    layer: int
    freq: np.ndarray  # [n_ff], in [0, 1]
    mean_abs: np.ndarray  # [n_ff]
    max_abs: np.ndarray  # [n_ff]
    contribution: np.ndarray  # [n_ff], mu_j * ||down column j||
    coact: np.ndarray | None = None  # [n_ff, S]
    features: np.ndarray | None = None  # explicit feature matrix for partition
    token_count: int = 0

    @property
    def n_ff(self) -> int:
        return int(self.freq.shape[0])

    def energy(self) -> np.ndarray:
        """Per-neuron energy for the utilization entropy calculation."""
        return np.asarray(self.mean_abs**2, dtype=np.float64)

    def feature_matrix(self) -> np.ndarray:
        if self.features is not None:
            f = np.asarray(self.features, dtype=np.float32)
            norms = np.linalg.norm(f, axis=1, keepdims=True)
            return np.divide(f, norms, out=np.zeros_like(f), where=norms > 0)
        n = self.n_ff
        coact = self.coact
        if coact is None:
            coact = np.zeros((n, 0), dtype=np.float32)
        cn = np.linalg.norm(coact, axis=1, keepdims=True)
        co = np.divide(coact, cn, out=np.zeros_like(coact), where=cn > 0)
        c = np.asarray(self.contribution, dtype=np.float64)
        med = float(np.median(c[c > 0])) if np.any(c > 0) else 1.0
        scaled = np.log1p(np.maximum(c, 0.0) / max(med, 1e-12))
        std = float(scaled.std())
        if std > 0:
            scaled = (scaled - float(scaled.mean())) / std
        feat = np.concatenate(
            [co, (CONTRIBUTION_WEIGHT * scaled).astype(np.float32).reshape(n, 1)],
            axis=1,
        )
        fn = np.linalg.norm(feat, axis=1, keepdims=True)
        return np.divide(feat, fn, out=np.zeros_like(feat), where=fn > 0).astype(
            np.float32
        )


@dataclasses.dataclass
class CalibrationResult:
    token_count: int
    n_layers: int
    n_ff: int
    sketch_dim: int
    layer_stats: list[LayerStats]
    source: str = "forward"
    token_ids: list[int] = dataclasses.field(default_factory=list)

    def to_summary(self) -> dict[str, t.Any]:
        return {
            "source": self.source,
            "token_count": self.token_count,
            "n_layers": self.n_layers,
            "n_ff": self.n_ff,
            "sketch_dim": self.sketch_dim,
            "layers": [
                {
                    "layer": s.layer,
                    "freq_mean": float(np.mean(s.freq)),
                    "mean_abs_mean": float(np.mean(s.mean_abs)),
                    "max_abs": float(np.max(s.max_abs)) if s.max_abs.size else 0.0,
                    "contribution_sum": float(np.sum(s.contribution)),
                    "feature_dim": int(s.feature_matrix().shape[1]),
                }
                for s in self.layer_stats
            ],
        }


def tokenize_calibration(
    text: str, vocab_size: int, max_tokens: int = 128
) -> list[int]:
    """Parse integer token ids or map text bytes to deterministic ids in [0, vocab)."""
    stripped = text.strip()
    if stripped:
        parts = [p for p in stripped.replace(",", " ").split() if p]
        try:
            vals = [int(p) for p in parts]
            if vals and all(0 <= v < vocab_size for v in vals):
                return vals[:max_tokens]
        except ValueError:
            pass
    vocab = max(1, int(vocab_size))
    out: list[int] = []
    for i, byte in enumerate(text.encode("utf-8")):
        out.append((byte * 131 + i * 17 + 3) % vocab)
        if len(out) >= max_tokens:
            break
    if not out:
        out = [1 % vocab]
    return out


def read_calibration_tokens(
    calib_path: str | pathlib.Path, vocab_size: int, max_tokens: int = 128
) -> list[int]:
    p = pathlib.Path(calib_path)
    if not p.is_file():
        raise FileNotFoundError(f"calibration file not found: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    return tokenize_calibration(text, vocab_size, max_tokens=max_tokens)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * w


def _lookup(reader: GGUFReader, *names: str) -> str | None:
    for n in names:
        if n in reader:
            return n
    return None


def _rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    # x: [tokens, heads, head_dim]
    hd = x.shape[-1]
    half = hd // 2
    if half == 0:
        return x
    inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    ang = positions[:, None].astype(np.float32) * inv[None, :]  # [T, half]
    cos = np.cos(ang)[:, None, :]
    sin = np.sin(ang)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half : 2 * half]
    out = x.copy()
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half : 2 * half] = x0 * sin + x1 * cos
    return out


def _attention(
    reader: GGUFReader,
    layer: int,
    x_norm: np.ndarray,
    positions: np.ndarray,
    info: ArchInfo,
    sliding: bool,
) -> np.ndarray | None:
    b = f"blk.{layer}."
    qn = _lookup(reader, b + "attn_q.weight")
    kn = _lookup(reader, b + "attn_k.weight")
    vn = _lookup(reader, b + "attn_v.weight")
    on = _lookup(reader, b + "attn_output.weight")
    if not (qn and kn and vn and on):
        return None
    wq = reader.read_matrix_f32(qn)
    wk = reader.read_matrix_f32(kn)
    wv = reader.read_matrix_f32(vn)
    wo = reader.read_matrix_f32(on)
    q_dim = wq.shape[0]
    gate_mat = None
    gn = _lookup(reader, b + "attn_gate.weight")
    if gn is not None:
        gate_mat = reader.read_matrix_f32(gn)
    # Gated query projections can store query and gate concatenated along rows.
    q_gate = None
    if gate_mat is None and q_dim == 2 * info.n_head * info.head_dim:
        qraw = x_norm @ wq.T
        q_flat, q_gate = np.split(qraw, 2, axis=-1)
    else:
        q_flat = x_norm @ wq.T
    q = q_flat.reshape(x_norm.shape[0], info.n_head, info.head_dim)
    k = (x_norm @ wk.T).reshape(x_norm.shape[0], info.n_head_kv, info.head_dim)
    v = (x_norm @ wv.T).reshape(x_norm.shape[0], info.n_head_kv, info.head_dim)
    q = _rope(q, positions, info.rope_theta)
    k = _rope(k, positions, info.rope_theta)
    rep = info.n_head // info.n_head_kv
    if rep > 1:
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
    # [heads, tokens, head_dim]
    qh = np.transpose(q, (1, 0, 2))
    kh = np.transpose(k, (1, 0, 2))
    vh = np.transpose(v, (1, 0, 2))
    scores = np.matmul(qh, np.transpose(kh, (0, 2, 1))) / np.float32(
        np.sqrt(info.head_dim)
    )
    t = x_norm.shape[0]
    idx = np.arange(t)
    mask = idx[None, :] > idx[:, None]
    if sliding and info.sliding_window:
        mask |= (idx[:, None] - idx[None, :]) >= info.sliding_window
    scores = np.where(mask[None, :, :], np.float32(-1e30), scores)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = np.matmul(probs, vh)
    ctx = np.transpose(ctx, (1, 0, 2)).reshape(t, info.n_head * info.head_dim)
    if gate_mat is not None:
        gate = 1.0 / (1.0 + np.exp(-(x_norm @ gate_mat.T)))
        ctx = ctx * gate
    elif q_gate is not None:
        ctx = ctx * (1.0 / (1.0 + np.exp(-q_gate)))
    return ctx @ wo.T


def _load_ffn(
    reader: GGUFReader, info: ArchInfo, layer: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    g, u, d = info.ffn_names(layer)
    wg = reader.read_matrix_f32(g)  # (n_ff, n_embd)
    wu = reader.read_matrix_f32(u)
    wd = reader.read_matrix_f32(d)  # (n_embd, n_ff)
    live = (
        wg.nbytes + wu.nbytes + wd.nbytes + wg.size + wu.size + wd.size
    )  # raw + decoded peak estimate
    return wg, wu, wd, int(live)


def calibrate_forward(
    reader: GGUFReader,
    info: ArchInfo,
    tokens: list[int],
    *,
    seed: int = 0,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    act_tau: float = DEFAULT_ACT_TAU,
    tracker: t.Any = None,
) -> CalibrationResult:
    """Run the dense model layer by layer and collect per-neuron statistics."""
    if not tokens:
        raise ArchitectureError("calibration produced no tokens")
    n_tok = len(tokens)
    n_ff = info.n_ff
    ids = np.asarray(tokens, dtype=np.int64)
    emb_name = _lookup(reader, "token_embd.weight", "tok_embeddings.weight")
    if emb_name is not None and reader.tensor(emb_name).type_name in (
        "F32",
        "F16",
        "BF16",
        "Q8_0",
        "Q4_0",
        "Q2_0",
    ):
        emb = reader.dequantize(emb_name)
        if (
            emb.ndim == 2
            and emb.shape[1] == info.n_embd
            and emb.shape[0] >= info.vocab_size
        ):
            ids = np.clip(ids, 0, emb.shape[0] - 1)
            x = np.ascontiguousarray(emb[ids], dtype=np.float32)
        else:
            x = np.zeros((n_tok, info.n_embd), dtype=np.float32)
    else:
        # Fixtures without a full attention/embedding stack still exercise the FFN path.
        rng = np.random.default_rng(seed ^ 0x5EED)
        x = rng.standard_normal((n_tok, info.n_embd)).astype(np.float32) * np.float32(
            0.1
        )
    positions = np.arange(n_tok, dtype=np.float32)
    state: list[LayerStats] = []
    for layer in range(info.n_layers):
        b = f"blk.{layer}."
        an = _lookup(reader, b + "attn_norm.weight")
        fn = _lookup(reader, b + "ffn_norm.weight")
        if an is not None and x.ndim == 2:
            x_norm = _rmsnorm(
                x, reader.dequantize(an).astype(np.float32), info.rms_norm_eps
            )
            attn = _attention(
                reader, layer, x_norm, positions, info, info.layer_is_sliding(layer)
            )
            if attn is not None:
                x = x + attn
        h = x
        if fn is not None:
            h = _rmsnorm(x, reader.dequantize(fn).astype(np.float32), info.rms_norm_eps)
        wg, wu, wd, live = _load_ffn(reader, info, layer)
        with tracker.layer_ffn(layer, live) if tracker is not None else _nullcontext():
            rng = np.random.default_rng(np.random.SeedSequence([seed, layer, 0xC0A7]))
            R = (
                rng.integers(0, 2, size=(n_ff, sketch_dim), dtype=np.int8) * 2 - 1
            ).astype(np.float32)
            freq_sum = np.zeros(n_ff, dtype=np.float64)
            sum_abs = np.zeros(n_ff, dtype=np.float64)
            max_abs = np.zeros(n_ff, dtype=np.float64)
            coact = np.zeros((n_ff, sketch_dim), dtype=np.float32)
            # Determine tau from a bounded sample of activations.
            g = h[:CHUNK_TOKENS] @ wg.T
            sample = np.abs(_silu(g) * (h[:CHUNK_TOKENS] @ wu.T))
            rms = (
                float(np.sqrt(np.mean(sample.astype(np.float64) ** 2)))
                if sample.size
                else 0.0
            )
            tau = float(act_tau) * rms
            freq_sum.fill(0.0)
            for start in range(0, n_tok, CHUNK_TOKENS):
                hc = h[start : start + CHUNK_TOKENS]
                g = hc @ wg.T
                u = hc @ wu.T
                act = _silu(g) * u
                abs_act = np.abs(act)
                active = abs_act > tau
                freq_sum += np.sum(active, axis=0, dtype=np.float64)
                sum_abs += np.sum(abs_act, axis=0, dtype=np.float64)
                np.maximum(max_abs, np.max(abs_act, axis=0), out=max_abs)
                if sketch_dim > 0:
                    proj = active.astype(np.float32) @ R  # [C, S]
                    coact += active.astype(np.float32).T @ proj
            freq = (freq_sum / max(n_tok, 1)).astype(np.float64)
            mean_abs = (sum_abs / max(n_tok, 1)).astype(np.float64)
            if sketch_dim > 0:
                coact /= max(n_tok, 1)
            down_norms = np.linalg.norm(wd.astype(np.float64), axis=0)  # column j
            contribution = mean_abs * down_norms
            state.append(
                LayerStats(
                    layer,
                    freq,
                    mean_abs,
                    max_abs,
                    contribution,
                    coact=coact if sketch_dim > 0 else None,
                    token_count=n_tok,
                )
            )
            # Advance the residual stream through this layer's dense FFN.
            out = np.zeros_like(x)
            for start in range(0, n_tok, CHUNK_TOKENS):
                hc = h[start : start + CHUNK_TOKENS]
                g = hc @ wg.T
                u = hc @ wu.T
                act = _silu(g) * u
                out[start : start + CHUNK_TOKENS] = act @ wd.T
            x = x + out
            del wg, wu, wd, R
    return CalibrationResult(
        n_tok,
        info.n_layers,
        n_ff,
        sketch_dim,
        state,
        source="forward",
        token_ids=tokens,
    )


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _arr(npz: t.Any, key: str) -> np.ndarray | None:
    if key not in npz:
        return None
    return np.asarray(npz[key])


def load_calibration_stats(
    path: str | pathlib.Path,
    reader: GGUFReader,
    info: ArchInfo,
) -> CalibrationResult:
    """Load pre-dumped statistics from NPZ or JSON.

    Expected keys per layer ``l``: ``freq_{l}``, ``mean_abs_{l}``, ``max_abs_{l}``,
    ``contribution_{l}`` and optional ``features_{l}`` (or ``coact_{l}``).  Matrix
    keys (``freq``, ``mean_abs``, ...) of shape [n_layers, n_ff] are also accepted.
    Missing contribution is derived from the source W_down column norms.
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"activation statistics not found: {p}")
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        data: dict[str, np.ndarray] = {}
        for k, v in raw.items():
            if isinstance(v, list):
                data[k] = np.asarray(v)
            elif isinstance(v, dict) and "values" in v:
                data[k] = np.asarray(v["values"])
        token_count = int(raw.get("token_count", 0) or 0)
        sketch_dim = int(raw.get("sketch_dim", 0) or 0)
        container: t.Any = data
        is_npz = False
    else:
        npz = np.load(p, allow_pickle=False)
        container = npz
        token_count = int(npz["token_count"]) if "token_count" in npz else 0
        sketch_dim = int(npz["sketch_dim"]) if "sketch_dim" in npz else 0
        is_npz = True
    try:
        layers: list[LayerStats] = []
        for l in range(info.n_layers):

            def get(name: str) -> np.ndarray | None:
                for key in (f"{name}_{l}", f"layer_{l}_{name}", name):
                    if key in container:
                        arr = np.asarray(container[key])
                        if (
                            arr.ndim >= 2
                            and arr.shape[0] == info.n_layers
                            and arr.shape[1] == info.n_ff
                            and key == name
                        ):
                            return np.asarray(arr[l], dtype=np.float64)
                        return arr
                return None

            freq = get("freq")
            if freq is None:
                raise ArchitectureError(f"{p}: missing freq for layer {l}")
            mean_abs = get("mean_abs")
            max_abs = get("max_abs")
            contribution = get("contribution")
            if mean_abs is None:
                mean_abs = freq.astype(np.float64)
            if max_abs is None:
                max_abs = mean_abs.astype(np.float64)
            if contribution is None:
                _, _, wd, _ = _load_ffn(reader, info, l)
                contribution = np.asarray(mean_abs, dtype=np.float64) * np.linalg.norm(
                    wd.astype(np.float64), axis=0
                )
            features = get("features")
            coact = get("coact")
            for arr in (freq, mean_abs, max_abs, contribution):
                if arr.shape[0] != info.n_ff:
                    raise ArchitectureError(
                        f"{p}: layer {l} stats length {arr.shape[0]} does not match n_ff {info.n_ff}"
                    )
            if features is not None and features.ndim == 1:
                features = features.reshape(1, -1).repeat(info.n_ff, axis=0)
            layers.append(
                LayerStats(
                    l,
                    np.asarray(freq, dtype=np.float64),
                    np.asarray(mean_abs, dtype=np.float64),
                    np.asarray(max_abs, dtype=np.float64),
                    np.asarray(contribution, dtype=np.float64),
                    coact=None
                    if coact is None
                    else np.asarray(coact, dtype=np.float32),
                    features=None
                    if features is None
                    else np.asarray(features, dtype=np.float32),
                    token_count=token_count,
                )
            )
        if sketch_dim == 0:
            sketch_dim = (
                int(layers[0].coact.shape[1])
                if layers and layers[0].coact is not None
                else 0
            )
            if sketch_dim == 0 and layers and layers[0].features is not None:
                sketch_dim = int(layers[0].features.shape[1] - 1)
        return CalibrationResult(
            token_count, info.n_layers, info.n_ff, sketch_dim, layers, source=str(p)
        )
    finally:
        if is_npz:
            container.close()


def save_calibration_stats(result: CalibrationResult, path: str | pathlib.Path) -> None:
    p = pathlib.Path(path)
    arrays: dict[str, np.ndarray] = {
        "token_count": np.asarray(result.token_count, dtype=np.int64),
        "sketch_dim": np.asarray(result.sketch_dim, dtype=np.int64),
    }
    for s in result.layer_stats:
        arrays[f"freq_{s.layer}"] = s.freq
        arrays[f"mean_abs_{s.layer}"] = s.mean_abs
        arrays[f"max_abs_{s.layer}"] = s.max_abs
        arrays[f"contribution_{s.layer}"] = s.contribution
        if s.coact is not None:
            arrays[f"coact_{s.layer}"] = s.coact
        if s.features is not None:
            arrays[f"features_{s.layer}"] = s.features
    if p.suffix.lower() == ".json":
        payload = {k: v.tolist() for k, v in arrays.items()}
        p.write_text(json.dumps(payload), encoding="utf-8")
    else:
        np.savez_compressed(p, **arrays)


def calibrate(
    reader: GGUFReader,
    info: ArchInfo,
    *,
    calib: str | pathlib.Path | None = None,
    calib_stats: str | pathlib.Path | None = None,
    max_tokens: int = 128,
    seed: int = 0,
    sketch_dim: int = DEFAULT_SKETCH_DIM,
    act_tau: float = DEFAULT_ACT_TAU,
    tracker: t.Any = None,
) -> CalibrationResult:
    if calib_stats is not None:
        result = load_calibration_stats(calib_stats, reader, info)
        if tracker is not None:
            tracker.sample()
        return result
    if calib is None:
        # Deterministic fallback corpus when no calibration file is supplied.
        vocab = max(1, int(info.vocab_size))
        tokens = [
            int((1 + int(seed) * 7 + i * 17) % vocab)
            for i in range(max(1, int(max_tokens)))
        ]
        result = calibrate_forward(
            reader,
            info,
            tokens,
            seed=seed,
            sketch_dim=sketch_dim,
            act_tau=act_tau,
            tracker=tracker,
        )
        result.source = "synthetic"
        if tracker is not None:
            tracker.sample()
        return result
    tokens = read_calibration_tokens(calib, info.vocab_size, max_tokens=max_tokens)
    result = calibrate_forward(
        reader,
        info,
        tokens,
        seed=seed,
        sketch_dim=sketch_dim,
        act_tau=act_tau,
        tracker=tracker,
    )
    if tracker is not None:
        tracker.sample()
    return result
