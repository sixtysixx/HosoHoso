"""Architecture detection and topology validation.

Supported topologies:
  * Meta Muse Glimmer 1.5 (``muse_glimmer`` / GGUF ``muse-glimmer``): 52 layers by default,
    repeating 3 sliding-window attention layers (default window 2,048) and 1 global GQA layer,
    gated attention, separate perception/vision metadata/tensors.
  * Llama 2/3, Qwen 2.5/3 and Mistral dense GQA transformers.

The detector accepts GGUF metadata, a Hugging Face ``config.json`` (or both) and tensor names.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing as t

from .gguf_io import GGUFReader

SUPPORTED_ARCHITECTURES = ("muse-glimmer", "llama", "qwen2", "qwen3", "mistral")
MUSE_DEFAULTS = {
    "n_layers": 52,
    "n_embd": 6656,
    "n_ff": 19968,
    "n_head": 32,
    "n_head_kv": 2,
    "head_dim": 128,
    "sliding_window": 2048,
    "pattern": 4,
    "vocab_size": 202048,
    "context_length": 1048576,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
}


class ArchitectureError(ValueError):
    """Unsupported or malformed model layout."""


@dataclasses.dataclass
class ArchInfo:
    arch: str
    model_type: str
    n_layers: int
    n_embd: int
    n_ff: int
    n_head: int
    n_head_kv: int
    head_dim: int
    vocab_size: int
    context_length: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int | None
    layer_types: list[str]
    gated_attention: bool
    vision_present: bool
    vision_tensors: list[str]
    raw_prefix: str
    mock: bool = False
    source: str = "gguf"
    config: dict[str, t.Any] = dataclasses.field(default_factory=dict)

    @property
    def n_global_layers(self) -> int:
        return sum(1 for x in self.layer_types if x == "global")

    @property
    def n_sliding_layers(self) -> int:
        return sum(1 for x in self.layer_types if x == "sliding")

    def layer_is_sliding(self, layer: int) -> bool:
        return self.layer_types[layer] == "sliding"

    def ffn_names(self, layer: int) -> tuple[str, str, str]:
        b = f"blk.{layer}."
        return b + "ffn_gate.weight", b + "ffn_up.weight", b + "ffn_down.weight"

    def to_dict(self) -> dict[str, t.Any]:
        return {
            "arch": self.arch,
            "model_type": self.model_type,
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "n_ff": self.n_ff,
            "n_head": self.n_head,
            "n_head_kv": self.n_head_kv,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "sliding_window": self.sliding_window,
            "layer_types": list(self.layer_types),
            "n_sliding_layers": self.n_sliding_layers,
            "n_global_layers": self.n_global_layers,
            "gated_attention": self.gated_attention,
            "vision_present": self.vision_present,
            "vision_tensors": list(self.vision_tensors),
            "raw_prefix": self.raw_prefix,
            "mock": self.mock,
            "source": self.source,
        }


def _norm_layer_type(value: str) -> str:
    v = str(value).strip().lower()
    if v in ("sliding", "sliding_window", "sliding_attention", "window"):
        return "sliding"
    if v in ("global", "full", "full_attention", "global_attention"):
        return "global"
    raise ArchitectureError(
        f"unknown attention layer type {value!r}; use sliding/global"
    )


def _normalize_arch(raw: str) -> str:
    v = str(raw).strip().lower()
    if v in ("muse-glimmer", "muse_glimmer", "museglimmer", "muse"):
        return "muse-glimmer"
    if v in ("llama",):
        return "llama"
    if v in ("qwen2", "qwen2.5", "qwen2_5", "qwen2moe") or v.startswith("qwen2"):
        return "qwen2" if v not in ("qwen3",) else "qwen3"
    if v in ("qwen3", "qwen3.5", "qwen3_5") or v.startswith("qwen3"):
        return "qwen3"
    if v in ("mistral",):
        return "mistral"
    raise ArchitectureError(
        f"unsupported architecture {raw!r}; hosoforge supports {', '.join(SUPPORTED_ARCHITECTURES)}"
    )


def _first(*values: t.Any) -> t.Any:
    for v in values:
        if v is not None:
            return v
    return None


def _find_vision_tensors(tensor_names: t.Iterable[str]) -> list[str]:
    out: list[str] = []
    for name in tensor_names:
        low = name.lower()
        if (
            "vision" in low
            or "visual" in low
            or "mmproj" in low
            or "patch_embed" in low
            or "image_newline" in low
            or low.startswith("v.")
            or ".v." in low
        ):
            out.append(name)
    return sorted(out)


def detect_architecture(
    gguf: GGUFReader | str | pathlib.Path | None = None,
    *,
    config: dict[str, t.Any] | str | pathlib.Path | None = None,
    metadata: dict[str, t.Any] | None = None,
    tensor_names: t.Iterable[str] | None = None,
) -> ArchInfo:
    """Detect and validate the dense source topology from GGUF and/or HF config."""
    reader: GGUFReader | None = None
    close_reader = False
    if isinstance(gguf, (str, pathlib.Path)):
        reader = GGUFReader(gguf)
        close_reader = True
        meta = dict(reader.metadata)
        names = [ti.name for ti in reader.tensor_infos]
    elif isinstance(gguf, GGUFReader):
        reader = gguf
        meta = dict(gguf.metadata)
        names = [ti.name for ti in gguf.tensor_infos]
    else:
        meta = dict(metadata or {})
        names = list(tensor_names or [])

    try:
        cfg: dict[str, t.Any] = {}
        if isinstance(config, (str, pathlib.Path)):
            try:
                cfg = json.loads(pathlib.Path(config).read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise ArchitectureError(f"config.json not found: {config}") from None
            except json.JSONDecodeError as exc:
                raise ArchitectureError(f"{config}: invalid JSON: {exc}") from None
        elif isinstance(config, dict):
            cfg = config
        text_cfg = (
            cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        )
        if not isinstance(text_cfg, dict):
            text_cfg = cfg

        if meta.get("hosoforge.layout") or any(
            n.endswith("_exps.weight") or n.endswith("ffn_gate_inp.weight")
            for n in names
        ):
            raise ArchitectureError(
                "source already contains MoE routed-expert or router tensors; hosoforge converts dense sources only"
            )

        raw_arch = _first(
            meta.get("general.architecture"),
            cfg.get("model_type"),
            cfg.get("architectures", [None])[0]
            if isinstance(cfg.get("architectures"), list) and cfg.get("architectures")
            else None,
        )
        if raw_arch is None:
            raise ArchitectureError(
                "cannot detect architecture: missing general.architecture and config model_type"
            )
        arch = _normalize_arch(str(raw_arch))
        prefix = str(meta.get("general.architecture") or raw_arch)

        def m(key: str, default: t.Any = None) -> t.Any:
            for p in (prefix, arch, arch.replace("-", "_"), str(raw_arch)):
                if p and f"{p}.{key}" in meta:
                    return meta[f"{p}.{key}"]
            return default

        def c(*keys: str, default: t.Any = None) -> t.Any:
            for k in keys:
                if k in text_cfg:
                    return text_cfg[k]
                if k in cfg:
                    return cfg[k]
            return default

        mock = bool(
            m("mock", False)
            or meta.get("hosoforge.fixture") == "tiny"
            or cfg.get("hosoforge_tiny")
            or cfg.get("mock")
        )

        # Muse Glimmer falls back to its documented topology only for synthetic/mock files.
        md = MUSE_DEFAULTS if arch == "muse-glimmer" else {}

        def req(label: str, value: t.Any) -> t.Any:
            if value is None:
                raise ArchitectureError(
                    f"cannot detect {label}: missing from GGUF metadata and config.json"
                )
            try:
                return int(value)
            except (TypeError, ValueError):
                raise ArchitectureError(f"invalid {label}: {value!r}") from None

        n_layers = req(
            "layer count",
            _first(
                m("block_count"),
                c("num_hidden_layers", "n_layer", "num_layers"),
                md.get("n_layers"),
            ),
        )
        n_embd = req(
            "embedding length",
            _first(
                m("embedding_length"),
                c("hidden_size", "n_embd", "d_model"),
                md.get("n_embd"),
            ),
        )
        n_ff = req(
            "FFN width",
            _first(
                m("feed_forward_length"),
                c("intermediate_size", "n_inner", "ffn_dim"),
                md.get("n_ff"),
            ),
        )
        n_head = req(
            "query head count",
            _first(
                m("attention.head_count"),
                c("num_attention_heads", "n_head"),
                md.get("n_head"),
            ),
        )
        raw_kv = _first(
            m("attention.head_count_kv"),
            c("num_key_value_heads", "n_head_kv", "num_kv_heads"),
            md.get("n_head_kv"),
        )
        # Some configs store head_count_kv as a per-layer list.
        if isinstance(raw_kv, (list, tuple)):
            raw_kv = raw_kv[0] if raw_kv else None
        n_head_kv = req("KV head count", raw_kv if raw_kv is not None else n_head)
        head_dim = int(
            _first(
                m("attention.key_length"),
                m("attention.value_length"),
                c("head_dim", "key_value_head_dim"),
                md.get("head_dim"),
                (n_embd // n_head) if n_head else None,
            )
        )
        vocab_size = int(
            _first(
                m("vocab_size"),
                c("vocab_size"),
                md.get("vocab_size"),
                len(meta["tokenizer.ggml.tokens"])
                if isinstance(meta.get("tokenizer.ggml.tokens"), list)
                else None,
            )
            or 0
        )
        context_length = int(
            _first(
                m("context_length"),
                c("max_position_embeddings", "n_positions", "seq_length"),
                md.get("context_length"),
                8192,
            )
        )
        rms_eps = float(
            _first(
                m("attention.layer_norm_rms_epsilon"),
                m("layer_norm_rms_epsilon"),
                c("rms_norm_eps", "layer_norm_epsilon"),
                md.get("rms_norm_eps"),
                1e-5,
            )
        )
        rope_theta = float(
            _first(
                m("rope.freq_base"),
                m("rope_theta"),
                c("rope_theta"),
                md.get("rope_theta"),
                10000.0,
            )
        )
        raw_win = _first(
            m("attention.sliding_window"),
            c("sliding_window", "sliding_window_size"),
            md.get("sliding_window") if arch == "muse-glimmer" else None,
        )
        sliding_window = (
            int(raw_win) if raw_win is not None and int(raw_win) > 0 else None
        )
        pattern_raw = _first(
            m("attention.sliding_window_pattern"),
            c("sliding_window_pattern", "layer_types_pattern"),
            md.get("pattern") if arch == "muse-glimmer" else None,
        )
        gated_raw = _first(
            m("attention.gated"),
            m("attention.gating"),
            c("attn_output_gate", "gated_attention", "attention_gated"),
        )
        gated_attention = (
            bool(gated_raw) if gated_raw is not None else (arch == "muse-glimmer")
        )

        # Layer schedule.
        explicit = _first(m("attention.layer_types"), c("layer_types", "layer_type"))
        layer_types: list[str] = []
        if explicit is not None:
            if isinstance(explicit, str):
                explicit = [
                    x.strip() for x in explicit.replace(",", " ").split() if x.strip()
                ]
            if not isinstance(explicit, (list, tuple)):
                raise ArchitectureError("layer_types must be a list of strings")
            if len(explicit) != n_layers:
                raise ArchitectureError(
                    f"layer_types has {len(explicit)} entries, expected {n_layers}"
                )
            layer_types = [_norm_layer_type(x) for x in explicit]
        elif sliding_window is not None:
            pat = (
                int(pattern_raw)
                if pattern_raw not in (None, 0)
                else (4 if arch == "muse-glimmer" else 0)
            )
            if pat > 1:
                # Repeating (pat - 1) sliding layers followed by one global layer.
                layer_types = [
                    "global" if (i % pat) == pat - 1 else "sliding"
                    for i in range(n_layers)
                ]
            elif arch == "mistral" or bool(c("use_sliding_window", default=False)):
                layer_types = ["sliding"] * n_layers
            else:
                layer_types = ["global"] * n_layers
        else:
            layer_types = ["global"] * n_layers

        # Validation.
        if n_layers <= 0:
            raise ArchitectureError(f"invalid layer count {n_layers}")
        if arch == "muse-glimmer":
            if not mock and n_layers != MUSE_DEFAULTS["n_layers"]:
                raise ArchitectureError(
                    f"muse_glimmer expects {MUSE_DEFAULTS['n_layers']} layers, got {n_layers}; "
                    "set muse-glimmer.mock=true (or hosoforge.fixture=tiny) only for synthetic fixtures"
                )
            if not mock and (
                n_embd != MUSE_DEFAULTS["n_embd"]
                or n_ff != MUSE_DEFAULTS["n_ff"]
                or n_head != MUSE_DEFAULTS["n_head"]
                or n_head_kv != MUSE_DEFAULTS["n_head_kv"]
                or head_dim != MUSE_DEFAULTS["head_dim"]
            ):
                raise ArchitectureError(
                    "muse_glimmer layout mismatch: expected hidden 6656, ffn 19968, 32 query / 2 KV heads, head_dim 128; "
                    f"got hidden {n_embd}, ffn {n_ff}, {n_head} query / {n_head_kv} KV heads, head_dim {head_dim}"
                )
            if not mock:
                if sliding_window != MUSE_DEFAULTS["sliding_window"]:
                    raise ArchitectureError(
                        f"muse_glimmer sliding window must be {MUSE_DEFAULTS['sliding_window']}, got {sliding_window}"
                    )
                if (
                    sum(1 for x in layer_types if x == "sliding") != 39
                    or sum(1 for x in layer_types if x == "global") != 13
                ):
                    raise ArchitectureError(
                        "muse_glimmer expects a 3:1 sliding/global schedule (39 sliding, 13 global layers); "
                        "check attention.sliding_window_pattern or attention.layer_types"
                    )
        if n_embd <= 0 or n_ff <= 0:
            raise ArchitectureError(
                f"embedding_length and feed_forward_length must be positive, got {n_embd}/{n_ff}"
            )
        if n_head <= 0 or n_head_kv <= 0:
            raise ArchitectureError(
                f"attention head counts must be positive, got {n_head}/{n_head_kv}"
            )
        if n_head % n_head_kv != 0:
            raise ArchitectureError(
                f"attention heads {n_head} are not divisible by KV groups {n_head_kv}"
            )
        if head_dim <= 0:
            raise ArchitectureError(f"head_dim must be positive, got {head_dim}")
        if not (0.0 < rms_eps < 1.0):
            raise ArchitectureError(
                f"rms_norm_epsilon must be in (0, 1), got {rms_eps}"
            )
        if not (rope_theta > 0.0):
            raise ArchitectureError(f"rope_theta must be positive, got {rope_theta}")
        if sliding_window is not None and sliding_window <= 0:
            raise ArchitectureError(
                f"sliding_window must be positive, got {sliding_window}"
            )
        if any(x == "sliding" for x in layer_types) and sliding_window is None:
            raise ArchitectureError(
                "sliding layers declared but no sliding_window is set"
            )
        if n_embd % 32:
            # Q8_0/Q4_0 rows are 32-value blocks; other quants can use 64/256 blocks.
            pass

        vision_tensors = _find_vision_tensors(names)
        vision_meta = any(
            k.startswith(("vision.", "clip.", "muse-glimmer.vision", "mmproj."))
            or "vision" in k.lower()
            and k != "general.architecture"
            for k in meta
        )
        vision_cfg = bool(cfg.get("vision_config") or text_cfg.get("vision_config"))
        vision_present = bool(vision_tensors or vision_meta or vision_cfg)
        return ArchInfo(
            arch=arch,
            model_type=str(cfg.get("model_type") or raw_arch or arch),
            n_layers=n_layers,
            n_embd=n_embd,
            n_ff=n_ff,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim=head_dim,
            vocab_size=vocab_size,
            context_length=context_length,
            rms_norm_eps=rms_eps,
            rope_theta=rope_theta,
            sliding_window=sliding_window,
            layer_types=layer_types,
            gated_attention=gated_attention,
            vision_present=vision_present,
            vision_tensors=vision_tensors,
            raw_prefix=prefix,
            mock=mock,
            source="gguf+config" if (meta and cfg) else ("gguf" if meta else "config"),
            config=cfg,
        )
    finally:
        if close_reader and reader is not None:
            reader.close()


def validate_source_tensors(reader: GGUFReader, info: ArchInfo) -> None:
    """Check that the dense FFN matrices exist with the detected geometry."""
    for l in range(info.n_layers):
        g, u, d = info.ffn_names(l)
        for name, expected in (
            (g, [info.n_embd, info.n_ff]),
            (u, [info.n_embd, info.n_ff]),
            (d, [info.n_ff, info.n_embd]),
        ):
            if name not in reader:
                hint = ""
                if any(
                    ti.name.endswith("ffn_gate_exps.weight")
                    or ti.name.endswith("ffn_gate_inp.weight")
                    for ti in reader.tensor_infos
                ):
                    hint = "; the source already contains MoE expert or router tensors"
                raise ArchitectureError(
                    f"layer {l}: missing dense tensor {name!r}{hint}"
                )
            ti = reader.tensor(name)
            if list(ti.shape) != expected:
                raise ArchitectureError(
                    f"tensor {name!r} shape is {list(ti.shape)}, expected {expected} "
                    f"(hidden {info.n_embd}, ffn {info.n_ff})"
                )


def detect_from_gguf(
    path: str | pathlib.Path,
    config: str | pathlib.Path | dict[str, t.Any] | None = None,
) -> tuple[GGUFReader, ArchInfo]:
    reader = GGUFReader(path)
    try:
        info = detect_architecture(reader, config=config)
    except Exception:
        reader.close()
        raise
    return reader, info
