"""Model configuration for a GGUF served by HosoHoso's llama.cpp backend.



The HosoHoso C++ engine reads only .hosohoso packs. GGUF-only models (NemoChonk and NemotronH) run through llama-server while

keeping the same OpenAI/Anthropic front end, tokenizer and chat dialect. This module reads the GGUF metadata, builds the

tokenizer files and returns the engine configuration; it does not load weights.

"""

from __future__ import annotations


import hashlib


import os


from pathlib import Path


from server.engine.flags import flag_value

from server.engine.modelfile import sampling_defaults


import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_SECTIONS = (
    "vocab.json",
    "merges.txt",
    "token_type.json",
    "tokenizer.json",
    "chat_template.jinja",
)

GGUF_ARCHITECTURES = {
    "nemochonk",
    "nemotron_h",
    "nemotron_h_moe",
    "nemotron_h_omni",
    "muse-glimmer",
    "gemma4",
}


def llama_server_binary(engine_words: list[str] | None = None) -> Path:
    """The llama-server executable used by the GGUF backend.



    An explicit `--llama-server PATH` in the engine flags wins; otherwise the repo-relative

    locations are tried with the platform's executable name first.

    """

    explicit = flag_value(engine_words or [], "--llama-server")

    if explicit:
        path = Path(explicit).expanduser()

        if path.is_file():
            return path.resolve()

        raise ValueError(f"llama-server not found at --llama-server path: {path}")

    names = (
        ("llama-server.exe", "llama-server")
        if os.name == "nt"
        else ("llama-server", "llama-server.exe")
    )

    dirs = (
        ROOT / "bin" / "llama",
        ROOT / "bin",
        ROOT / "artifacts" / "llama.cpp" / "build-hoso" / "bin",
        ROOT / "artifacts" / "llama.cpp" / "build-hoso" / "bin" / "Release",
    )

    for directory in dirs:
        for name in names:
            path = directory / name

            if path.is_file():
                return path.resolve()

    raise ValueError(
        "llama-server not found: build llama.cpp with GGUF model support or pass --llama-server PATH"
    )


def _metadata(path: Path) -> dict:
    import sys

    sys.path.insert(0, str(ROOT / "tools"))

    from gguf_reader import GGUFFile

    return GGUFFile(path).metadata


def _cache_dir(path: Path) -> Path:
    st = path.stat()

    key = hashlib.sha1(
        f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()
    ).hexdigest()[:16]

    return Path.home() / ".cache" / "hosohoso" / ("gguf-" + key)


def _tokenizer_files(path: Path, meta: dict) -> tuple[dict[str, bytes], Path]:
    cache = _cache_dir(path)

    cache.mkdir(parents=True, exist_ok=True)

    missing = [n for n in TOKENIZER_SECTIONS if not (cache / "tokenizer" / n).is_file()]

    if missing:
        import sys

        sys.path.insert(0, str(ROOT / "tools"))

        import tokenizer as ST

        ST.extract_metadata(meta, cache)

    files = {}

    for n in TOKENIZER_SECTIONS:
        p = cache / "tokenizer" / n

        if p.is_file():
            files[n] = p.read_bytes()

    if "vocab.json" not in files:
        raise ValueError(f"{path}: GGUF carries no tokenizer vocabulary")

    return files, cache


def _u(meta: dict, key: str, default: int = 0) -> int:
    v = meta.get(key)

    if isinstance(v, (list, tuple)):
        return int(v[0]) if v else default

    try:
        return int(v)

    except (TypeError, ValueError):
        return default


def _find_mmproj(path: Path) -> Path | None:
    """Locate a companion mmproj GGUF beside `path`, preferring a projector type llama.cpp supports."""

    candidates = sorted(path.parent.glob("mmproj-*.gguf"))

    if not candidates:
        return None

    stem = path.stem.lower()

    matching = [
        c
        for c in candidates
        if any(
            part and len(part) >= 4 and part in c.name.lower()
            for part in stem.split("-")
        )
    ]

    ordered = matching + [c for c in candidates if c not in matching]

    supported = {
        "pixtral",
        "llava",
        "qwen2vl",
        "mllama",
        "clip",
        "siglip",
        "internvl",
        "muse-glimmer",
        "nemotron_omni",
    }

    fallback: Path | None = None

    for c in ordered:
        try:
            meta = _metadata(c)

            ptype = (
                str(
                    meta.get("clip.projector_type")
                    or meta.get("clip.vision.projector_type")
                    or ""
                )
                .strip()
                .lower()
            )

        except Exception:
            ptype = ""

        if any(ptype == s or ptype.startswith(s + "-") for s in supported):
            return c.resolve()

        if fallback is None:
            fallback = c

    return fallback.resolve() if fallback is not None else None


def model_config(a, engine_words: list[str]) -> dict:
    """Configuration dict for build_model() from a GGUF model path and the engine flags."""

    path = Path(a.model).expanduser().resolve()

    if not path.is_file():
        raise ValueError(f"file not found: {path}")

    meta = _metadata(path)

    arch = str(meta.get("general.architecture") or "")

    if arch not in GGUF_ARCHITECTURES:
        raise ValueError(
            f"{path}: the GGUF backend supports {', '.join(sorted(GGUF_ARCHITECTURES))}, not {arch or 'unknown architecture'}"
        )

    vision_raw = str(getattr(a, "vision", "off") or "off").strip()

    vision_mode = vision_raw.lower()

    mmproj_path: Path | None = None

    if vision_mode not in ("off", "false", "0", ""):
        explicit = Path(vision_raw).expanduser()

        if explicit.is_file():
            mmproj_path = explicit.resolve()

            vision_mode = "dynamic"

        else:
            mmproj_path = _find_mmproj(path)

        if mmproj_path is None:
            raise ValueError(
                f"{path}: vision requires an mmproj GGUF beside the model (e.g. mmproj-*.gguf)"
            )

    files, cache = _tokenizer_files(path, meta)

    context = _u(meta, f"{arch}.context_length", 0) or 0

    requested = flag_value(engine_words, "--max-context")

    max_context = int(requested) if requested and requested.isdigit() else context

    if max_context <= 0:
        max_context = 2048

    if context and max_context > context:
        raise ValueError(
            f"{path}: --max-context {max_context} exceeds the model's {context}"
        )

    alias = a.alias or str(meta.get("general.name") or path.stem)

    eos = _u(meta, "tokenizer.ggml.eos_token_id", 2)

    sampling = sampling_defaults({"gguf_kv": meta})

    binary = llama_server_binary(engine_words)

    prompt_cache_dir = cache / "prompt-cache"

    prompt_cache_dir.mkdir(parents=True, exist_ok=True)

    moe_cache_mib = flag_value(engine_words, "--moe-cache-mib")
    moe_cache_cpu_share = flag_value(engine_words, "--moe-cache-cpu-share")
    cpu_moe = (
        "--cpu-moe" in engine_words
        or "-cmoe" in engine_words
        or moe_cache_mib is not None
        or moe_cache_cpu_share is not None
    )

    llama_args = [
        "-c",
        str(max_context),
        "-np",
        "1",
        "--jinja",
        "-fa",
        "on",
        "--cache-disk",
        str(prompt_cache_dir),
    ]

    if cpu_moe:
        llama_args += ["-cmoe"]
    else:
        llama_args += ["--moe-cache-fit"]

    if moe_cache_mib is not None:
        llama_args += ["--moe-cache-mib", moe_cache_mib]

    if moe_cache_cpu_share is not None:
        llama_args += ["--moe-cache-cpu-share", moe_cache_cpu_share]

    load_mode = flag_value(engine_words, "--load-mode") or flag_value(
        engine_words, "-lm"
    )
    if load_mode is not None:
        llama_args += ["-lm", load_mode]

    ubatch = flag_value(engine_words, "--ubatch-size") or flag_value(
        engine_words, "-ub"
    )
    if ubatch is not None:
        llama_args += ["-ub", ubatch]

    batch = flag_value(engine_words, "--batch-size") or flag_value(engine_words, "-b")
    if batch is not None:
        llama_args += ["-b", batch]

    threads = flag_value(engine_words, "--threads") or flag_value(engine_words, "-t")
    if threads is not None:
        llama_args += ["-t", threads]

    threads_batch = flag_value(engine_words, "--threads-batch") or flag_value(
        engine_words, "-tb"
    )
    if threads_batch is not None:
        llama_args += ["-tb", threads_batch]

    spec_type = flag_value(engine_words, "--spec-type")
    if spec_type is not None:
        llama_args += ["--spec-type", spec_type]

    spec_draft_n_max = flag_value(engine_words, "--spec-draft-n-max")
    if spec_draft_n_max is not None:
        llama_args += ["--spec-draft-n-max", spec_draft_n_max]

    if mmproj_path is not None:
        llama_args += ["--mmproj", str(mmproj_path)]
        if vision_mode == "cpu":
            llama_args += ["--mmproj-device", "none"]

    if getattr(a, "reasoning_effort", None):
        llama_args += ["--reasoning-effort", str(a.reasoning_effort)]

    if flag_value(engine_words, "--kv") not in (None, "fp16", "f16"):
        kv = flag_value(engine_words, "--kv")
        # llama.cpp accepts q8_0/q4_0 cache types; map the HosoHoso int8/fp8 family conservatively.
        if kv in ("int8", "fp8"):
            llama_args += ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]

    n_gpu_layers = flag_value(engine_words, "--n-gpu-layers") or flag_value(
        engine_words, "-ngl"
    )
    if n_gpu_layers is not None:
        llama_args += ["--n-gpu-layers", n_gpu_layers]

    log = str(cache / "engine.log")

    cfg = {
        "backend": "llama.cpp",
        "arch": arch,
        "model_name": alias,
        "chat_protocol": None,
        "tokenizer": files,
        "sampling": sampling,
        "log": log,
        "llama_bin": str(binary),
        "llama": {
            "model": str(path),
            "alias": alias,
            "max_context": max_context,
            "context_length": context,
            "eos_token_id": eos,
            "bos_token_id": _u(meta, "tokenizer.ggml.bos_token_id", 1),
            "args": llama_args,
        },
    }

    if mmproj_path is not None:
        cfg["vision"] = {
            "mode": vision_mode,
            "mmproj": str(mmproj_path),
            "in_engine": True,
        }

    return cfg
