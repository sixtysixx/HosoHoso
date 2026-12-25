#!/usr/bin/env python3
"""Cross-platform setup and launch entrypoint for HosoHoso.

The first run checks the machine, prepares the Python environment, obtains an engine
build and a model pack, writes a v2 server config, and starts the server.  Later runs
reuse everything that is already present.

    python setup.py                       set up and start the default model
    python setup.py --list-models         list the models in docs/models/models.json
    python setup.py --check-only          check prerequisites and exit
    python setup.py --setup-only          prepare everything and exit without starting
    python setup.py --model ID            select a model from the catalog
    python setup.py --config FILE         choose the config file to create/use
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_ID = "Qwen4-35B-A3B"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8099
DEFAULT_CONFIG_PATH = ROOT / "hosohoso_config.json"
MODELS_JSON_PATH = ROOT / "docs" / "models" / "models.json"
CMAKE_MODELS_PATH = ROOT / "engine" / "cmake" / "models.cmake"
REQUIREMENTS_PATH = ROOT / "requirements.txt"
REQUIREMENTS_TEST_PATH = ROOT / "requirements-test.txt"


# Architecture ids from engine/src/models/registry_table.cpp, using the spelling in
# engine/cmake/models.cmake for the model-build switch (muse_glimmer there).
MODEL_ARCH = {
    "Qwen3.8-Flash-Next": "qwen4exp",
    "DeepSeek-V4.1-Flash": "deepseek41",
    "Qwen3.8-27B": "qwen35",
    "Qwen4-35B-A3B": "qwen4exp",
    "Qwen3.6-35B-A3B": "qwen35moe",
    "Hy4-flash": "hy4flash",
    "Inkling-2-Mini": "inkling2",
    "ERNIE-5.5-Flash": "ernie55",
    "Gemma-4-26B-A4B": "gemma4",
    "Gemma-4-31B": "gemma4",
    "Gemma-4-12B": "gemma4",
    "GLM-5.3-Flash": "glm5next",
    "NemoChonk-Nano-95B-A7B-Preview": "nemochonk",
    "Nemotron-Labs-Cascade-3-30B-A3B": "nemotron_h_moe",
    "Nemotron-3.5-Bolt-E2B": "gemma4",
    "Nemotron-3.5-Bolt-E4B": "gemma4",
    "Muse-Glimmer-1.5-30B": "muse_glimmer",
    "Nemotron-3.5-Bolt-74B-A9B": "nemotron_h_moe",
}

# Where the published .hosohoso packs live and the file a fresh install downloads.
# models.json records the model's pack landing page; these are the download repos and
# default files documented under docs/models/*.md.
PACK_INFO = {
    "Qwen3.8-Flash-Next": (
        "jesdga/Qwen3.8-Flash-Next-Basalt",
        "Qwen3.8-FN-NVFP4-DQ6_K.basalt",
    ),
    "DeepSeek-V4.1-Flash": (
        "jesdga/DeepSeek-V4.1-Flash-1017-Basalt",
        "DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt",
    ),
    "Qwen3.8-27B": ("jesdga/Qwen3.8-27B-Basalt", "Qwen3.8-27B-QUASAR-NVFP4.basalt"),
    "Qwen4-35B-A3B": ("jesdga/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-NVFP4.basalt"),
    "Qwen3.6-35B-A3B": (
        "jesdga/Qwen3.6-35B-A3B-Basalt",
        "Qwen3.6-35B-A3B-NVFP4.basalt",
    ),
    "Hy4-flash": ("jesdga/Hy4-flash-Basalt", "Hy4-flash-NVFP4.basalt"),
    "Inkling-2-Mini": (
        "jesdga/Inkling-2-Mini-Basalt",
        "Inkling-2-Mini-NVFP4-MX8.basalt",
    ),
    "ERNIE-5.5-Flash": (
        "florian862-art/ERNIE-5.5-Flash-Preview-Basalt",
        "ERNIE-5.5-Flash-Preview-MXFP4.basalt",
    ),
    "Gemma-4-26B-A4B": ("jesdga/Gemma-4-Basalt", "Gemma-4-26B-A4B-it-NVFP4-F8.basalt"),
    "Gemma-4-31B": ("jesdga/Gemma-4-Basalt", "Gemma-4-31B-it-NVFP4-F8.basalt"),
    "Gemma-4-12B": ("jesdga/Gemma-4-Basalt", "Gemma-4-12B-it-F8.basalt"),
}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    arch: str
    type: str
    max_context: int
    input: tuple[str, ...] = ()
    max_gpus: int = 1
    experts_in_ram: bool = False
    pack_url: str | None = None
    hf_repo: str | None = None
    default_file: str | None = None
    guide: str | None = None

    @property
    def has_vision(self) -> bool:
        return "image" in self.input


@dataclass
class GpuInfo:
    index: int
    name: str
    vram_mib: int
    cuda_arch: str = ""


@dataclass
class PrereqItem:
    name: str
    status: str
    detail: str = ""


@dataclass
class PrereqReport:
    gpus: list[GpuInfo] = field(default_factory=list)
    total_ram_mib: int = 0
    cpu_count: int = 0
    items: list[PrereqItem] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.items.append(PrereqItem(name, status, detail))

    @property
    def has_errors(self) -> bool:
        return any(item.status == "error" for item in self.items)


def is_windows() -> bool:
    return os.name == "nt"


def load_cmake_models(path: str | Path | None = None) -> set[str]:
    """The model architecture ids in engine/cmake/models.cmake's HOSOHOSO_BUILTIN_MODELS."""
    source = Path(path) if path is not None else CMAKE_MODELS_PATH
    text = source.read_text(encoding="utf-8")
    match = re.search(r"set\s*\(\s*HOSOHOSO_BUILTIN_MODELS\s+(.*?)\)", text, re.S)
    if not match:
        raise ValueError(f"HOSOHOSO_BUILTIN_MODELS not found in {source}")
    return set(re.findall(r"[A-Za-z0-9_.-]+", match.group(1)))


def _derive_hf_repo(pack_url: str | None) -> str | None:
    if not pack_url:
        return None
    match = re.match(r"https?://huggingface\.co/([^/?#]+/[^/?#]+)", pack_url)
    return match.group(1) if match else None


def load_model_catalog(path: str | Path | None = None) -> dict[str, ModelSpec]:
    """Load docs/models/models.json into ModelSpecs, keyed by model id."""
    source = Path(path) if path is not None else MODELS_JSON_PATH
    raw = json.loads(source.read_text(encoding="utf-8"))
    models = raw.get("models")
    if not isinstance(models, list):
        raise ValueError(f"{source}: expected a 'models' list")
    catalog: dict[str, ModelSpec] = {}
    for entry in models:
        model_id = str(entry["id"])
        pack_url = entry.get("pack")
        if pack_url:
            hf_repo, default_file = PACK_INFO.get(model_id, (None, None))
            if hf_repo is None:
                hf_repo = _derive_hf_repo(pack_url)
            if default_file is None:
                default_file = f"{model_id}.hosohoso"
        else:
            hf_repo = None
            default_file = None
        arch = MODEL_ARCH.get(model_id)
        if arch is None:
            arch = re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")
        catalog[model_id] = ModelSpec(
            id=model_id,
            name=str(entry.get("name", model_id)),
            arch=arch,
            type=str(entry.get("type", "moe")),
            max_context=int(entry.get("maxContext", 8192)),
            input=tuple(str(x) for x in entry.get("input", ())),
            max_gpus=int(entry.get("maxGpus", 1)),
            experts_in_ram=bool(entry.get("expertsInRam", False)),
            pack_url=pack_url,
            hf_repo=hf_repo,
            default_file=default_file,
            guide=entry.get("guide"),
        )
    return catalog


def resolve_model_spec(
    query: str, catalog: dict[str, ModelSpec] | None = None
) -> ModelSpec:
    """Resolve a model id (case-insensitively, or by display name)."""
    catalog = catalog if catalog is not None else load_model_catalog()
    wanted = str(query).strip()
    if wanted in catalog:
        return catalog[wanted]
    folded = wanted.casefold()
    for spec in catalog.values():
        if spec.id.casefold() == folded or spec.name.casefold() == folded:
            return spec
    available = ", ".join(catalog)
    raise ValueError(f"unknown model {query!r}; available: {available}")


def _normalize_cuda_arch(value: str | int) -> str:
    text = str(value).strip()
    if not text:
        return ""
    match = re.match(r"^(\d+)\.(\d+)", text)
    if match:
        return f"{int(match.group(1))}{match.group(2)}"
    match = re.match(r"^(\d+)", text)
    return match.group(1) if match else ""


def parse_nvidia_smi_output(output: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits`."""
    gpus: list[GpuInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("index"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        name = parts[1]
        memory = re.search(r"(\d+)", parts[2])
        if not memory:
            continue
        arch = _normalize_cuda_arch(parts[3])
        if not arch:
            continue
        gpus.append(GpuInfo(index, name, int(memory.group(1)), arch))
    return gpus


def select_cuda_arch(report: PrereqReport, override: str | None = None) -> str | None:
    """The CUDA compute capability to build for: override, else the main GPU's."""
    if override:
        normalized = _normalize_cuda_arch(override)
        return normalized or str(override)
    for gpu in sorted(report.gpus, key=lambda g: g.index):
        arch = _normalize_cuda_arch(gpu.cuda_arch)
        if arch:
            return arch
    return None


def find_cuda_path() -> Path | None:
    """Locate a CUDA toolkit, preferring CUDA_PATH / CUDAToolkit_ROOT."""
    for name in ("CUDA_PATH", "CUDAToolkit_ROOT"):
        value = os.environ.get(name)
        if value and Path(value).is_dir():
            return Path(value)
    if is_windows():
        program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        base = program_files / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if base.is_dir():
            versions = [
                p for p in base.iterdir() if p.is_dir() and re.match(r"v\d", p.name)
            ]
            versions.sort(
                key=lambda p: tuple(int(x) for x in re.findall(r"\d+", p.name)),
                reverse=True,
            )
            if versions:
                return versions[0]
    else:
        for candidate in (Path("/usr/local/cuda"), Path("/opt/cuda")):
            if candidate.is_dir():
                return candidate
        base = Path("/usr/local")
        if base.is_dir():
            versions = [p for p in base.glob("cuda-*") if p.is_dir()]
            versions.sort(
                key=lambda p: tuple(int(x) for x in re.findall(r"\d+", p.name)),
                reverse=True,
            )
            if versions:
                return versions[0]
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parent.parent
    return None


def find_vcvars64() -> Path | None:
    """Locate Visual Studio's vcvars64.bat on Windows."""
    if not is_windows():
        return None
    override = os.environ.get("VCVARS64")
    if override and Path(override).is_file():
        return Path(override)
    program_files_x86 = Path(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    )
    vswhere = (
        program_files_x86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    )
    if vswhere.is_file():
        try:
            result = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                candidate = (
                    Path(result.stdout.strip())
                    / "VC"
                    / "Auxiliary"
                    / "Build"
                    / "vcvars64.bat"
                )
                if candidate.is_file():
                    return candidate
        except (OSError, subprocess.SubprocessError):
            pass
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    editions = ("Community", "Professional", "Enterprise", "BuildTools")
    years = ("2022", "2026", "2019", "2017")
    for base in (program_files_x86, program_files):
        for year in years:
            for edition in editions:
                candidate = (
                    base
                    / "Microsoft Visual Studio"
                    / year
                    / edition
                    / "VC"
                    / "Auxiliary"
                    / "Build"
                    / "vcvars64.bat"
                )
                if candidate.is_file():
                    return candidate
    return None


def _total_ram_mib() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size // (1024 * 1024))
    except (AttributeError, ValueError, OSError):
        pass
    if is_windows():
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys // (1024 * 1024))
        except Exception:
            pass
    return 0


def check_prerequisites(
    need_build: bool = True, require_gpu: bool = True
) -> PrereqReport:
    """Inspect Python, GPU, RAM and (when building) the CUDA/C++ toolchain."""
    report = PrereqReport(total_ram_mib=_total_ram_mib(), cpu_count=os.cpu_count() or 1)

    version = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    if sys.version_info >= (3, 10):
        report.add("python", "ok", version)
    else:
        report.add("python", "error", f"{version} (Python 3.10+ required)")

    if require_gpu:
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            report.add(
                "gpu", "error", "nvidia-smi not found (NVIDIA GPU and driver required)"
            )
        else:
            try:
                result = subprocess.run(
                    [
                        nvidia_smi,
                        "--query-gpu=index,name,memory.total,compute_cap",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                )
                gpus = (
                    parse_nvidia_smi_output(result.stdout)
                    if result.returncode == 0
                    else []
                )
                if gpus:
                    report.gpus = gpus
                    report.add(
                        "gpu",
                        "ok",
                        f"{gpus[0].name} ({gpus[0].vram_mib} MiB, sm_{gpus[0].cuda_arch})",
                    )
                else:
                    detail = (
                        result.stderr or result.stdout or "no GPUs reported"
                    ).strip()
                    report.add("gpu", "error", detail)
            except (OSError, subprocess.SubprocessError) as exc:
                report.add("gpu", "error", str(exc))
    else:
        report.add("gpu", "warn", "GPU check skipped")

    if need_build:
        cuda = find_cuda_path()
        if cuda:
            report.add("cuda", "ok", str(cuda))
        else:
            report.add("cuda", "error", "CUDA toolkit not found (set CUDA_PATH)")
        cmake = shutil.which("cmake")
        if cmake:
            report.add("cmake", "ok", cmake)
        else:
            report.add("cmake", "error", "cmake not found on PATH")
        ninja = shutil.which("ninja")
        if ninja:
            report.add("ninja", "ok", ninja)
        else:
            report.add("ninja", "error", "ninja not found on PATH")
        if is_windows():
            vcvars = find_vcvars64()
            if vcvars:
                report.add("vcvars", "ok", str(vcvars))
            else:
                report.add(
                    "vcvars",
                    "error",
                    "vcvars64.bat not found (install Visual Studio C++ tools)",
                )
    else:
        report.add("cuda", "warn", "build not needed")
    return report


def build_cuda_env(
    cuda_path: str | Path, base_env: dict[str, str] | None = None
) -> dict[str, str]:
    """Environment with CUDA's directories prepended for a build or launch."""
    cuda = Path(cuda_path)
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_PATH"] = str(cuda)
    env["CUDAToolkit_ROOT"] = str(cuda)

    if is_windows():
        candidates = [cuda / "bin" / "x64", cuda / "bin"]
        bin_dirs = [str(p) for p in candidates if p.is_dir()]
        if not bin_dirs:
            bin_dirs = [str(cuda / "bin")]
        old_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(bin_dirs + ([old_path] if old_path else []))
    else:
        lib_dirs = [str(p) for p in (cuda / "lib64",) if p.is_dir()]
        if not lib_dirs:
            lib_dirs = [str(cuda / "lib64")]
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            lib_dirs + ([old_ld] if old_ld else [])
        )
        bin_dir = str(cuda / "bin")
        old_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join([bin_dir] + ([old_path] if old_path else []))
    return env


def _config_model_path(pack_path: str | Path, config_path: str | Path) -> str:
    pack = Path(pack_path).resolve()
    config_dir = Path(config_path).resolve().parent
    try:
        return Path(os.path.relpath(pack, config_dir)).as_posix()
    except ValueError:
        return str(pack)


def _resolve_loop(loop_path: str | Path | bool | None) -> Path | None:
    if loop_path is None or loop_path is True:
        return None
    if loop_path is False:
        return None
    path = Path(loop_path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def build_config_dict(
    spec: ModelSpec,
    pack_path: str | Path,
    report: PrereqReport | None = None,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    loop_path: str | Path | bool | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> dict:
    """Build a v2 HosoHoso config that server/config.py accepts."""
    report = report or PrereqReport()
    max_context = spec.max_context or 8192
    vram = max((gpu.vram_mib for gpu in report.gpus), default=0)
    if vram >= 80000:
        target = 1048576
    elif vram >= 48000:
        target = 262144
    elif vram >= 24000:
        target = 131072
    elif vram >= 16000:
        target = 65536
    elif vram >= 12000:
        target = 32768
    elif vram >= 8000:
        target = 16384
    else:
        target = 8192
    if spec.experts_in_ram and report.total_ram_mib and report.total_ram_mib < 32768:
        target = min(target, 32768)
    context = max(1024, min(target, max_context))

    kv = "fp8" if spec.arch in ("deepseek41", "ernie55") else "int8"
    entry: dict = {
        "model": _config_model_path(pack_path, config_path),
        "alias": spec.id,
        "vision": "dynamic" if spec.has_vision else "off",
        "max-running": 1,
        "reasoning-effort": "medium",
        "fit-max-tokens": True,
    }
    if report.gpus:
        entry["gpu"] = "0"
    loop = _resolve_loop(loop_path)
    if loop is not None:
        entry["loop"] = str(loop)

    return {
        "version": 2,
        "server": {
            "host": host,
            "port": int(port),
            "request-lines": False,
        },
        "engine": {
            "max-context": context,
            "kv": kv,
        },
        "models": [entry],
    }


def _existing_config_model(config_path: Path) -> Path | None:
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        models = raw.get("models")
        if not isinstance(models, list) or not models:
            return None
        model = models[0].get("model")
        if not isinstance(model, str) or not model.strip():
            return None
        path = Path(os.path.expanduser(model))
        if not path.is_absolute():
            path = config_path.resolve().parent / path
        return path.resolve()
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def ensure_config(
    spec: ModelSpec,
    pack_path: str | Path,
    report: PrereqReport | None = None,
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    write_config: bool = True,
    loop_path: str | Path | bool | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    force: bool = False,
) -> tuple[Path | None, bool]:
    """Use an existing matching config, or write one when allowed.

    An existing config that serves a different pack is never clobbered unless force=True.
    Returns (config path or None, whether a file was written).
    """
    config = Path(config_path)
    pack = Path(pack_path).resolve()

    if config.is_file():
        existing_pack = _existing_config_model(config)
        if existing_pack == pack:
            return config, False
        if not force:
            return None, False
        if not write_config:
            return None, False
    elif not write_config:
        return None, False

    data = build_config_dict(
        spec,
        pack,
        report,
        config_path=config,
        loop_path=loop_path,
        host=host,
        port=port,
    )
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return config, True


def build_launch_command(
    exe: str | Path,
    pack_path: str | Path | None,
    config_path: str | Path | None = None,
    *,
    port: int | None = None,
    host: str | None = None,
    loop_path: str | Path | bool | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    """The `hosohoso serve` command for a config or a direct pack."""
    cmd = [str(exe), "serve"]
    if config_path is not None:
        cmd += ["--config", str(config_path)]
    else:
        if pack_path is None:
            raise ValueError("pack_path is required when config_path is not given")
        cmd.append(str(pack_path))
        loop = _resolve_loop(loop_path)
        if loop is not None:
            cmd += ["--loop", str(loop)]
    if port is not None:
        cmd += ["--port", str(port)]
    if host is not None:
        cmd += ["--host", host]
    if extra:
        cmd += list(extra)
    return cmd


def resolve_loop_path(loop_path: str | Path | bool | None) -> Path | None:
    """Resolve an explicit loop adapter, or auto-detect models/loop-adapter/mlx."""
    if loop_path is False:
        return None
    if loop_path is None or loop_path is True:
        candidate = ROOT / "models" / "loop-adapter" / "mlx"
        if candidate.is_dir():
            return candidate
        return None
    path = Path(loop_path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_dir():
        raise ValueError(f"loop adapter not found: {path}")
    return path


def download_pack(
    python_exe: str | Path,
    spec: ModelSpec,
    *,
    models_dir: str | Path | None = None,
) -> Path:
    """Return the model pack, downloading the default .hosohoso with Hugging Face."""
    directory = Path(models_dir) if models_dir is not None else ROOT / "models"
    directory.mkdir(parents=True, exist_ok=True)

    target = directory / spec.default_file if spec.default_file else None
    if target is not None and target.is_file():
        return target

    if spec.pack_url is None or spec.hf_repo is None or spec.default_file is None:
        guide = spec.guide or f"{spec.id}.md"
        raise RuntimeError(
            f"no published pack for {spec.id}; build one following docs/models/{guide}"
        )

    command: list[str]
    hf = Path(python_exe).parent / ("hf.exe" if is_windows() else "hf")
    hf_bin = str(hf) if hf.is_file() else shutil.which("hf")
    if hf_bin:
        command = [
            hf_bin,
            "download",
            spec.hf_repo,
            spec.default_file,
            "--local-dir",
            str(directory),
        ]
    else:
        code = (
            "import sys; from huggingface_hub import hf_hub_download; "
            "print(hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2], local_dir=sys.argv[3]))"
        )
        command = [
            str(python_exe),
            "-c",
            code,
            spec.hf_repo,
            spec.default_file,
            str(directory),
        ]
    subprocess.run(command, check=True)
    if target.is_file():
        return target
    for candidate in directory.rglob(spec.default_file):
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        f"download of {spec.hf_repo}/{spec.default_file} did not produce {target}"
    )


def _venv_has_pip(venv_python: Path) -> bool:
    return (
        subprocess.run(
            [str(venv_python), "-m", "pip", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def _pip_install(venv_python: Path) -> None:
    """Install requirements.txt into the venv, bootstrapping pip when uv or ensurepip is available."""
    if not _venv_has_pip(venv_python):
        bootstrapped = subprocess.run(
            [str(venv_python), "-m", "ensurepip", "--upgrade"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0 and _venv_has_pip(venv_python)
        if not bootstrapped:
            uv = shutil.which("uv")
            if uv:
                subprocess.run(
                    [
                        uv,
                        "pip",
                        "install",
                        "--python",
                        str(venv_python),
                        "-r",
                        str(REQUIREMENTS_PATH),
                    ],
                    check=True,
                )
                return
            subprocess.run(
                [str(venv_python), "-m", "ensurepip", "--upgrade"], check=True
            )
    subprocess.run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            str(REQUIREMENTS_PATH),
        ],
        check=True,
    )


def _install_requirements(venv_python: Path) -> None:
    if not REQUIREMENTS_PATH.is_file():
        return
    venv_root = Path(venv_python).parent.parent
    stamp = venv_root / ".hosohoso-requirements.sha256"
    digest = hashlib.sha256(REQUIREMENTS_PATH.read_bytes()).hexdigest()
    if stamp.is_file():
        try:
            if stamp.read_text(encoding="utf-8").strip() == digest:
                return
        except OSError:
            pass
    _pip_install(venv_python)
    if venv_root.is_dir():
        try:
            stamp.write_text(digest + "\n", encoding="utf-8")
        except OSError:
            pass


def ensure_venv(
    venv_dir: str | Path | None = None,
    python_exe: str | Path | None = None,
    *,
    install_requirements: bool = True,
) -> Path:
    """Create ROOT/.venv if needed and return its Python executable."""
    venv = Path(venv_dir) if venv_dir is not None else ROOT / ".venv"
    vpy = venv / ("Scripts/python.exe" if is_windows() else "bin/python")
    if not vpy.is_file():
        base = str(python_exe or sys.executable)
        subprocess.run([base, "-m", "venv", str(venv)], check=True)
        subprocess.run(
            [str(vpy), "-m", "pip", "--version"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    if install_requirements:
        _install_requirements(vpy)
    return vpy


def _engine_binary(explicit: str | Path | None = None) -> Path:
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_absolute() else (ROOT / path)
    return ROOT / "bin" / ("hosohoso.exe" if is_windows() else "hosohoso")


def build_engine(
    cuda_path: Path, arch: str, models: str = "all", build_dir: Path | None = None
) -> Path:
    """Configure and build the engine with CMake + Ninja."""
    build = Path(build_dir) if build_dir is not None else ROOT / "build-hoso"
    cmake = shutil.which("cmake") or "cmake"
    env = build_cuda_env(cuda_path)
    configure = [
        cmake,
        "-S",
        str(ROOT),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        f"-DHOSOHOSO_MODELS={models}",
    ]
    subprocess.run(configure, check=True, env=env)
    subprocess.run(
        [cmake, "--build", str(build), "-j", str(os.cpu_count() or 4)],
        check=True,
        env=env,
    )
    return _engine_binary()


def _print_report(report: PrereqReport) -> None:
    for item in report.items:
        mark = {"ok": "OK", "warn": "WARN", "error": "ERROR"}.get(
            item.status, item.status.upper()
        )
        print(f"[{mark}] {item.name}: {item.detail}", flush=True)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="model id from docs/models/models.json",
    )
    ap.add_argument(
        "--list-models", action="store_true", help="list the model catalog and exit"
    )
    ap.add_argument(
        "--check-only", action="store_true", help="check prerequisites and exit"
    )
    ap.add_argument(
        "--setup-only",
        action="store_true",
        help="prepare everything and exit without starting",
    )
    ap.add_argument(
        "--config", default=None, help="config file (default: hosohoso_config.json)"
    )
    ap.add_argument("--host", default=None, help="server bind address")
    ap.add_argument("--port", type=int, default=None, help="server port")
    ap.add_argument(
        "--loop",
        nargs="?",
        const=True,
        default=None,
        help="loop adapter directory (default: auto-detect for Qwen4)",
    )
    ap.add_argument(
        "--no-loop",
        dest="loop",
        action="store_const",
        const=False,
        help="disable the loop adapter",
    )
    ap.add_argument(
        "--no-gpu",
        dest="require_gpu",
        action="store_false",
        help="skip the NVIDIA GPU prerequisite",
    )
    ap.add_argument("--build", action="store_true", help="force an engine build")
    ap.add_argument("--engine-bin", default=None, help="engine binary path")
    ap.add_argument("--models-dir", default=None, help="directory for model packs")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.list_models:
        for spec in load_model_catalog().values():
            pack = spec.default_file or f"build from docs/models/{spec.guide or ''}"
            print(f"{spec.id}\t{spec.arch}\t{pack}")
        return 0

    try:
        catalog = load_model_catalog()
        spec = resolve_model_spec(args.model, catalog)
    except (OSError, ValueError) as exc:
        print(f"setup: {exc}", file=sys.stderr)
        return 2

    engine = _engine_binary(args.engine_bin)
    need_build = bool(args.build or not engine.is_file())
    report = check_prerequisites(need_build=need_build, require_gpu=args.require_gpu)

    if args.check_only:
        _print_report(report)
        return 1 if report.has_errors else 0

    if report.has_errors:
        _print_report(report)
        print("setup: prerequisites are not met", file=sys.stderr)
        return 1
    _print_report(report)

    try:
        venv_python = ensure_venv(ROOT / ".venv", install_requirements=False)
        _install_requirements(venv_python)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"setup: Python environment failed: {exc}", file=sys.stderr)
        return 1

    cuda_path = find_cuda_path()
    if need_build:
        arch = select_cuda_arch(report) or ("120" if is_windows() else "89")
        if cuda_path is None:
            print("setup: CUDA toolkit not found", file=sys.stderr)
            return 1
        try:
            engine = build_engine(cuda_path, arch)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"setup: engine build failed: {exc}", file=sys.stderr)
            return 1

    models_dir = Path(args.models_dir) if args.models_dir else ROOT / "models"
    try:
        pack = download_pack(venv_python, spec, models_dir=models_dir)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        print(f"setup: {exc}", file=sys.stderr)
        return 1

    if args.loop is not None:
        loop_path = resolve_loop_path(args.loop)
    elif spec.id == "Qwen4-35B-A3B":
        loop_path = resolve_loop_path(None)
    else:
        loop_path = None

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    used, written = ensure_config(
        spec,
        pack,
        report,
        config_path=config_path,
        write_config=True,
        loop_path=loop_path,
        host=args.host or DEFAULT_HOST,
        port=args.port if args.port is not None else DEFAULT_PORT,
    )
    if used is not None:
        print(f"setup: {'wrote' if written else 'using'} config {used}", flush=True)
    else:
        print(
            f"setup: keeping existing config {config_path} (different model); using {pack}",
            flush=True,
        )

    if args.setup_only:
        print(f"setup: model {spec.id} ready at {pack}", flush=True)
        return 0

    launch_port = args.port
    launch_host = args.host
    if used is None and launch_port is None:
        launch_port = DEFAULT_PORT
    cmd = build_launch_command(
        engine,
        pack,
        used,
        port=launch_port,
        host=launch_host,
        loop_path=loop_path,
    )
    env = build_cuda_env(cuda_path) if cuda_path is not None else None
    print("setup:", " ".join(cmd), flush=True)
    try:
        result = subprocess.run(cmd, cwd=str(ROOT), env=env)
        return int(result.returncode)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print(f"setup: failed to start server: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
