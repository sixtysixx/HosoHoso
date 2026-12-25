#!/usr/bin/env python3
"""Build domain fine-tuning datasets and DistillKit configs for Qwen4.

Presets live in ``configs/finetune_presets.json``. Each preset selects unified
benchmark JSONL files (with optional metadata filters and external domain
files), renders records with Qwen4's chat/tool protocol, writes train/val
JSONL plus ``recipe.json``, and emits a runnable DistillKit YAML config.

Examples:
  python tools/HosoBench/benchmarks/finetune_presets.py --list
  python tools/HosoBench/benchmarks/finetune_presets.py --presets coding --out-dir data/benchmarks/finetune/coding
  python tools/HosoBench/benchmarks/finetune_presets.py --mix coding:0.5,tool_usage:0.3,reasoning:0.2 \
      --out-dir data/benchmarks/finetune/coding_tools_reasoning
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_finetune_data as mfd  # noqa: E402

DEFAULT_MANIFEST = ROOT / "configs" / "finetune_presets.json"
DEFAULT_IN_DIR = ROOT / "data" / "benchmarks" / "datasets"
DEFAULT_OUT_ROOT = ROOT / "data" / "benchmarks" / "finetune"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("presets"), dict):
        raise ValueError(f"invalid preset manifest: {p}")
    return data


def parse_selection(args, manifest: dict) -> list[tuple[str, float]]:
    presets = manifest["presets"]
    if args.mix:
        pairs = []
        for item in args.mix.split(","):
            item = item.strip()
            if not item:
                continue
            if ":" in item:
                name, weight = item.split(":", 1)
                pairs.append((name.strip(), float(weight)))
            else:
                pairs.append((item, 1.0))
    else:
        names = [n.strip() for n in (args.presets or "").split(",") if n.strip()]
        weights = [w.strip() for w in (args.weights or "").split(",") if w.strip()]
        if weights and len(weights) != len(names):
            raise SystemExit("--weights must have one value per --presets entry")
        pairs = [
            (name, float(weights[i]) if weights else 1.0)
            for i, name in enumerate(names)
        ]
    if not pairs:
        raise SystemExit("select at least one preset with --presets or --mix")
    seen = set()
    out = []
    for name, weight in pairs:
        if name not in presets:
            raise SystemExit(
                f"unknown preset: {name} (choose from: {', '.join(sorted(presets))})"
            )
        if name in seen:
            raise SystemExit(f"duplicate preset in selection: {name}")
        if weight <= 0:
            raise SystemExit(f"preset weight must be positive: {name}={weight}")
        seen.add(name)
        out.append((name, weight))
    return out


def field_values(rec: dict, field: str) -> list[str]:
    cur = rec
    for part in field.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return []
    if cur is None:
        return []
    if isinstance(cur, (list, tuple, set)):
        return [str(v) for v in cur]
    return [str(cur)]


def record_matches(rec: dict, filters: list[dict] | None) -> bool:
    for spec in filters or []:
        fields = spec.get("fields") or ([spec["field"]] if spec.get("field") else [])
        values = [v.lower() for f in fields for v in field_values(rec, f)]
        if "contains_any" in spec:
            needles = [str(n).lower() for n in spec["contains_any"]]
            if not any(n in v for v in values for n in needles):
                return False
        if "contains_all" in spec:
            needles = [str(n).lower() for n in spec["contains_all"]]
            if not all(any(n in v for v in values) for n in needles):
                return False
        if "equals" in spec:
            if not any(v == str(spec["equals"]).lower() for v in values):
                return False
        if "in" in spec:
            allowed = {str(x).lower() for x in spec["in"]}
            if not any(v in allowed for v in values):
                return False
    return True


def resolve_source_path(spec: dict, in_dir: Path) -> Path:
    if spec.get("path"):
        p = Path(spec["path"])
        if not p.is_absolute():
            p = ROOT / p
        return p
    name = spec.get("benchmark") or spec.get("dataset")
    if not name:
        raise ValueError(f"source needs benchmark or path: {spec}")
    p = Path(name)
    if p.suffix == ".jsonl" and p.is_file():
        return p
    return Path(in_dir) / (name if name.endswith(".jsonl") else name + ".jsonl")


def source_label(spec: dict) -> str:
    return str(
        spec.get("benchmark") or spec.get("path") or spec.get("dataset") or "source"
    )


def weighted_interleave(
    groups: list[list], weights: list[float], seed: int = 0, limit: int = 0
) -> list:
    """Smooth weighted round-robin over groups; preserves weights when limited."""
    if not groups:
        return []
    if len(groups) != len(weights):
        raise ValueError("groups and weights length mismatch")
    if any(w <= 0 for w in weights):
        raise ValueError("weights must be positive")
    rng = random.Random(seed)
    queues = []
    for group in groups:
        items = list(group)
        rng.shuffle(items)
        queues.append(items)
    active = [i for i, q in enumerate(queues) if q]
    current = [0.0] * len(queues)
    out = []
    while active and (limit <= 0 or len(out) < limit):
        total = sum(weights[i] for i in active)
        for i in active:
            current[i] += weights[i]
        best = max(active, key=lambda i: current[i])
        out.append(queues[best].pop(0))
        current[best] -= total
        if not queues[best]:
            active.remove(best)
    return out


def balance_mc_record(rec: dict, position: int, source: str = "") -> dict:
    """Move a multiple-choice correct answer to ``position`` and rebuild the prompt."""
    choices = [str(c) for c in rec.get("choices") or []]
    if not choices or rec.get("answer_index") is None:
        return rec
    try:
        correct_idx = int(rec["answer_index"])
    except (TypeError, ValueError):
        return rec
    prompt = str(rec.get("prompt") or "")
    if not (0 <= correct_idx < len(choices)) or "\n\nA. " not in prompt:
        return rec
    target = position % len(choices)
    correct = choices[correct_idx]
    others = [c for i, c in enumerate(choices) if i != correct_idx]
    rng = random.Random(f"{source}:{rec.get('id', '')}")
    rng.shuffle(others)
    shuffled: list[str] = []
    other_iter = iter(others)
    for pos in range(len(choices)):
        shuffled.append(correct if pos == target else next(other_iter))
    stem = prompt.split("\n\nA. ", 1)[0].rstrip()
    out = dict(rec)
    out["choices"] = shuffled
    out["answer_index"] = target
    out["answer"] = LETTERS[target]
    out["prompt"] = (
        stem
        + "\n\n"
        + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(shuffled))
        + "\n\nAnswer with the letter of the correct choice."
    )
    return out


def select_preset_items(
    name: str,
    preset: dict,
    in_dir: Path,
    *,
    include_eval_only: bool = False,
    max_per_source: int = 0,
    max_records: int = 0,
    seed: int = 0,
    fmt: str | None = None,
) -> tuple[list[tuple[dict, str]], dict]:
    groups: list[list[tuple[dict, str]]] = []
    source_weights: list[float] = []
    source_stats: list[dict] = []
    skipped: Counter = Counter()
    fmt = fmt or preset.get("format") or "qwen4"
    for spec in preset.get("sources") or []:
        label = source_label(spec)
        path = resolve_source_path(spec, in_dir)
        stat = {
            "source": label,
            "path": _portable_path(path),
            "weight": float(spec.get("weight", 1.0)),
            "matched": 0,
            "selected": 0,
        }
        if not path.is_file():
            if spec.get("optional"):
                skipped["missing_optional_source"] += 1
                stat["skipped"] = "missing_optional_source"
                source_stats.append(stat)
                continue
            raise FileNotFoundError(f"preset {name}: source not found: {path}")
        records = mfd.load_records([path])
        excluded = {str(x) for x in spec.get("exclude_ids") or []}
        balance_answers = bool(spec.get("balance_answers"))
        balance_position = 0
        selected: list[tuple[dict, str]] = []
        seen_text: set[str] = set()
        for rec in records:
            if str(rec.get("id") or "") in excluded:
                skipped["excluded_id"] += 1
                continue
            if not record_matches(rec, spec.get("filters")):
                skipped["filtered_out"] += 1
                continue
            stat["matched"] += 1
            # External files may already contain rendered {"text": ...} rows.
            raw_text = rec.get("text")
            if (
                isinstance(raw_text, str)
                and raw_text.strip()
                and not rec.get("prompt")
                and rec.get("answer") is None
            ):
                text = raw_text.strip()
            else:
                if not include_eval_only and mfd.is_eval_only(rec):
                    skipped[
                        "eval_only_task_type"
                        if rec.get("task_type") in mfd.EVAL_ONLY_TYPES
                        else "missing_answer"
                    ] += 1
                    continue
                if balance_answers:
                    rec = balance_mc_record(rec, balance_position, label)
                    balance_position += 1
                text = mfd.render_text(rec, fmt=fmt)
            if not text.strip():
                skipped["empty_text"] += 1
                continue
            if text in seen_text:
                skipped["duplicate"] += 1
                continue
            seen_text.add(text)
            rec = dict(rec)
            rec["_preset"] = name
            rec["_source"] = label
            selected.append((rec, text))
        if max_per_source and max_per_source > 0 and len(selected) > max_per_source:
            skipped["max_per_source"] += len(selected) - max_per_source
            selected = selected[:max_per_source]
        stat["selected"] = len(selected)
        source_stats.append(stat)
        if selected:
            groups.append(selected)
            source_weights.append(float(spec.get("weight", 1.0)))
    items = weighted_interleave(groups, source_weights, seed=seed, limit=max_records)
    return items, {"sources": source_stats, "skipped": dict(skipped)}


def _weighted_average(values: list[tuple[float, float]]) -> float:
    total = sum(w for _, w in values)
    return sum(v * w for v, w in values) / total if total else 0.0


def merge_config(
    manifest: dict,
    selection: list[tuple[str, float]],
    *,
    name: str,
    out_dir: Path,
    config_path: Path,
    model: str | None = None,
    output_dir: str | None = None,
    sequence_length: int | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    max_steps: int | None = None,
    learning_rate: float | None = None,
) -> dict:
    cfg = copy.deepcopy(manifest["defaults"])
    presets = manifest["presets"]
    selected = [(presets[n], w) for n, w in selection]

    # Sequence length and LoRA capacity take the largest requested value;
    # dropout is weighted by preset weight.
    cfg["sequence_length"] = max(
        int(p.get("sequence_length", cfg["sequence_length"])) for p, _ in selected
    )
    lora_values = [p.get("lora", {}) for p, _ in selected]
    cfg["lora"]["r"] = max(int(v.get("r", cfg["lora"]["r"])) for v in lora_values)
    cfg["lora"]["alpha"] = max(
        int(v.get("alpha", cfg["lora"]["alpha"])) for v in lora_values
    )
    cfg["lora"]["dropout"] = round(
        _weighted_average(
            [
                (float(v.get("dropout", cfg["lora"]["dropout"])), w)
                for (p, w), v in zip(selected, lora_values)
            ]
        ),
        6,
    )
    for key in ("enabled", "target_modules"):
        for v in lora_values:
            if key in v:
                cfg["lora"][key] = v[key]

    ta_values = [p.get("training_args", {}) for p, _ in selected]
    all_keys = []
    for v in ta_values:
        for key in v:
            if key not in all_keys:
                all_keys.append(key)
    for key in all_keys:
        vals = [(v[key], w) for (p, w), v in zip(selected, ta_values) if key in v]
        if not vals:
            continue
        base = vals[0][0]
        if isinstance(base, bool):
            cfg["training_args"][key] = any(bool(x) for x, _ in vals)
        elif isinstance(base, (int, float)):
            if key in ("learning_rate", "warmup_ratio", "weight_decay"):
                cfg["training_args"][key] = _weighted_average(
                    [(float(x), w) for x, w in vals]
                )
            else:
                cfg["training_args"][key] = max(x for x, _ in vals)
        else:
            cfg["training_args"][key] = vals[-1][0]

    cfg["model"] = model or manifest.get("model") or cfg["model"]
    cfg["output_dir"] = output_dir or f"qwen4-ft-{name}"
    cfg["train_file"] = _portable_path(out_dir / "train.jsonl")
    cfg["val_file"] = _portable_path(out_dir / "val.jsonl")
    if sequence_length is not None:
        cfg["sequence_length"] = int(sequence_length)
    if lora_r is not None:
        cfg["lora"]["r"] = int(lora_r)
        if lora_alpha is None:
            cfg["lora"]["alpha"] = int(lora_r) * 2
    if lora_alpha is not None:
        cfg["lora"]["alpha"] = int(lora_alpha)
    if max_steps is not None:
        cfg["training_args"]["max_steps"] = int(max_steps)
    if learning_rate is not None:
        cfg["training_args"]["learning_rate"] = float(learning_rate)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return cfg


def _portable_path(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def _selection_name(selection: list[tuple[str, float]]) -> str:
    names = [n for n, _ in selection]
    if len(names) == 1:
        return names[0]
    return "mixed-" + "-".join(names)


def build(args) -> dict:
    manifest = load_manifest(args.manifest)
    selection = parse_selection(args, manifest)
    name = _selection_name(selection)
    out_dir = (
        Path(args.out_dir).expanduser() if args.out_dir else DEFAULT_OUT_ROOT / name
    )
    config_path = (
        Path(args.config_out).expanduser()
        if args.config_out
        else out_dir / "distillkit.yaml"
    )
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    cfg = merge_config(
        manifest,
        selection,
        name=name,
        out_dir=out_dir,
        config_path=config_path,
        model=args.model,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
    )
    recipe = {
        "name": name,
        "presets": [
            {
                "name": n,
                "weight": w,
                "description": manifest["presets"][n].get("description", ""),
            }
            for n, w in selection
        ],
        "format": args.format
        or manifest["presets"][selection[0][0]].get("format", "qwen4"),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "out_dir": _portable_path(out_dir),
        "config": _portable_path(config_path),
        "model": cfg["model"],
        "config_only": bool(args.config_only),
    }
    if not args.config_only:
        in_dir = Path(args.in_dir).expanduser()
        if not in_dir.is_absolute():
            in_dir = (Path.cwd() / in_dir).resolve()
        preset_groups = []
        preset_weights = []
        preset_stats = []
        all_skipped: Counter = Counter()
        for preset_name, weight in selection:
            preset = manifest["presets"][preset_name]
            items, stats = select_preset_items(
                preset_name,
                preset,
                in_dir,
                include_eval_only=args.include_eval_only,
                max_per_source=args.max_per_source,
                max_records=0,
                seed=args.seed,
                fmt=args.format,
            )
            for k, v in stats["skipped"].items():
                all_skipped[k] += v
            preset_stats.append(
                {
                    "name": preset_name,
                    "weight": weight,
                    "items": len(items),
                    "sources": stats["sources"],
                    "skipped": stats["skipped"],
                }
            )
            if items:
                preset_groups.append(items)
                preset_weights.append(weight)
        if not preset_groups:
            raise SystemExit(
                f"no training records selected for {name}; check dataset files/filters or pass --config-only"
            )
        combined = weighted_interleave(
            preset_groups, preset_weights, seed=args.seed, limit=args.max_records
        )
        seen = set()
        deduped = []
        for rec, text in combined:
            if text in seen:
                all_skipped["duplicate"] += 1
                continue
            seen.add(text)
            deduped.append((rec, text))
        train, val = mfd.split_dataset(deduped, val_frac=args.val_frac, seed=args.seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        train_path = out_dir / "train.jsonl"
        val_path = out_dir / "val.jsonl"
        with open(train_path, "w", encoding="utf-8") as fh:
            for _rec, text in train:
                fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        with open(val_path, "w", encoding="utf-8") as fh:
            for _rec, text in val:
                fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        by_preset = Counter(rec.get("_preset") for rec, _ in deduped)
        by_source = Counter(
            f"{rec.get('_preset')}:{rec.get('_source')}" for rec, _ in deduped
        )
        recipe.update(
            {
                "train": len(train),
                "val": len(val),
                "total": len(deduped),
                "train_path": _portable_path(train_path),
                "val_path": _portable_path(val_path),
                "preset_stats": preset_stats,
                "by_preset": dict(sorted(by_preset.items())),
                "by_source": dict(sorted(by_source.items())),
                "skipped": dict(all_skipped),
            }
        )
        (out_dir / "recipe.json").write_text(
            json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "recipe.json").write_text(
            json.dumps(recipe, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return recipe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Qwen4 fine-tuning data/configs from domain presets."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--list", action="store_true", help="List available presets and exit"
    )
    parser.add_argument("--presets", help="comma-separated preset names")
    parser.add_argument("--weights", help="comma-separated weights matching --presets")
    parser.add_argument(
        "--mix", help="preset:weight,... mixture (alternative to --presets/--weights)"
    )
    parser.add_argument("--in-dir", default=str(DEFAULT_IN_DIR))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--config-out", default=None)
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Write config/recipe without reading datasets",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--max-per-source", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--format", choices=["plain", "chatml", "qwen4"], default=None)
    parser.add_argument("--include-eval-only", action="store_true")
    args = parser.parse_args(argv)
    if args.list:
        manifest = load_manifest(args.manifest)
        for name, preset in manifest["presets"].items():
            print(f"{name}\t{preset.get('description', '')}")
        return 0
    recipe = build(args)
    print("FINETUNE_PRESET_DONE " + json.dumps(recipe, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
