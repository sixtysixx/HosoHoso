#!/usr/bin/env python3
"""Build train/val JSONL ({"text": ...}) from unified benchmark JSONL files.

Stdlib only. Consumed by tools/HosoFinetune/train_knowledge.py.

Usage:
  python tools/HosoBench/benchmarks/make_finetune_data.py \
      --in-dir data/benchmarks/datasets --out-dir data/benchmarks/finetune \
      --benchmarks math500,mmlu_pro --format plain
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
DEFAULT_IN_DIR = "data/benchmarks/datasets"
DEFAULT_OUT_DIR = "data/benchmarks/finetune"
EVAL_ONLY_TYPES = {"instruction_following", "long_context"}


def discover_inputs(in_dir, benchmarks=None):
    directory = Path(in_dir)
    if benchmarks:
        paths = []
        for name in [s.strip() for s in benchmarks.split(",") if s.strip()]:
            candidate = Path(name)
            if candidate.is_file():
                paths.append(candidate)
                continue
            p = directory / (name if name.endswith(".jsonl") else name + ".jsonl")
            if not p.is_file():
                raise FileNotFoundError(f"benchmark file not found: {name} ({p})")
            paths.append(p)
        return paths
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.jsonl"))


def load_records(paths):
    records = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
                if not isinstance(rec, dict):
                    raise ValueError(f"{path}:{lineno}: expected JSON object")
                rec.setdefault("benchmark", Path(path).stem)
                rec.setdefault("task_type", "short_answer")
                rec.setdefault("prompt", "")
                rec.setdefault("answer", None)
                rec.setdefault("solution", "")
                rec["_input"] = Path(path).name
                records.append(rec)
    return records


def is_eval_only(rec):
    task_type = rec.get("task_type")
    if task_type in EVAL_ONLY_TYPES:
        return True
    if (rec.get("metadata") or {}).get("eval_only"):
        return True
    if task_type == "code" and str(rec.get("solution") or "").strip():
        return False
    answer = rec.get("answer")
    if answer is None or str(answer).strip() == "":
        return True
    return False


def _unwrap_single(values):
    """BFCL stores accepted argument values as lists; unwrap a single accepted value."""
    if isinstance(values, list) and len(values) == 1:
        return _unwrap_single(values[0])
    if isinstance(values, dict):
        return {k: _unwrap_single(v) for k, v in values.items()}
    if isinstance(values, list):
        return [_unwrap_single(v) for v in values]
    return values


def normalize_tool_calls(answer):
    """Parse a tool-call answer into ``[{"name": ..., "arguments": {...}}]``."""
    data = answer
    if isinstance(data, str):
        text = data.strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    calls = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if "name" in item and ("arguments" in item or "args" in item):
            name = item.get("name")
            args = item.get("arguments", item.get("args", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            calls.append({"name": str(name), "arguments": _unwrap_single(args)})
            continue
        for name, args in item.items():
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            calls.append({"name": str(name), "arguments": _unwrap_single(args)})
    return calls


_JSON_TYPES = {
    "dict": "object",
    "list": "array",
    "float": "number",
    "int": "integer",
    "str": "string",
    "bool": "boolean",
}


def _normalize_schema_types(node):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key == "type" and isinstance(value, str):
                out[key] = _JSON_TYPES.get(value.lower(), value)
            else:
                out[key] = _normalize_schema_types(value)
        return out
    if isinstance(node, list):
        return [_normalize_schema_types(v) for v in node]
    return node


def normalize_tools(tools):
    """Normalize tool schemas (BFCL uses dict/list type names) for Qwen4 rendering."""
    out = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if "function" in tool and isinstance(tool["function"], dict):
            fn = dict(tool["function"])
            if "parameters" in fn:
                fn["parameters"] = _normalize_schema_types(fn["parameters"])
            out.append({"type": "function", "function": fn})
        else:
            out.append(_normalize_schema_types(tool))
    return out


def build_parts(rec):
    """Return (user_content, assistant_content) for a record."""
    task_type = rec.get("task_type")
    prompt = str(rec.get("prompt") or "").strip()
    answer = rec.get("answer")
    answer = "" if answer is None else str(answer).strip()
    solution = str(rec.get("solution") or "").strip()

    if task_type == "multiple_choice":
        user = prompt
        assistant = ""
        if solution:
            assistant += f"Reasoning:\n{solution}\n\n"
        assistant += f"Answer: {answer}"
        return user, assistant
    if task_type == "math":
        user = f"Problem: {prompt}"
        assistant = ""
        if solution:
            assistant += f"Solution:\n{solution}\n\n"
        assistant += f"Final answer: {answer}"
        return user, assistant
    if task_type == "short_answer":
        return f"Question: {prompt}", f"Answer: {answer}"
    if task_type == "code":
        user = prompt
        assistant = solution if solution else answer
        return user, assistant
    if task_type == "tool_call":
        tools = normalize_tools((rec.get("metadata") or {}).get("tools") or [])
        user = prompt
        if tools:
            user += "\n\nAvailable tools:\n" + json.dumps(
                tools, ensure_ascii=False, indent=2
            )
        calls = normalize_tool_calls(answer)
        assistant = json.dumps(calls, ensure_ascii=False) if calls else answer
        return user, assistant
    user = prompt
    assistant = solution if solution else answer
    return user, assistant


def render_qwen4(rec, reasoning_effort=None):
    """Render one record with Qwen4's own chat/tool protocol.

    Direct-answer rows (no reasoning/solution text) default to reasoning_effort="off"
    so training never pairs "Reasoning effort is set to high." with an empty <think></think>.
    """
    try:
        from server.models.qwen4_encoding import Qwen4ChatEncoder
    except ImportError:
        root = str(Path(__file__).resolve().parents[3])
        if root not in sys.path:
            sys.path.insert(0, root)
        from server.models.qwen4_encoding import Qwen4ChatEncoder
    if reasoning_effort is None:
        has_reasoning = bool(str(rec.get("solution") or "").strip())
        reasoning_effort = "high" if has_reasoning else "off"
    encoder = Qwen4ChatEncoder()
    if rec.get("task_type") == "tool_call":
        prompt = str(rec.get("prompt") or "").strip()
        tools = normalize_tools((rec.get("metadata") or {}).get("tools") or [])
        calls = normalize_tool_calls(rec.get("answer"))
        messages = [{"role": "user", "content": prompt}]
        assistant = {"role": "assistant", "content": None}
        if calls:
            assistant["tool_calls"] = [
                {
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for call in calls
            ]
        else:
            assistant["content"] = str(rec.get("answer") or "")
        messages.append(assistant)
        segments = encoder.encode(
            messages, tools=tools, reasoning_effort=reasoning_effort
        )
    else:
        user, assistant = build_parts(rec)
        segments = encoder.encode(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            reasoning_effort=reasoning_effort,
        )
    return "".join(segment.text for segment in segments)


def render_text(rec, fmt="plain"):
    if fmt == "qwen4":
        return render_qwen4(rec)
    user, assistant = build_parts(rec)
    if fmt == "chatml":
        return (
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant}<|im_end|>"
        )
    task_type = rec.get("task_type")
    if task_type == "multiple_choice":
        return f"{user}\n\n{assistant}"
    if task_type == "math":
        return f"{user}\n\n{assistant}"
    if task_type == "short_answer":
        return f"{user}\n{assistant}"
    if task_type == "code":
        return f"{user}\n\nSolution:\n{assistant}" if assistant else user
    return f"{user}\n\n{assistant}" if assistant else user


def build_dataset(records, include_eval_only=False, max_per_benchmark=0, fmt="plain"):
    skipped = Counter()
    selected = []
    for rec in records:
        if not include_eval_only and is_eval_only(rec):
            if rec.get("task_type") in EVAL_ONLY_TYPES:
                skipped["eval_only_task_type"] += 1
            else:
                skipped["missing_answer"] += 1
            continue
        text = render_text(rec, fmt=fmt)
        if not text.strip():
            skipped["empty_text"] += 1
            continue
        selected.append((rec, text))

    if max_per_benchmark and max_per_benchmark > 0:
        counts = Counter()
        capped = []
        for rec, text in selected:
            key = rec.get("benchmark")
            if counts[key] >= max_per_benchmark:
                skipped["max_per_benchmark"] += 1
                continue
            counts[key] += 1
            capped.append((rec, text))
        selected = capped

    seen = set()
    deduped = []
    for rec, text in selected:
        if text in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(text)
        deduped.append((rec, text))
    return deduped, skipped


def split_dataset(deduped, val_frac=0.05, seed=0):
    if val_frac <= 0:
        return deduped, []
    rng = random.Random(seed)
    strata = defaultdict(list)
    for rec, text in deduped:
        strata[(rec.get("benchmark"), rec.get("task_type"))].append((rec, text))
    train, val = [], []
    for key in sorted(strata.keys(), key=lambda k: (str(k[0]), str(k[1]))):
        items = list(strata[key])
        rng.shuffle(items)
        n = len(items)
        if n < 2:
            train.extend(items)
            continue
        n_val = max(1, int(round(n * val_frac)))
        n_val = min(n_val, n - 1)
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    # deterministic ordering for stable outputs
    train.sort(key=lambda rt: rt[1])
    val.sort(key=lambda rt: rt[1])
    return train, val


def run(args):
    paths = discover_inputs(args.in_dir, args.benchmarks)
    if not paths:
        raise FileNotFoundError(f"no benchmark JSONL files found in {args.in_dir}")
    records = load_records(paths)
    deduped, skipped = build_dataset(
        records,
        include_eval_only=args.include_eval_only,
        max_per_benchmark=args.max_per_benchmark,
        fmt=args.format,
    )
    train, val = split_dataset(deduped, val_frac=args.val_frac, seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    with open(train_path, "w", encoding="utf-8") as fh:
        for _rec, text in train:
            fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as fh:
        for _rec, text in val:
            fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    sources = Counter()
    for rec, _text in deduped:
        sources[str(rec.get("benchmark"))] += 1
    summary = {
        "train": len(train),
        "val": len(val),
        "total": len(train) + len(val),
        "inputs": [str(p) for p in paths],
        "sources": dict(sorted(sources.items())),
        "skipped": dict(skipped),
        "format": args.format,
        "val_frac": args.val_frac,
        "seed": args.seed,
        "out_dir": str(out_dir),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build train/val fine-tune JSONL from benchmark JSONL."
    )
    parser.add_argument("--in-dir", default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--benchmarks", default=None, help="comma-separated benchmark names or paths"
    )
    parser.add_argument("--max-per-benchmark", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-eval-only", action="store_true")
    parser.add_argument(
        "--format", choices=["plain", "chatml", "qwen4"], default="plain"
    )
    args = parser.parse_args(argv)
    summary = run(args)
    print("FINETUNE_DATA_DONE " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
