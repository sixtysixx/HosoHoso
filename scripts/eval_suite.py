"""Benchmark runners and official graders for the Ora-style compression pilot.

One process per benchmark: IFEval and IFBench both ship a module named
`evaluation_lib`, so their paths are put on sys.path one at a time.

    python scripts/eval_suite.py --bench ifeval --limit 20 --tag smoke
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "third_party"
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT / "scripts"))
import sampler_http  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sample_indices(n: int, limit: int | None, seed: int) -> list[int]:
    idx = list(range(n))
    if limit is not None and limit < n:
        rng = random.Random(seed)
        idx = sorted(rng.sample(idx, limit))
    return idx


def load_ifeval() -> tuple[list[dict], object]:
    base = THIRD / "google-research" / "instruction_following_eval"
    sys.path.insert(0, str(base.parent))
    evaluation_lib = importlib.import_module("instruction_following_eval.evaluation_lib")
    rows = evaluation_lib.read_prompt_list(base / "data" / "input_data.jsonl")
    return rows, evaluation_lib


def load_ifbench() -> tuple[list[dict], object]:
    base = THIRD / "IFBench"
    sys.path.insert(0, str(base))
    evaluation_lib = importlib.import_module("evaluation_lib")
    rows = evaluation_lib.read_prompt_list(base / "data" / "IFBench_test.jsonl")
    return rows, evaluation_lib


def load_mmlu_pro(limit: int | None, seed: int) -> list[dict]:
    import datasets

    ds = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = []
    for i, row in enumerate(ds):
        options = row["options"]
        letters = [chr(ord("A") + j) for j in range(len(options))]
        listing = "\n".join(f"{letter}. {opt}" for letter, opt in zip(letters, options))
        rows.append({
            "prompt": (
                "Answer the following multiple-choice question. Reply with only the "
                "single letter of the correct option.\n\n"
                f"Question: {row['question']}\n\nOptions:\n{listing}"
            ),
            "answer": row["answer"].strip().upper(),
            "category": row.get("category"),
        })
    return [rows[i] for i in sample_indices(len(rows), limit, seed)]


def load_arc(limit: int | None, seed: int) -> list[dict]:
    base = THIRD / "ARC-AGI-2" / "data" / "evaluation"
    files = sorted(base.glob("*.json"))
    rows = []
    for path in files:
        task = json.loads(path.read_text(encoding="utf-8"))
        examples = "\n".join(
            f"Example {i}:\ninput = {json.dumps(pair['input'])}\noutput = {json.dumps(pair['output'])}"
            for i, pair in enumerate(task["train"])
        )
        rows.append({
            "prompt": (
                "Solve this ARC-AGI grid transformation. Grids are lists of lists of digits 0-9.\n\n"
                f"{examples}\n\nTest input = {json.dumps(task['test'][0]['input'])}\n\n"
                "Reply with only a fenced JSON code block containing the output grid."
            ),
            "expected": task["test"][0]["output"],
            "task": path.stem,
        })
    return [rows[i] for i in sample_indices(len(rows), limit, seed)]


def parse_letter(text: str) -> str | None:
    text = text.strip()
    match = re.search(r"\b([A-J])\b", text.upper())
    return match.group(1) if match else None


def parse_grid(text: str) -> list | None:
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    candidates = blocks + [text]
    for candidate in candidates:
        try:
            value = json.loads(candidate.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and value and all(isinstance(r, list) for r in value):
            return value
    return None


def run_ifeval(args) -> dict:
    rows, lib = load_ifeval()
    items = []
    correct = 0
    for i in sample_indices(len(rows), args.limit, args.seed):
        row = rows[i]
        reply = sampler_http.generate(
            row.prompt, base_url=args.base_url, model=args.model,
            max_tokens=args.max_tokens, seed=args.seed,
        )
        graded = lib.test_instruction_following_strict(row, {row.prompt: reply["content"]})
        ok = bool(graded.follow_all_instructions)
        correct += ok
        items.append({"index": i, "prompt": row.prompt, "response": reply["content"],
                      "reasoning": reply["reasoning"], "correct": ok,
                      "seconds": reply["seconds"], "usage": reply["usage"]})
        print(f"[ifeval] {len(items)}/{args.limit or len(rows)} correct={correct}", flush=True)
    return {"bench": "ifeval", "correct": correct, "total": len(items), "items": items}


def run_ifbench(args) -> dict:
    rows, lib = load_ifbench()
    items = []
    strict_hits = loose_hits = 0
    for i in sample_indices(len(rows), args.limit, args.seed):
        row = rows[i]
        reply = sampler_http.generate(
            row.prompt, base_url=args.base_url, model=args.model,
            max_tokens=args.max_tokens, seed=args.seed,
        )
        responses = {row.prompt: reply["content"]}
        strict = lib.test_instruction_following_strict(row, responses)
        loose = lib.test_instruction_following_loose(row, responses)
        strict_hits += bool(strict.follow_all_instructions)
        loose_hits += bool(loose.follow_all_instructions)
        items.append({"index": i, "prompt": row.prompt, "response": reply["content"],
                      "reasoning": reply["reasoning"],
                      "strict": bool(strict.follow_all_instructions),
                      "loose": bool(loose.follow_all_instructions),
                      "seconds": reply["seconds"], "usage": reply["usage"]})
        print(f"[ifbench] {len(items)} strict={strict_hits} loose={loose_hits}", flush=True)
    return {"bench": "ifbench", "strict_correct": strict_hits, "loose_correct": loose_hits,
            "total": len(items), "items": items}


def run_mmlu(args) -> dict:
    rows = load_mmlu_pro(args.limit, args.seed)
    items = []
    correct = 0
    for i, row in enumerate(rows):
        reply = sampler_http.generate(
            row["prompt"], base_url=args.base_url, model=args.model,
            max_tokens=args.max_tokens, seed=args.seed,
        )
        picked = parse_letter(reply["content"])
        ok = picked == row["answer"]
        correct += ok
        items.append({"index": i, "answer": row["answer"], "picked": picked,
                      "correct": ok, "response": reply["content"],
                      "reasoning": reply["reasoning"], "seconds": reply["seconds"]})
        print(f"[mmlu-pro] {i + 1}/{len(rows)} correct={correct}", flush=True)
    return {"bench": "mmlu_pro", "correct": correct, "total": len(items), "items": items}


def run_arc(args) -> dict:
    rows = load_arc(args.limit, args.seed)
    items = []
    correct = 0
    for i, row in enumerate(rows):
        attempts = []
        ok = False
        for attempt in range(2):
            reply = sampler_http.generate(
                row["prompt"], base_url=args.base_url, model=args.model,
                max_tokens=args.max_tokens, seed=args.seed + attempt,
            )
            grid = parse_grid(reply["content"])
            hit = grid == row["expected"]
            ok = ok or hit
            attempts.append({"attempt": attempt, "grid": grid, "correct": hit,
                             "response": reply["content"], "reasoning": reply["reasoning"],
                             "seconds": reply["seconds"]})
            if hit:
                break
        correct += ok
        items.append({"index": i, "task": row["task"], "expected": row["expected"],
                      "correct": ok, "attempts": attempts})
        print(f"[arc] {i + 1}/{len(rows)} correct={correct}", flush=True)
    return {"bench": "arc_agi_2", "correct": correct, "total": len(items), "items": items}


RUNNERS = {
    "ifeval": (run_ifeval, "correct"),
    "ifbench": (run_ifbench, "loose_correct"),
    "mmlu_pro": (run_mmlu, "correct"),
    "arc_agi_2": (run_arc, "correct"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--model", default="inkling-abliterated-baseline")
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.bench == "arc_agi_2" and args.max_tokens == 1024:
        args.max_tokens = 4096

    runner, key = RUNNERS[args.bench]
    result = runner(args)
    result["tag"] = args.tag
    result["model"] = args.model
    result["seed"] = args.seed
    result["max_tokens"] = args.max_tokens
    result["accuracy"] = result[key] / result["total"] if result["total"] else 0.0
    result["wilson_95"] = wilson(result[key], result["total"])

    out = Path(args.out) if args.out else RESULTS / f"{args.tag}_{args.bench}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
