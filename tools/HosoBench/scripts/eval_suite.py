"""Benchmark runners and official graders for the Ora-style compression pilot.

One process per benchmark: IFEval and IFBench both ship a module named
`evaluation_lib`, so their paths are put on sys.path one at a time.

    python tools/HosoBench/scripts/eval_suite.py --bench ifeval --limit 20 --tag smoke
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[3]
THIRD = ROOT / "third_party"
RESULTS = ROOT / "results"
DATASETS_DIR = ROOT / "data" / "benchmarks" / "datasets"

sys.path.insert(0, str(ROOT / "tools" / "HosoBench" / "scripts"))
import eval_extended  # noqa: E402
import eval_helpers as eh  # noqa: E402
import sampler_http  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, shared with the summary report."""
    return eh.wilson(k, n, z)


def sample_indices(n: int, limit: int | None, seed: int) -> list[int]:
    idx = list(range(n))
    if limit is not None and limit < n:
        rng = random.Random(seed)
        idx = sorted(rng.sample(idx, limit))
    return idx


def _git_revision() -> str | None:
    """Return the current git commit hash, or None when git is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    rev = proc.stdout.strip()
    return rev or None


def load_ifeval() -> tuple[list[dict], object]:
    base = THIRD / "google-research" / "instruction_following_eval"
    sys.path.insert(0, str(base.parent))
    evaluation_lib = importlib.import_module(
        "instruction_following_eval.evaluation_lib"
    )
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
        rows.append(
            {
                "prompt": (
                    "Answer the following multiple-choice question. Reply with only the "
                    "single letter of the correct option.\n\n"
                    f"Question: {row['question']}\n\nOptions:\n{listing}"
                ),
                "answer": row["answer"].strip().upper(),
                "category": row.get("category"),
            }
        )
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
        rows.append(
            {
                "prompt": (
                    "Solve this ARC-AGI grid transformation. Grids are lists of lists of digits 0-9.\n\n"
                    f"{examples}\n\nTest input = {json.dumps(task['test'][0]['input'])}\n\n"
                    "Reply with only a fenced JSON code block containing the output grid."
                ),
                "expected": task["test"][0]["output"],
                "task": path.stem,
            }
        )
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
        if (
            isinstance(value, list)
            and value
            and all(isinstance(r, list) for r in value)
        ):
            return value
    return None


def run_ifeval(args) -> dict:
    rows, lib = load_ifeval()
    items = []
    correct = 0
    for i in sample_indices(len(rows), args.limit, args.seed):
        row = rows[i]
        reply = sampler_http.generate(
            row.prompt,
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        graded = lib.test_instruction_following_strict(
            row, {row.prompt: reply["content"]}
        )
        ok = bool(graded.follow_all_instructions)
        correct += ok
        items.append(
            {
                "index": i,
                "prompt": row.prompt,
                "response": reply["content"],
                "reasoning": reply["reasoning"],
                "correct": ok,
                "seconds": reply["seconds"],
                "usage": reply["usage"],
            }
        )
        print(
            f"[ifeval] {len(items)}/{args.limit or len(rows)} correct={correct}",
            flush=True,
        )
    return {"bench": "ifeval", "correct": correct, "total": len(items), "items": items}


def run_ifbench(args) -> dict:
    rows, lib = load_ifbench()
    items = []
    strict_hits = loose_hits = 0
    for i in sample_indices(len(rows), args.limit, args.seed):
        row = rows[i]
        reply = sampler_http.generate(
            row.prompt,
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        responses = {row.prompt: reply["content"]}
        strict = lib.test_instruction_following_strict(row, responses)
        loose = lib.test_instruction_following_loose(row, responses)
        strict_hits += bool(strict.follow_all_instructions)
        loose_hits += bool(loose.follow_all_instructions)
        items.append(
            {
                "index": i,
                "prompt": row.prompt,
                "response": reply["content"],
                "reasoning": reply["reasoning"],
                "strict": bool(strict.follow_all_instructions),
                "loose": bool(loose.follow_all_instructions),
                "seconds": reply["seconds"],
                "usage": reply["usage"],
            }
        )
        print(
            f"[ifbench] {len(items)} strict={strict_hits} loose={loose_hits}",
            flush=True,
        )
    return {
        "bench": "ifbench",
        "strict_correct": strict_hits,
        "loose_correct": loose_hits,
        "total": len(items),
        "items": items,
    }


def run_mmlu(args) -> dict:
    rows = load_mmlu_pro(args.limit, args.seed)
    items = []
    correct = 0
    for i, row in enumerate(rows):
        reply = sampler_http.generate(
            row["prompt"],
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        picked = parse_letter(reply["content"])
        ok = picked == row["answer"]
        correct += ok
        items.append(
            {
                "index": i,
                "answer": row["answer"],
                "picked": picked,
                "correct": ok,
                "response": reply["content"],
                "reasoning": reply["reasoning"],
                "seconds": reply["seconds"],
            }
        )
        print(f"[mmlu-pro] {i + 1}/{len(rows)} correct={correct}", flush=True)
    return {
        "bench": "mmlu_pro",
        "correct": correct,
        "total": len(items),
        "items": items,
    }


def run_arc(args) -> dict:
    rows = load_arc(args.limit, args.seed)
    items = []
    correct = 0
    for i, row in enumerate(rows):
        attempts = []
        ok = False
        for attempt in range(2):
            reply = sampler_http.generate(
                row["prompt"],
                base_url=args.base_url,
                model=args.model,
                max_tokens=args.max_tokens,
                seed=args.seed + attempt,
            )
            grid = parse_grid(reply["content"])
            hit = grid == row["expected"]
            ok = ok or hit
            attempts.append(
                {
                    "attempt": attempt,
                    "grid": grid,
                    "correct": hit,
                    "response": reply["content"],
                    "reasoning": reply["reasoning"],
                    "seconds": reply["seconds"],
                }
            )
            if hit:
                break
        correct += ok
        items.append(
            {
                "index": i,
                "task": row["task"],
                "expected": row["expected"],
                "correct": ok,
                "attempts": attempts,
            }
        )
        print(f"[arc] {i + 1}/{len(rows)} correct={correct}", flush=True)
    return {
        "bench": "arc_agi_2",
        "correct": correct,
        "total": len(items),
        "items": items,
    }


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_ifeval_jsonl(args) -> dict:
    """Grade data/benchmarks/datasets/ifeval.jsonl with the vendored strict/loose graders."""
    rows = _read_jsonl(DATASETS_DIR / "ifeval.jsonl")
    _, lib = load_ifeval()
    items = []
    strict_correct = 0
    loose_correct = 0
    for i in sample_indices(len(rows), args.limit, args.seed):
        row = rows[i]
        reply = sampler_http.generate(
            row["prompt"],
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        inp = lib.InputExample(
            key=row.get("key"),
            instruction_id_list=list(row.get("instruction_id_list") or []),
            prompt=row.get("prompt") or "",
            kwargs=list(row.get("kwargs") or []),
        )
        responses = {inp.prompt: reply["content"]}
        strict = lib.test_instruction_following_strict(inp, responses)
        loose = lib.test_instruction_following_loose(inp, responses)
        strict_ok = bool(strict.follow_all_instructions)
        loose_ok = bool(loose.follow_all_instructions)
        strict_correct += strict_ok
        loose_correct += loose_ok
        items.append(
            {
                "index": i,
                "id": row.get("id"),
                "prompt": inp.prompt,
                "response": reply["content"],
                "reasoning": reply["reasoning"],
                "strict": strict_ok,
                "loose": loose_ok,
                "strict_instructions": list(strict.follow_instruction_list),
                "loose_instructions": list(loose.follow_instruction_list),
                "seconds": reply["seconds"],
                "usage": reply["usage"],
            }
        )
        print(
            f"[ifeval_jsonl] {len(items)} strict={strict_correct} loose={loose_correct}",
            flush=True,
        )
    total = len(items)
    return {
        "bench": "ifeval_jsonl",
        "strict_correct": strict_correct,
        "loose_correct": loose_correct,
        "total": total,
        "strict_accuracy": strict_correct / total if total else 0.0,
        "loose_accuracy": loose_correct / total if total else 0.0,
        "strict_wilson_95": wilson(strict_correct, total),
        "loose_wilson_95": wilson(loose_correct, total),
        "items": items,
    }


def build_humaneval_program(example: dict, code: str) -> str:
    """Assemble the original prompt, generated code and the HumanEval test harness."""
    metadata = (
        example.get("metadata") if isinstance(example.get("metadata"), dict) else {}
    )
    raw_prompt = metadata.get("raw_prompt")
    if not isinstance(raw_prompt, str) or not raw_prompt:
        raw_prompt = example.get("prompt") or ""
        marker = "\n\nComplete the function. Return only the Python code."
        if marker in raw_prompt:
            raw_prompt = raw_prompt.split(marker, 1)[0]
        if not raw_prompt.endswith("\n"):
            raw_prompt += "\n"
    test = metadata.get("test") or ""
    return raw_prompt + code + "\n\n" + test


def run_humaneval(args) -> dict:
    """Generate and execute HumanEval solutions in isolated subprocesses."""
    rows = _read_jsonl(DATASETS_DIR / "humaneval.jsonl")
    items = []
    correct = 0
    timeouts = 0
    errors = 0
    for i in sample_indices(len(rows), args.limit, args.seed):
        row = rows[i]
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        reply = sampler_http.generate(
            row["prompt"],
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        code = eh.extract_python_code(reply["content"])
        if not code:
            outcome = {
                "status": "error",
                "passed": False,
                "returncode": None,
                "stdout": "",
                "stderr": "no code extracted",
            }
        else:
            program = build_humaneval_program(row, code)
            outcome = eh.run_python_subprocess(
                program,
                timeout=float(getattr(args, "code_timeout", 15.0)),
                prefix="hosohoso-humaneval-",
            )
        if outcome["status"] == "timeout":
            timeouts += 1
        elif outcome["status"] == "error":
            errors += 1
        ok = bool(outcome["passed"])
        correct += ok
        items.append(
            {
                "index": i,
                "id": row.get("id"),
                "task_id": metadata.get("task_id"),
                "entry_point": metadata.get("entry_point"),
                "extracted_code": code,
                "passed": ok,
                "status": outcome["status"],
                "returncode": outcome.get("returncode"),
                "stdout": (outcome.get("stdout") or "")[:2000],
                "stderr": (outcome.get("stderr") or "")[:2000],
                "response": reply["content"],
                "reasoning": reply["reasoning"],
                "seconds": reply["seconds"],
                "usage": reply["usage"],
            }
        )
        print(
            f"[humaneval] {len(items)} passed={correct} timeouts={timeouts} errors={errors}",
            flush=True,
        )
    total = len(items)
    return {
        "bench": "humaneval",
        "correct": correct,
        "total": total,
        "pass_at_1": correct / total if total else 0.0,
        "timeouts": timeouts,
        "errors": errors,
        "items": items,
    }


RUNNERS = {
    "ifeval": (run_ifeval, "correct"),
    "ifbench": (run_ifbench, "loose_correct"),
    "mmlu_pro": (run_mmlu, "correct"),
    "arc_agi_2": (run_arc, "correct"),
    "ifeval_jsonl": (run_ifeval_jsonl, "strict_correct"),
    "humaneval": (run_humaneval, "correct"),
    **eval_extended.EXTENDED_RUNNERS,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--model", default="inkling-abliterated-baseline")
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument(
        "--api-key",
        default=None,
        help="bearer token for the model server (falls back to HOSOHOSO_API_KEY)",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--judge-base-url",
        default=None,
        help="optional OpenAI-compatible judge endpoint for judge-capable benches",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="optional judge model id (falls back to deterministic grading if unset)",
    )
    parser.add_argument(
        "--judge-api-key",
        default=None,
        help="optional bearer token for the judge endpoint",
    )
    parser.add_argument(
        "--code-timeout",
        type=float,
        default=15.0,
        help="per-execution subprocess timeout in seconds for code benchmarks",
    )
    parser.add_argument(
        "--lcb-max-tests",
        type=int,
        default=20,
        help="maximum test cases executed per LiveCodeBench problem",
    )
    args = parser.parse_args()

    if args.api_key:
        os.environ["HOSOHOSO_API_KEY"] = args.api_key

    if args.bench == "arc_agi_2" and args.max_tokens == 1024:
        args.max_tokens = 4096

    runner, key = RUNNERS[args.bench]
    result = runner(args)
    result["tag"] = args.tag
    result["model"] = args.model
    result["seed"] = args.seed
    result["max_tokens"] = args.max_tokens
    result["temperature"] = sampler_http.TEMPERATURE
    result["reasoning_effort"] = sampler_http.REASONING_EFFORT
    j_url, j_model, _ = eh.judge_config(args)
    result["judge_configured"] = bool(j_url and j_model)
    result["judge_model"] = j_model if (j_url and j_model) else None
    result["git_revision"] = _git_revision()
    if result.get("scored") is False:
        print(
            f"[{args.bench}] unscored payload: accuracy and Wilson interval are not reported",
            flush=True,
        )
    else:
        result["accuracy"] = result[key] / result["total"] if result["total"] else 0.0
        result["wilson_95"] = wilson(result[key], result["total"])

    out = Path(args.out) if args.out else RESULTS / f"{args.tag}_{args.bench}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "items"}, indent=2))
    if result.get("skipped"):
        print(
            f"[{args.bench}] skipped: {result.get('skip_reason', 'unavailable')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
