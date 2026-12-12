"""13-word shingle contamination check between the calibration corpus and eval prompts.

Asserts zero overlap for every prompt set that can be read locally; a set that
cannot be read is reported as blocked, never skipped silently.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "third_party"
N = 13


def shingles(text: str, n: int = N) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def ifeval_prompts() -> list[str]:
    path = THIRD / "google-research" / "instruction_following_eval" / "data" / "input_data.jsonl"
    return [json.loads(line)["prompt"] for line in path.open(encoding="utf-8")]


def ifbench_prompts() -> list[str]:
    path = THIRD / "IFBench" / "data" / "IFBench_test.jsonl"
    return [json.loads(line)["prompt"] for line in path.open(encoding="utf-8")]


def mmlu_prompts() -> list[str]:
    import datasets

    ds = datasets.load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    return [row["question"] for row in ds][:1000]


def arc_prompts() -> list[str]:
    base = THIRD / "ARC-AGI-2" / "data" / "evaluation"
    out = []
    for path in sorted(base.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        for pair in task["train"]:
            out.append(json.dumps(pair))
        out.append(json.dumps(task["test"][0]))
    return out


SETS = {
    "ifeval": ifeval_prompts,
    "ifbench": ifbench_prompts,
    "mmlu_pro_1000": mmlu_prompts,
    "arc_agi_2": arc_prompts,
    "terminal_bench_2_1": None,
}


def main() -> int:
    corpus = (ROOT / "data" / "compression" / "calibration.txt").read_text(encoding="utf-8")
    corpus_shingles = shingles(corpus)
    report: dict = {"corpus_bytes": len(corpus.encode("utf-8")), "corpus_shingles": len(corpus_shingles)}

    failed = False
    for name, loader in SETS.items():
        if loader is None:
            report[name] = {"status": "blocked", "reason": "no local prompt set (TB2.1 not runnable locally)"}
            continue
        try:
            prompts = loader()
        except Exception as exc:  # noqa: BLE001 - report, never substitute
            report[name] = {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}"}
            continue
        overlap = set()
        for prompt in prompts:
            overlap |= corpus_shingles & shingles(prompt)
        report[name] = {"status": "ok" if not overlap else "CONTAMINATED",
                        "prompts": len(prompts), "overlapping_shingles": len(overlap),
                        "examples": sorted(overlap)[:3]}
        failed = failed or bool(overlap)

    print(json.dumps(report, indent=2))
    (ROOT / "data" / "compression" / "contamination.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
