"""Data pipeline for Inkling-2-Mini abliterated QLoRA pilot.

Sources with real assistant targets only:
- IF slice: allenai/tulu-3-sft-personas-instruction-following (English-filtered)
- Agentic slice: SWE-bench/SWE-smith-trajectories split=tool, resolved=True
- Replay: allenai/tulu-3-sft-mixture (seed 0 order, English-filtered)

UltraTerminal (harness-hub/UltraTerminal) is a Harbor RL task inventory:
no completions, and sampled rows are training_admissible=False /
usage=quarantine_only. It is NOT used as SFT rows; recorded in composition.json.

Contamination: drop rows sharing a 13-word shingle with IFEval prompts.
Length filter: total rendered chars <= 2500 (seq 512 pilot).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import datasets

HOST = Path("C:/Users/sixxx/Documents/development/inkling2mini-lora")
DATA_DIR = HOST / "data"
MAX_CHARS = 2500


def flatten(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict):
                if c.get("type") == "text" and c.get("text"):
                    parts.append(c["text"])
                elif c.get("text"):
                    parts.append(str(c["text"]))
            elif isinstance(c, str):
                parts.append(c)
        return "\n".join(parts)
    return str(content or "")


def shingles(text: str, n: int = 13) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def is_english(text: str) -> bool:
    try:
        from langdetect import detect_langs
        langs = detect_langs(text[:2000])
        return bool(langs) and langs[0].lang == "en" and langs[0].prob >= 0.9
    except Exception:
        return True


def clean_messages(raw) -> list[dict] | None:
    msgs = []
    for m in raw or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("system", "user", "assistant"):
            continue
        text = flatten(m.get("content", ""))
        if not text.strip():
            continue
        msgs.append({"role": role, "content": text})
    if not any(m["role"] == "assistant" for m in msgs):
        return None
    if not any(m["role"] == "user" for m in msgs):
        return None
    if sum(len(m["content"]) for m in msgs) > MAX_CHARS:
        return None
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--if-rows", type=int, default=320)
    ap.add_argument("--agentic-rows", type=int, default=250)
    ap.add_argument("--replay-rows", type=int, default=130)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Contamination set: IFEval prompts
    eval_shingles: set[str] = set()
    try:
        ifeval = datasets.load_dataset("google/IFEval", split="train", streaming=True)
        for row in ifeval:
            eval_shingles |= shingles(row.get("prompt", ""))
        print(f"IFEval contamination shingles: {len(eval_shingles)}")
    except Exception as e:
        print(f"WARNING: could not load IFEval for decontamination: {e}")

    seen: set[str] = set()
    rows: list[dict] = []
    composition: dict[str, int] = {}

    def try_add(msgs, source: str) -> bool:
        if msgs is None:
            return False
        user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
        if shingles(user_text) & eval_shingles:
            return False
        h = hashlib.sha256(user_text.encode()).hexdigest()
        if h in seen:
            return False
        seen.add(h)
        rows.append({"messages": msgs, "source": source})
        composition[source] = composition.get(source, 0) + 1
        return True

    # IF slice
    n = 0
    ds = datasets.load_dataset(
        "allenai/tulu-3-sft-personas-instruction-following", split="train", streaming=True
    )
    for item in ds:
        msgs = clean_messages(item.get("messages"))
        if msgs is None:
            continue
        user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
        if not is_english(user_text):
            continue
        if try_add(msgs, "tulu_if_personas"):
            n += 1
            if n >= args.if_rows:
                break
    print(f"IF slice: {n}")

    # Agentic slice: SWE-smith resolved trajectories
    n = 0
    ds = datasets.load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
    for item in ds:
        if not item.get("resolved"):
            continue
        msgs = clean_messages(item.get("messages"))
        if try_add(msgs, "swe_smith_tool"):
            n += 1
            if n >= args.agentic_rows:
                break
    print(f"Agentic slice: {n}")

    # Replay slice
    n = 0
    ds = datasets.load_dataset("allenai/tulu-3-sft-mixture", split="train", streaming=True)
    for item in ds:
        msgs = clean_messages(item.get("messages"))
        if msgs is None:
            continue
        user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
        if not is_english(user_text):
            continue
        if try_add(msgs, "tulu_replay"):
            n += 1
            if n >= args.replay_rows:
                break
    print(f"Replay slice: {n}")

    out = DATA_DIR / "train.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    total_chars = sum(len(m["content"]) for r in rows for m in r["messages"])
    plan = {
        "rows": len(rows),
        "composition": composition,
        "mean_chars": round(total_chars / max(len(rows), 1), 1),
        "max_seq_length": 512,
        "ultraterminal": "blocked_for_sft: task inventory, no completions; sampled rows training_admissible=False usage=quarantine_only",
        "paraphrases": "not_run_pilot",
        "contamination": "13-word shingle vs google/IFEval train prompts dropped",
    }
    (DATA_DIR / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    (DATA_DIR / "composition.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
