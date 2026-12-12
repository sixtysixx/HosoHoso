"""Build the Ora-style calibration corpus for imatrix.

Sources are text the model is meant to serve: instruction following, coding
and shell work, structured reasoning. English only, no evaluation prompts
(checked by check_data.py).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "compression"
TARGET_BYTES = 600_000


def flatten(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    if isinstance(content, dict):
        text = content.get("text") or content.get("content")
        return text if isinstance(text, str) else ""
    return str(content or "")


def from_train_jsonl(path: Path) -> list[str]:
    rows: list[str] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = record.get("messages") or []
            chunks = [flatten(m.get("content")) for m in messages if isinstance(m, dict)]
            text = "\n\n".join(c for c in chunks if c.strip())
            if text.strip():
                rows.append(text.strip())
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-bytes", type=int, default=TARGET_BYTES)
    parser.add_argument("--out", default=str(DATA / "calibration.txt"))
    args = parser.parse_args()

    rows = from_train_jsonl(DATA / "train.jsonl")
    if not rows:
        raise SystemExit("no source rows: data/train.jsonl is missing or empty")

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    chosen: list[str] = []
    total = 0
    for row in rows:
        if total >= args.target_bytes:
            break
        chosen.append(row)
        total += len(row.encode("utf-8"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(chosen) + "\n", encoding="utf-8")

    manifest = {
        "sources": {"data/train.jsonl": len(chosen)},
        "bytes": out.stat().st_size,
        "rows": len(chosen),
        "seed": args.seed,
        "target_bytes": args.target_bytes,
        "words": len(re.findall(r"\w+", out.read_text(encoding="utf-8"))),
    }
    (DATA / "manifest.jsonl").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    (DATA / "plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
