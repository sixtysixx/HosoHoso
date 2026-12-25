#!/usr/bin/env python3
"""Build train/val JSONL corpora for knowledge-injection fine-tuning.

Combines local SFT parquet datasets (aya / sc2 / smoltalk) with chunked wiki
text into deduplicated, shuffled JSONL files:
    {"text": "...", "source": "aya|sc2|smoltalk|wiki"}

Usage:
  python tools/HosoFinetune/knowledge_data.py --out out/knowledge/data --max-per-source 5000 \
      --sft-root <dir containing aya/sc2/smoltalk parquet> --wiki calibration.txt [--vision]

pyarrow is imported lazily inside read_sft_source so --help and wiki-only runs
work on a bare interpreter; sources without pyarrow are skipped with a message.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

SFT_SOURCES = {
    "aya": ("aya", "data", "train-00000-of-00001.parquet"),
    "sc2": ("sc2", "data", "train-00000-of-00001.parquet"),
    "smoltalk": ("smoltalk", "data", "all", "test-00000-of-00001.parquet"),
}


def read_sft_source(path: str, kind: str, limit: int, vision: bool) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print(f"skip {kind}: pyarrow not installed")
        return []

    texts: list[str] = []
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256):
        for row in batch.to_pylist():
            if kind == "aya":
                text = f"{row.get('inputs') or ''}\n\n{row.get('targets') or ''}"
            elif kind == "sc2":
                text = f"{row.get('prompt') or ''}\n\n{row.get('response') or ''}"
            elif kind == "smoltalk":
                if vision:
                    content = "\n".join(
                        (m.get("content") or "")
                        if isinstance(m.get("content"), str)
                        else ""
                        for m in (row.get("messages") or [])
                    )
                    if not content:
                        continue
                    text = f"User: {content}\n\nAssistant:"
                else:
                    text = "\n".join(
                        f"{m.get('role')}: {m.get('content') or ''}"
                        for m in (row.get("messages") or [])
                    )
            else:
                raise ValueError(f"unknown SFT kind: {kind}")
            text = text.strip()
            if not text:
                continue
            texts.append(text)
            if limit > 0 and len(texts) >= limit:
                return texts
    return texts


def chunk_wiki(text: str, min_chars: int = 200, target_chars: int = 1000) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for para in text.split("\n\n"):
        para = para.strip()
        if len(para) < min_chars:
            continue
        buf = f"{buf}\n\n{para}" if buf else para
        if len(buf) >= target_chars:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def build(
    out_dir: str,
    sft_root: str | None,
    wiki_files: list[str],
    max_per_source: int,
    val_frac: float,
    seed: int,
    vision: bool,
) -> dict:
    seen: set[str] = set()
    train_records: list[dict] = []
    val_records: list[dict] = []
    source_counts: dict[str, int] = {}

    def add_source(label: str, texts: list[str]) -> None:
        recs: list[str] = []
        for t in texts:
            if not t or t in seen:
                continue
            seen.add(t)
            recs.append(t)
        if not recs:
            return
        random.Random(seed).shuffle(recs)
        n_val = max(1, round(len(recs) * val_frac)) if len(recs) > 1 else 0
        for t in recs[:n_val]:
            val_records.append({"text": t, "source": label})
        for t in recs[n_val:]:
            train_records.append({"text": t, "source": label})
        source_counts[label] = source_counts.get(label, 0) + len(recs)

    if sft_root:
        for kind, parts in SFT_SOURCES.items():
            path = os.path.join(sft_root, *parts)
            if not os.path.isfile(path):
                print(f"skip {kind}: {path} not found")
                continue
            add_source(kind, read_sft_source(path, kind, max_per_source, vision))

    wiki_texts: list[str] = []
    for wf in wiki_files:
        if not os.path.isfile(wf):
            print(f"skip wiki: {wf} not found")
            continue
        with open(wf, encoding="utf-8", errors="replace") as f:
            wiki_texts.extend(chunk_wiki(f.read()))
    add_source("wiki", wiki_texts)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train.jsonl"), "w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "val.jsonl"), "w", encoding="utf-8") as f:
        for rec in val_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if not train_records:
        print("error: no training records built", file=sys.stderr)
        sys.exit(1)

    return {
        "train": len(train_records),
        "val": len(val_records),
        "sources": source_counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build train/val JSONL from SFT parquet + wiki text"
    )
    ap.add_argument(
        "--out", required=True, help="output dir (writes train.jsonl / val.jsonl)"
    )
    ap.add_argument(
        "--sft-root",
        default=None,
        help="root dir of aya/sc2/smoltalk parquet data (omit to use wiki only)",
    )
    ap.add_argument(
        "--wiki",
        nargs="+",
        default=["calibration.txt", "wiki.train.tokens"],
        help="wiki text files to chunk",
    )
    ap.add_argument(
        "--max-per-source",
        type=int,
        default=5000,
        help="max records per SFT source (0 = unlimited)",
    )
    ap.add_argument(
        "--val-frac", type=float, default=0.02, help="validation fraction per source"
    )
    ap.add_argument("--seed", type=int, default=0, help="shuffle seed")
    ap.add_argument(
        "--vision",
        action="store_true",
        help="format SFT records for vision fine-tuning (User:/Assistant: only)",
    )
    args = ap.parse_args()
    summary = build(
        args.out,
        args.sft_root,
        args.wiki,
        args.max_per_source,
        args.val_frac,
        args.seed,
        args.vision,
    )
    print("DATA_DONE " + json.dumps(summary))


if __name__ == "__main__":
    main()
