#!/usr/bin/env python3
"""Render external tool-call corpora into Qwen4-protocol {"text": ...} drop-in rows.

Accepts the shapes public function-calling corpora ship:
  * {"messages": [OpenAI-style {role, content, tool_calls?, tool_call_id?}], "tools": [...]}
  * {"conversations": [{"from": ..., "value": ...}], "system": str?, "tools": [...]}
Assistant turns may carry structured tool_calls or Qwen-style <tool_call> text; both
are re-rendered canonically by server.models.qwen4_encoding.Qwen4ChatEncoder so the
trained mechanics match what server/ parses at inference. ToolACE-style pseudo-call
values ("Name(arg=...)") are skipped and counted: that dialect needs a corpus-specific
adapter, not a format rewrite.

Output rows are {"text": ..., "source": ...} and drop straight into
data/benchmarks/finetune_sources/<preset>.jsonl for tools/HosoBench/benchmarks/finetune_presets.py.

Usage:
  python tools/HosoBench/benchmarks/render_qwen4_messages.py \
      --in data/corp/xlam.jsonl data/corp/mirror.jsonl \
      --out data/benchmarks/finetune_sources/tool_usage.jsonl \
      --max-records 20000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_finetune_data as mfd  # noqa: E402


def _load_encoder():
    """Load the pure-stdlib Qwen4 encoder without triggering server.models/__init__."""
    try:
        from server.models.qwen4_encoding import Qwen4ChatEncoder

        return Qwen4ChatEncoder
    except ImportError:
        import importlib.util

        path = REPO_ROOT / "server" / "models" / "qwen4_encoding.py"
        spec = importlib.util.spec_from_file_location("hosohoso_qwen4_encoding", path)
        module = importlib.util.module_from_spec(spec)
        # dataclass field introspection resolves cls.__module__ through sys.modules.
        sys.modules["hosohoso_qwen4_encoding"] = module
        spec.loader.exec_module(module)
        return module.Qwen4ChatEncoder


Qwen4ChatEncoder = _load_encoder()

ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "chatbot": "assistant",
    "system": "system",
    "developer": "system",
    "tool": "tool",
    "observation": "tool",
    "function": "tool",
}

_TOOL_CALL_REGION = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNCTION_BLOCK = re.compile(r"<function=\s*([^<>\n]+?)\s*>(.*?)</function>", re.S)
_PARAMETER = re.compile(
    r"<parameter=\s*([^<>\n]+?)\s*>\s*(.*?)\s*</parameter\s*>", re.S
)
# ToolACE-style pseudo-call marker: "[Name(arg=..." — not the Qwen protocol.
_PSEUDO_ARG = re.compile(r"\(\s*[^()]*=")


def split_tool_calls(value):
    """Split assistant text into (content, calls, pseudo).

    Qwen-style <tool_call> blocks (wrapped or bare <function=...>) become structured
    calls with raw-text parameter values, byte-faithful to the corpus. content is None
    when nothing remains outside the calls. pseudo marks ToolACE-style "Name(arg=...)"
    values, which are a different protocol and must not be re-rendered as Qwen4 calls.
    """
    text = str(value or "")
    if "<tool_call>" in text:
        regions = _TOOL_CALL_REGION.findall(text)
        remainder = _TOOL_CALL_REGION.sub(" ", text)
    elif "<function=" in text:
        regions = [text]
        remainder = _FUNCTION_BLOCK.sub(" ", text)
    else:
        stripped = text.strip()
        if stripped.startswith("[") and _PSEUDO_ARG.search(stripped):
            return None, [], True
        return (stripped or None), [], False
    calls = []
    for region in regions:
        for name, body in _FUNCTION_BLOCK.findall(region):
            args = {k.strip(): v for k, v in _PARAMETER.findall(body)}
            calls.append({"name": name.strip(), "arguments": args})
    remainder = remainder.strip()
    return (remainder or None), calls, False


def conversations_to_messages(rec: dict) -> list[dict]:
    """Map ShareGPT-style {from, value} turns (plus an optional system field)."""
    msgs: list[dict] = []
    system = rec.get("system")
    if isinstance(system, str) and system.strip():
        msgs.append({"role": "system", "content": system})
    for turn in rec.get("conversations") or []:
        if not isinstance(turn, dict):
            raise ValueError(f"conversation turn is not an object: {turn!r}")
        role = ROLE_MAP.get(str(turn.get("from", "")).lower())
        if role is None:
            raise ValueError(f"unknown conversation role: {turn.get('from')!r}")
        msgs.append({"role": role, "content": turn.get("value")})
    return msgs


def extract_record(rec: dict) -> tuple[list[dict], list[dict]]:
    """Return (messages, normalized tools) for a corpus record."""
    if isinstance(rec.get("tools"), str):
        rec = dict(rec)
        rec["tools"] = json.loads(rec["tools"])
    tools = mfd.normalize_tools(rec.get("tools") or [])
    messages = rec.get("messages")
    if isinstance(messages, list) and messages:
        return list(messages), tools
    conversations = rec.get("conversations")
    if isinstance(conversations, list) and conversations:
        return conversations_to_messages(rec), tools
    raise ValueError("record has neither 'messages' nor 'conversations'")


def _has_learnable_content(messages: list[dict]) -> bool:
    for m in messages:
        role = m.get("role")
        if role in ("user", "system"):
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                return True
            if isinstance(content, list) and content:
                return True
        elif role == "assistant":
            content = m.get("content")
            if m.get("tool_calls"):
                return True
            if isinstance(content, str) and content.strip():
                return True
            if isinstance(content, list) and content:
                return True
    return False


def record_to_text(
    encoder: Qwen4ChatEncoder, rec: dict, reasoning_effort: str
) -> tuple[str | None, str | None]:
    """Render one corpus record; returns (text, skip_reason). text is None when skipped."""
    messages, tools = extract_record(rec)
    if not _has_learnable_content(messages):
        return None, "empty_record"
    rendered: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError(f"message is not an object: {m!r}")
        role = m.get("role")
        if role == "assistant" and not m.get("tool_calls"):
            content, calls, pseudo = split_tool_calls(m.get("content"))
            if pseudo:
                return None, "pseudo_call_dialect"
            m = dict(m)
            m["content"] = content
            if calls:
                m["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in calls
                ]
        rendered.append(m)
    segments = encoder.encode(
        rendered, tools=tools or None, reasoning_effort=reasoning_effort
    )
    text = "".join(seg.text for seg in segments).strip()
    return (text or None), (None if text else "empty_text")


def run(args) -> dict:
    encoder = Qwen4ChatEncoder()
    seen: set[str] = set()
    skipped: Counter = Counter()
    rows: list[dict] = []
    sources: Counter = Counter()
    total = 0
    for in_path in args.in_files:
        path = Path(in_path)
        label = args.source or path.stem
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    if args.strict:
                        raise ValueError(
                            f"{path}:{lineno}: invalid JSON: {exc}"
                        ) from exc
                    skipped["bad_json"] += 1
                    continue
                if not isinstance(rec, dict):
                    if args.strict:
                        raise ValueError(f"{path}:{lineno}: expected JSON object")
                    skipped["not_object"] += 1
                    continue
                try:
                    text, reason = record_to_text(encoder, rec, args.reasoning_effort)
                except ValueError as exc:
                    if args.strict:
                        raise ValueError(f"{path}:{lineno}: {exc}") from exc
                    skipped["malformed"] += 1
                    continue
                if text is None:
                    skipped[reason or "unknown"] += 1
                    continue
                if text in seen:
                    skipped["duplicate"] += 1
                    continue
                if args.max_records and len(rows) >= args.max_records:
                    skipped["max_records"] += 1
                    continue
                seen.add(text)
                rows.append({"text": text, "source": label})
                sources[label] += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total": total,
        "written": len(rows),
        "sources": dict(sorted(sources.items())),
        "skipped": dict(sorted(skipped.items())),
        "out": str(out_path),
        "reasoning_effort": args.reasoning_effort,
    }
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Render external tool-call JSONL into Qwen4-protocol drop-in rows"
    )
    ap.add_argument(
        "--in",
        dest="in_files",
        nargs="+",
        required=True,
        help="input corpus JSONL file(s)",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="output drop-in JSONL (e.g. data/benchmarks/finetune_sources/tool_usage.jsonl)",
    )
    ap.add_argument(
        "--source",
        default=None,
        help="source label for every row (default: input file stem)",
    )
    ap.add_argument(
        "--max-records", type=int, default=0, help="cap written rows (0 = unlimited)"
    )
    ap.add_argument(
        "--reasoning-effort", choices=["xhigh", "high", "low", "off"], default="high"
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="raise on the first bad record instead of counting skips",
    )
    args = ap.parse_args(argv)
    summary = run(args)
    print("QWEN4_MESSAGES_DONE " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
