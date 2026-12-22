#!/usr/bin/env python3
"""Evaluate a local OpenAI-compatible model on unified benchmark JSONL files.

Stdlib only. Each input line is a benchmark record:
  id, benchmark, source, source_url, task_type, prompt, choices, answer,
  answer_index, solution, metadata

Usage:
  python tools/benchmarks/run_benchmarks.py --model my-model \
      --datasets math500,mmlu_pro --limit 20
  python tools/benchmarks/run_benchmarks.py --model my-model --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_DATASET_DIR = "data/benchmarks/datasets"
DEFAULT_OUT = "data/benchmarks/results/eval.json"
UNSCORED_TYPES = {"long_context", "instruction_following", "code", "rubric"}


# --------------------------------------------------------------------------
# dataset loading
# --------------------------------------------------------------------------
def resolve_dataset_paths(datasets, dataset_dir):
    """Turn a comma-separated list of names/paths into existing JSONL paths."""
    paths = []
    if not datasets:
        directory = Path(dataset_dir)
        if directory.is_dir():
            paths = sorted(directory.glob("*.jsonl"))
        return paths
    for item in [s.strip() for s in datasets.split(",") if s.strip()]:
        candidate = Path(item)
        if candidate.is_file():
            paths.append(candidate)
            continue
        if not candidate.suffix:
            candidate = Path(dataset_dir) / (item + ".jsonl")
            if candidate.is_file():
                paths.append(candidate)
                continue
        named = Path(dataset_dir) / item
        if named.is_file():
            paths.append(named)
            continue
        raise FileNotFoundError(f"dataset not found: {item} (also tried {candidate} and {named})")
    return paths


def load_examples(paths):
    examples = []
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
                rec.setdefault("choices", None)
                rec.setdefault("answer", None)
                rec.setdefault("answer_index", None)
                rec.setdefault("solution", "")
                if "id" not in rec:
                    rec["id"] = f"{rec['benchmark']}:{lineno}"
                examples.append(rec)
    return examples


# --------------------------------------------------------------------------
# scoring helpers
# --------------------------------------------------------------------------
def extract_boxed(text):
    """Return the contents of the last \\boxed{...} with balanced braces."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    # Malformed/truncated model output: take the rest of the line after \boxed{.
    tail = text[i + 1:].splitlines()[0].strip().rstrip("$").strip()
    return tail or None


def normalize_math(text):
    if text is None:
        return ""
    s = str(text).strip()
    boxed = extract_boxed(s)
    if boxed is not None:
        s = boxed
    s = s.replace("$", "")
    s = s.replace("\u2212", "-")
    # convert \frac{a}{b} / \dfrac / \tfrac to (a)/(b)
    for _ in range(3):
        new = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\\boxed\s*", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle)\b", "", s)
    s = re.sub(r"\\(?:,|;|!|:|quad|qquad|\s)", "", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("~", " ")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    # Drop grouping parens around simple fractions: (\pi)/(2) -> \pi/2.
    s = re.sub(r"\(([^()]+)\)/\(([^()]+)\)", r"\1/\2", s)
    s = re.sub(r"\*\*|__", "", s)
    s = s.strip()
    s = re.sub(r"[\s]+", "", s)
    s = s.rstrip(".")
    return s.lower()


def _as_number(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def math_equal(pred, answer):
    a = normalize_math(answer)
    p = normalize_math(pred)
    if not a or not p:
        return False
    if a == p:
        return True
    na, np_ = _as_number(a), _as_number(p)
    if na is not None and np_ is not None:
        return abs(na - np_) <= 1e-6 * max(1.0, abs(na))
    # rational forms like (1)/(2) vs 0.5
    def frac_num(x):
        m = re.fullmatch(r"\(?(-?\d+)\)?/\(?(-?\d+)\)?", x)
        if m:
            den = float(m.group(2))
            return float(m.group(1)) / den if den else None
        return _as_number(x)
    fa, fp = frac_num(a), frac_num(p)
    if fa is not None and fp is not None:
        return abs(fa - fp) <= 1e-6 * max(1.0, abs(fa))
    return False


def extract_choice_letter(response):
    if not response:
        return None
    s = str(response).strip()
    boxed = extract_boxed(s)
    if boxed:
        m = re.search(r"\b([A-J])\b", boxed.upper())
        if m:
            return m.group(1)
    m = re.search(r"(?:answer|choice|option)[*`]*\s*(?:is|:|=)?[*`]*\s*[*`\(\[]*([A-J])(?:[*`\)\].:]|\b)", s, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\s*[*`\(\[]*([A-J])[*`\)\]]*(?:\s*[\.\):\-,]|\s|$)", s)
    if m:
        return m.group(1).upper()
    return None


def extract_final_math(response):
    if not response:
        return ""
    s = str(response)
    boxed = extract_boxed(s)
    if boxed is not None:
        return boxed
    # Markdown heading / bold label followed by the answer on the next line:
    # "## Answer\n\n$(3, \pi/2)$" or "**Final answer:** 42".
    m = re.search(
        r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?(?:final\s+)?answer(?:\*\*)?\s*:?[ \t]*\n+\s*([^\n]+)",
        s,
        re.I,
    )
    if m:
        line = m.group(1).strip().strip("*` ")
        if line:
            return line
    m = re.search(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*(.+)", s, re.I)
    if m:
        parts = m.group(1).strip().strip("*` ").splitlines()
        line = parts[0].strip() if parts else ""
        if line:
            return line
    lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else s.strip()


def normalize_short(text):
    s = str(text or "").strip().lower()
    s = extract_boxed(s) or s
    s = re.sub(r"[\s]+", " ", s)
    s = re.sub(r"[.,;:!?'\"()\[\]{}]+", "", s)
    return s.strip()


def _parse_tool_arguments(raw):
    """Parse tool-call arguments into a JSON object, or None when malformed."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
    return None


def normalize_tool_calls(raw):
    """Normalize OpenAI tool_calls into [{name, arguments}] or None when unparseable."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        return None
    calls = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            return None
        arguments = _parse_tool_arguments(fn.get("arguments"))
        if arguments is None:
            return None
        calls.append({"name": name, "arguments": arguments})
    return calls


def _message_tool_calls(data: dict):
    raw = data.get("tool_calls")
    if raw is not None:
        return raw
    message = data.get("message")
    if isinstance(message, dict) and message.get("tool_calls") is not None:
        return message["tool_calls"]
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                return message.get("tool_calls")
    return None


def parse_tool_calls_from_response(response):
    """Extract raw tool_calls from a message dict or JSON-encoded response."""
    if isinstance(response, dict):
        return _message_tool_calls(response)
    if isinstance(response, str):
        text = response.strip()
        if not text:
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(data, dict):
            return _message_tool_calls(data)
        if isinstance(data, list):
            return data
    return None


def expected_tool_calls(example):
    """Parse ground-truth tool calls from answer or metadata, or None when absent/unparseable."""
    raw = example.get("answer")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        metadata = example.get("metadata") if isinstance(example.get("metadata"), dict) else {}
        raw = metadata.get("ground_truth")
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return None
    calls = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        if "name" in item:
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name")
            arguments = fn.get("arguments")
            if not isinstance(name, str) or not name:
                return None
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError:
                    return None
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return None
            calls.append({"name": name, "arguments": arguments})
        else:
            # BFCL ground truth shape: [{"func_name": {"arg": value}}]
            for name, arguments in item.items():
                if not isinstance(name, str) or not name or not isinstance(arguments, dict):
                    return None
                calls.append({"name": name, "arguments": arguments})
    return calls


def _tool_args_match(predicted_args: dict, expected_args: dict) -> bool:
    """Match predicted tool arguments against exact or BFCL-style list-of-accepted-values ground truth."""
    if not isinstance(predicted_args, dict) or not isinstance(expected_args, dict):
        return False
    # Optional omitted args are allowed when BFCL lists "" as an accepted value.
    for key, exp_val in expected_args.items():
        if key not in predicted_args:
            if isinstance(exp_val, list) and any(v == "" or v is None for v in exp_val):
                continue
            return False
        pred_val = predicted_args[key]
        if pred_val == exp_val:
            continue
        if isinstance(exp_val, list) and pred_val in exp_val:
            continue
        return False
    for key in predicted_args:
        if key not in expected_args:
            return False
    return True


def _short_answer_match(pred: str, exp: str) -> bool:
    """Match short answers using equality or word-boundary containment (avoids '4' in '42')."""
    if not exp:
        return False
    if pred == exp:
        return True
    return re.search(rf"(?<!\w){re.escape(exp)}(?!\w)", pred) is not None


def score_example(example, response, tool_calls=None):
    """Return (score, detail) where score is 1, 0, or None."""
    task_type = example.get("task_type")
    answer = example.get("answer")
    if task_type == "tool_call":
        expected = expected_tool_calls(example)
        if expected is None:
            return None, {"reason": "no_ground_truth"}
        raw_calls = tool_calls if tool_calls is not None else parse_tool_calls_from_response(response)
        predicted = normalize_tool_calls(raw_calls)
        if predicted is None:
            return 0, {"reason": "unparseable_tool_calls", "expected": expected}
        matches = len(predicted) == len(expected) and all(
            p["name"] == e["name"] and _tool_args_match(p["arguments"], e["arguments"])
            for p, e in zip(predicted, expected)
        )
        return (1 if matches else 0), {"predicted": predicted, "expected": expected}
    if task_type in UNSCORED_TYPES:
        return None, {"reason": "unscored task_type"}
    if task_type == "multiple_choice":
        expected_idx = example.get("answer_index")
        if expected_idx is None and isinstance(answer, str) and re.fullmatch(r"\s*[A-J]\s*", answer, re.I):
            expected_idx = ord(answer.strip().upper()) - ord("A")
        if expected_idx is None:
            return None, {"reason": "no answer/answer_index"}
        letter = extract_choice_letter(response)
        if letter is None:
            return 0, {"predicted": None, "expected_index": expected_idx}
        pred_idx = ord(letter) - ord("A")
        return (1 if pred_idx == int(expected_idx) else 0), {"predicted": letter, "expected_index": int(expected_idx)}
    if task_type == "math":
        if answer is None or str(answer).strip() == "":
            return None, {"reason": "no answer"}
        pred = extract_final_math(response)
        ok = math_equal(pred, answer)
        return (1 if ok else 0), {"predicted": pred}
    if task_type == "short_answer":
        if answer is None or str(answer).strip() == "":
            return None, {"reason": "no answer"}
        exp = normalize_short(answer)
        pred = normalize_short(extract_boxed(str(response)) if extract_boxed(str(response)) is not None else response)
        if not exp:
            return None, {"reason": "empty normalized answer"}
        ok = _short_answer_match(pred, exp)
        return (1 if ok else 0), {"predicted": pred}
    # unknown task type: score only when an exact answer is present, else unscored
    if answer is not None and str(answer).strip():
        exp = normalize_short(answer)
        pred = normalize_short(response)
        if exp:
            return (1 if _short_answer_match(pred, exp) else 0), {"predicted": pred}
    return None, {"reason": f"unknown task_type {task_type!r}"}


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
def call_chat(base_url, model, prompt, api_key=None, max_tokens=1024, temperature=0.0, timeout=300, tools=None):
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        body["tools"] = [{"type": "function", "function": tool} for tool in tools]
        body["tool_choice"] = "auto"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        latency = time.monotonic() - started
        data = json.loads(raw)
        choice = data["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content")
        reasoning = message.get("reasoning_content")
        if content is None:
            content = choice.get("text") or ""
        tool_calls = message.get("tool_calls")
        return {"content": content, "reasoning_content": reasoning or "", "tool_calls": tool_calls,
                "latency_s": latency, "error": None}
    except Exception as exc:  # noqa: BLE001 - per-example failure must not abort the run
        latency = time.monotonic() - started
        detail = str(exc)
        if isinstance(exc, urllib.error.HTTPError):
            try:
                detail = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:500]}"
            except Exception:
                detail = f"HTTP {exc.code}: {exc.reason}"
            finally:
                exc.close()
        return {"content": "", "reasoning_content": "", "tool_calls": None, "latency_s": latency, "error": detail}


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def run_eval(args):
    paths = resolve_dataset_paths(args.datasets, args.dataset_dir)
    if not paths:
        raise FileNotFoundError(f"no benchmark JSONL files found in {args.dataset_dir}")
    examples = []
    for path in paths:
        path_examples = load_examples([path])
        if args.limit and args.limit > 0:
            path_examples = path_examples[: args.limit]
        examples.extend(path_examples)

    results = []
    for example in examples:
        metadata = example.get("metadata") if isinstance(example.get("metadata"), dict) else {}
        tools = metadata.get("tools") if isinstance(metadata.get("tools"), list) else None
        call = call_chat(
            args.base_url,
            args.model,
            example.get("prompt") or "",
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            tools=tools,
        )
        response = call["content"]
        error = call["error"]
        if error is not None:
            score, detail = None, {"reason": "request_error", "error": error}
        else:
            score, detail = score_example(example, response, tool_calls=call.get("tool_calls"))
        results.append({
            "id": example.get("id"),
            "benchmark": example.get("benchmark"),
            "source": example.get("source"),
            "task_type": example.get("task_type"),
            "answer": example.get("answer"),
            "answer_index": example.get("answer_index"),
            "response": response,
            "reasoning_content": call["reasoning_content"],
            "tool_calls": call.get("tool_calls"),
            "score": score,
            "detail": detail,
            "latency_s": round(call["latency_s"], 4),
            "error": error,
        })

    scored = [r for r in results if r["score"] is not None]
    correct = sum(1 for r in scored if r["score"] == 1)
    errors = sum(1 for r in results if r["error"] is not None)
    latencies = [r["latency_s"] for r in results if r["error"] is None]
    by_task = {}
    for r in results:
        bucket = by_task.setdefault(r["task_type"], {"total": 0, "scored": 0, "correct": 0})
        bucket["total"] += 1
        if r["score"] is not None:
            bucket["scored"] += 1
            bucket["correct"] += 1 if r["score"] == 1 else 0
    for bucket in by_task.values():
        bucket["accuracy"] = (bucket["correct"] / bucket["scored"]) if bucket["scored"] else None
    tool_bucket = by_task.get("tool_call")
    tool_call_accuracy = tool_bucket["accuracy"] if tool_bucket and tool_bucket["scored"] else None
    summary = {
        "total": len(results),
        "scored": len(scored),
        "unscored": len(results) - len(scored),
        "correct": correct,
        "accuracy": (correct / len(scored)) if scored else None,
        "errors": errors,
        "avg_latency_s": (sum(latencies) / len(latencies)) if latencies else None,
        "tool_call_accuracy": tool_call_accuracy,
        "by_task_type": by_task,
    }
    return {
        "model": args.model,
        "base_url": args.base_url,
        "datasets": [str(p) for p in paths],
        "summary": summary,
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a model on unified benchmark JSONL files.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--datasets", default=None, help="comma-separated benchmark names or JSONL paths")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true", help="print request count and first prompt without calling the server")
    args = parser.parse_args(argv)

    if args.dry_run:
        paths = resolve_dataset_paths(args.datasets, args.dataset_dir)
        examples = []
        for path in paths:
            path_examples = load_examples([path])
            if args.limit and args.limit > 0:
                path_examples = path_examples[: args.limit]
            examples.extend(path_examples)
        first = examples[0]["prompt"] if examples else ""
        print("DRY_RUN " + json.dumps({"requests": len(examples), "datasets": [str(p) for p in paths]}))
        print(first)
        return 0

    report = run_eval(args)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("EVAL_DONE " + json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
