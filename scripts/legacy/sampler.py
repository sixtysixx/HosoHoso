"""Single-model, locked local sampler for Inkling-2-Mini (Unsloth).

Used for every baseline and final evaluation run. No sampling-parameter
drift between runs.
"""

from __future__ import annotations

import re
from typing import Any

import torch

DEFAULT_MAX_NEW_TOKENS = 1024
ARC_MAX_NEW_TOKENS = 4096
REASONING_EFFORT = 0.9
TEMPERATURE = 1.0

_CONTENT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", re.DOTALL
)


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    reasoning_effort: float = REASONING_EFFORT,
    add_generation_prompt: bool = True,
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=reasoning_effort,
    )


def extract_assistant_text(decoded: str) -> str:
    """Return the last assistant content_text block, discarding thinking."""
    # Keep only the assistant turn(s) after the last model header.
    if "<|message_model|>" in decoded:
        decoded = decoded.rsplit("<|message_model|>", 1)[-1]
    # Drop thinking blocks entirely.
    decoded = re.sub(
        r"<\|content_thinking\|>.*?(?:<\|end_message\|>|(?=<\|content_text\|>)|$)",
        "",
        decoded,
        flags=re.DOTALL,
    )
    matches = _CONTENT_RE.findall(decoded)
    if matches:
        return matches[-1].strip()
    # Fallback: strip known control tokens and return what remains.
    cleaned = re.sub(r"<\|[^|>]+\|>", "", decoded).strip()
    return cleaned


def generate_one(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    reasoning_effort: float = REASONING_EFFORT,
    do_sample: bool = True,
) -> str:
    prompt = render_prompt(
        tokenizer, messages, reasoning_effort=reasoning_effort
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    # Decode only the generated continuation so extraction is unambiguous.
    generated = output_ids[0, input_len:]
    decoded = tokenizer.decode(generated, skip_special_tokens=False)
    # Re-attach a synthetic model header so the extractor can use one path.
    return extract_assistant_text("<|message_model|>" + decoded)


def generate_batch(
    model: Any,
    tokenizer: Any,
    batch_messages: list[list[dict[str, str]]],
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    reasoning_effort: float = REASONING_EFFORT,
) -> list[str]:
    """Best-effort small batch; falls back to sequential on OOM."""
    if len(batch_messages) == 1:
        return [
            generate_one(
                model,
                tokenizer,
                batch_messages[0],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
        ]
    prompts = [
        render_prompt(tokenizer, m, reasoning_effort=reasoning_effort)
        for m in batch_messages
    ]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]
    try:
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return [
            generate_one(
                model,
                tokenizer,
                m,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            for m in batch_messages
        ]
    results: list[str] = []
    for row in output_ids:
        decoded = tokenizer.decode(row[input_len:], skip_special_tokens=False)
        results.append(extract_assistant_text("<|message_model|>" + decoded))
    return results
