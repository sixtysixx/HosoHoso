"""HTTP sampler for a HosoHoso OpenAI-compatible server.

One locked sampler for every baseline and compressed evaluation run: the
server applies the model's chat template, this module only fixes the request.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_MAX_NEW_TOKENS = 1024
ARC_MAX_NEW_TOKENS = 4096
REASONING_EFFORT = "high"
TEMPERATURE = 1.0


class SamplerError(RuntimeError):
    pass


def chat(
    messages: list[dict[str, str]],
    *,
    base_url: str = "http://127.0.0.1:8099",
    model: str = "inkling-abliterated-baseline",
    max_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    reasoning_effort: str = REASONING_EFFORT,
    seed: int | None = None,
    timeout: float = 1800.0,
    retries: int = 4,
    api_key: str | None = None,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
    }
    if seed is not None:
        body["seed"] = seed
    data = json.dumps(body).encode("utf-8")
    key = api_key or os.environ.get("HOSOHOSO_API_KEY")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    last: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            data=data,
            headers=headers,
        )
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            return {
                "content": message.get("content") or "",
                "reasoning": message.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"),
                "usage": payload.get("usage") or {},
                "seconds": time.time() - started,
            }
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                raise SamplerError(
                    f"request failed with HTTP {exc.code}: {exc.reason}"
                ) from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
        if attempt + 1 < retries:
            time.sleep(min(2**attempt, 20))
    raise SamplerError(f"request failed after {retries} attempts: {last}")


def generate(
    prompt: str,
    *,
    system: str | None = None,
    **kwargs,
) -> dict:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return chat(messages, **kwargs)


def health(base_url: str = "http://127.0.0.1:8099", timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(
        base_url.rstrip("/") + "/health", timeout=timeout
    ) as resp:
        return json.loads(resp.read().decode("utf-8"))
