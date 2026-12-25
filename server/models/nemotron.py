"""The NemotronH / Nemotron-Labs-Cascade dialect.

The release ships a ChatML Jinja template with ``<|im_start|>`` / ``<|im_end|>`` turns,
``<think>...</think>`` reasoning, ``<tool_call><function=...>`` calls and ``<tool_response>``
results.  That is the Qwen template/tool shape with Nemotron's own history switch:
``truncate_history_thinking`` (false keeps earlier assistant reasoning).
"""

from __future__ import annotations

from server.models.qwen import Qwen


class Nemotron(Qwen):
    name = "nemotron"
    # Nemotron's template switches thinking with enable_thinking and history with truncate_history_thinking;
    # it has no reasoning_effort levels.
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        if "preserve_reasoning" in out:
            out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
