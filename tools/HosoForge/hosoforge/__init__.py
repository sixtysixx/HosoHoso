"""hosoforge - convert dense transformer GGUF models into exact-reconstruction MoE GGUFs.

The package is CPU-only.  It mirrors HosoHoso's GGUF and qwen35moe conventions while
keeping every source tensor that is not an FFN projection untouched.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
