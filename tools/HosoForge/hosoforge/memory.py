"""Peak memory tracking for streaming conversion runs."""

from __future__ import annotations

import contextlib
import typing as t


def _rss_bytes() -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    try:
        import resource  # type: ignore

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss if rss > 1 << 20 else rss * 1024
    except Exception:
        pass
    return 0


class MemoryTracker:
    """Tracks process RSS and the largest live FFN layer buffer requested."""

    def __init__(self) -> None:
        self.peak_rss_bytes = _rss_bytes()
        self.peak_live_ffn_bytes = 0
        self.live_layers: list[int] = []
        self.max_concurrent_layers = 0
        self._live_ffn = 0

    def sample(self) -> None:
        rss = _rss_bytes()
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss

    @contextlib.contextmanager
    def layer_ffn(self, layer: int, live_bytes: int) -> t.Iterator[None]:
        self.live_layers.append(layer)
        self.max_concurrent_layers = max(
            self.max_concurrent_layers, len(self.live_layers)
        )
        self._live_ffn += max(0, int(live_bytes))
        if self._live_ffn > self.peak_live_ffn_bytes:
            self.peak_live_ffn_bytes = self._live_ffn
        self.sample()
        try:
            yield
        finally:
            self._live_ffn -= max(0, int(live_bytes))
            self.live_layers.pop()
            self.sample()

    def report(self) -> dict[str, t.Any]:
        self.sample()
        return {
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_rss_mib": round(self.peak_rss_bytes / (1024 * 1024), 2),
            "peak_live_ffn_bytes": self.peak_live_ffn_bytes,
            "peak_live_ffn_mib": round(self.peak_live_ffn_bytes / (1024 * 1024), 2),
            "max_live_layers": int(self.max_concurrent_layers),
        }
