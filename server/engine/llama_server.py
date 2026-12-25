"""LlamaServerEngine: a HosoHoso Engine backed by llama.cpp's llama-server.

HosoHoso's C++ engine reads .hosohoso packs; NemoChonk (Mistral 5) ships as GGUF. This engine starts llama-server on a
private loopback port and speaks its token-level /completion API, so HosoHoso's OpenAI/Anthropic front end, tokenizer,
chat template and samplers keep working unchanged. One request runs at a time (batch = 0), matching the server's
default single-slot mode.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from server.engine import lifeline
from server.engine.errors import EngineDied, EngineStartError
from server.engine.vision import load_image
from server.prompt import PromptText
from server.util.lazy import Lazy

ROOT = Path(__file__).resolve().parents[2]
LOAD_TIMEOUT_S = 600.0
REQUEST_TIMEOUT_S = 900.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tail(path: str | None, limit: int = 4000) -> str:
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", "replace").strip()
    except OSError:
        return ""


class LlamaVision:
    """In-engine multimodal adapter for LlamaServerEngine (--mmproj)."""

    in_engine = True

    def __init__(self, cfg: dict, tok=None, pad_token: str = "[IMG]"):
        self.cfg = cfg
        self.mode = str(cfg.get("mode") or "dynamic")
        self._tok = tok
        self._pad_token = pad_token

    def alive(self) -> bool:
        return True

    def restart(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def close(self) -> None:
        pass

    def video_state(self) -> str:
        return "off llama-server mmproj supports images only"

    def read(self, sources, allowed) -> list[bytes]:
        return [load_image(src, allowed) for src in sources]

    def encode(self, blobs: list[bytes]) -> tuple[str, list[int]]:
        tok = self._tok
        if isinstance(tok, Lazy):
            tok = tok.get()
        elif callable(tok):
            tok = tok()
        pad_ids = (
            tok.encode(self._pad_token, parse_special=True) if tok is not None else []
        )
        pad_id = int(pad_ids[0]) if len(pad_ids) == 1 else None
        payload = {
            "pad_id": pad_id,
            "images": [base64.b64encode(b).decode("ascii") for b in blobs],
        }
        fd, path = tempfile.mkstemp(prefix="hosohoso_mm_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path, [1] * len(blobs)


class LlamaServerEngine:
    """Engine protocol over llama-server's /completion endpoint."""

    takes_text = False  # the server tokenizes with HosoHoso's tokenizer and sends ids
    batch = 0  # one request at a time
    asleep = False

    def __init__(
        self, cfg: dict, log: str | None = None, env: dict | None = None, tok=None
    ):
        self.cfg = cfg
        self.llama = cfg["llama"]
        self.model_path = self.llama["model"]
        self.max_context = 0
        self.known_ctx = 0
        self.info: dict = {}
        self.last: dict = {}
        self.gen = 0
        self.proc: subprocess.Popen | None = None
        self.log_path = log or cfg.get("log")
        self._logf = None
        self._port: int | None = None
        self._eos = int(self.llama.get("eos_token_id", 2))
        self._bos = int(self.llama.get("bos_token_id", 1))
        self._tok = tok
        self._env = env or os.environ.copy()
        self._spawn_args: list[str] = []
        self._conn: http.client.HTTPConnection | None = None
        self.media_marker = "<__media__>"

    # ---- lifecycle
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def exit_code(self):
        return self.proc.poll() if self.proc is not None else None

    def death_note(self) -> str:
        if self.proc is None:
            return ""
        code = self.proc.poll()
        tail = _tail(self.log_path).splitlines()[-1:] if self.log_path else []
        note = f"llama-server exited with code {code}" if code is not None else ""
        if tail:
            note = f"{note}: {tail[0]}" if note else tail[0]
        return note

    def reap(self):
        if self.proc is not None and self.proc.poll() is not None:
            try:
                self.proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                pass

    def _close_conn(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None

    def _stop(self):
        self._close_conn()
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
            self.proc = None
        if self._logf is not None:
            try:
                self._logf.close()
            except Exception:  # noqa: BLE001
                pass
            self._logf = None

    def unload(self):
        self._stop()
        self.max_context = 0
        self._port = None

    discard = unload

    def _start(self):
        self._stop()
        port = _free_port()
        self._port = port
        args = [
            self.cfg["llama_bin"],
            "-m",
            self.llama["model"],
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--alias",
            self.llama["alias"],
            *self.llama.get("args", []),
        ]
        self._spawn_args = list(args)
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            self._logf = open(self.log_path, "a", encoding="utf-8", errors="replace")
            out = self._logf
        else:
            out = subprocess.DEVNULL
        try:
            self.proc = lifeline.popen(
                args,
                cwd=str(ROOT),
                env=self._env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            raise EngineStartError(
                f"cannot start llama-server: {exc}", self.log_path
            ) from exc
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        last_err = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise EngineStartError(
                    f"llama-server exited with code {self.proc.returncode}",
                    self.log_path,
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=2
                ) as r:
                    if r.status == 200:
                        self.max_context = int(self.llama["max_context"])
                        self.known_ctx = self.max_context
                        self.gen += 1
                        self.info = {
                            "engine": "llama.cpp",
                            "version": "nemochonk",
                            "eos_ids": str(self._eos),
                        }
                        self.last = {}
                        try:
                            with urllib.request.urlopen(
                                f"http://127.0.0.1:{port}/props", timeout=2
                            ) as pr:
                                props = json.loads(pr.read().decode("utf-8"))
                            marker = props.get("media_marker")
                            if isinstance(marker, str) and marker:
                                self.media_marker = marker
                        except Exception:  # noqa: BLE001
                            self.media_marker = "<__media__>"
                        return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            time.sleep(0.5)
        self._stop()
        raise EngineStartError(
            f"llama-server did not become ready ({last_err})", self.log_path
        )

    def restart(self, tries: int = 3):
        last = None
        for attempt in range(max(1, int(tries or 1))):
            try:
                self._start()
                return
            except EngineStartError as exc:
                last = exc
                self._stop()
                if attempt + 1 < max(1, int(tries or 1)):
                    time.sleep(0.5)
        raise last or EngineStartError("llama-server failed to start", self.log_path)

    def eos_ids(self) -> set[int]:
        return {self._eos}

    def held_mib(self):
        return None

    def queue_depth(self) -> int:
        return 0

    # ---- generation
    @staticmethod
    def _sampling(sampling: dict | None) -> dict:
        out: dict = {}
        if not sampling:
            return out
        mapping = {
            "temperature": "temperature",
            "top_p": "top_p",
            "top_k": "top_k",
            "min_p": "min_p",
            "presence_penalty": "presence_penalty",
            "frequency_penalty": "frequency_penalty",
            "seed": "seed",
        }
        for src, dst in mapping.items():
            if sampling.get(src) is not None:
                out[dst] = sampling[src]
        if sampling.get("repetition_penalty") is not None:
            out["repeat_penalty"] = sampling["repetition_penalty"]
        if sampling.get("penalty_last_n") is not None:
            out["repeat_last_n"] = sampling["penalty_last_n"]
        return out

    def _multimodal_prompt(self, prompt: list[int], embeddings: str) -> dict:
        data = json.loads(Path(embeddings).read_text(encoding="utf-8"))
        images = data.get("images") or []
        pad_id = data.get("pad_id")
        tok = self._tok
        if isinstance(tok, Lazy):
            tok = tok.get()
        elif callable(tok):
            tok = tok()
        if tok is None or pad_id is None:
            raise ValueError(
                "multimodal llama-server request requires a tokenizer and image pad token"
            )
        tokens = prompt[1:] if prompt and prompt[0] == self._bos else prompt
        parts: list[str] = []
        cur: list[int] = []
        for tid in tokens:
            if tid == pad_id:
                parts.append(tok.decode(cur) if cur else "")
                cur = []
            else:
                cur.append(tid)
        parts.append(tok.decode(cur) if cur else "")
        if len(parts) - 1 != len(images):
            raise ValueError(
                f"multimodal prompt has {len(parts) - 1} image markers for {len(images)} images"
            )
        return {
            "prompt_string": self.media_marker.join(parts),
            "multimodal_data": images,
        }

    def generate(
        self,
        ids,
        max_new: int,
        sampling: dict,
        cancel: threading.Event,
        embeddings=None,
        session: str | None = None,
        **kwargs,
    ):
        if isinstance(ids, PromptText):
            ids = ids.ids()
        prompt = list(ids)
        if not self.alive():
            raise EngineDied("the llama.cpp backend is not running")
        if self._port is None:
            raise EngineDied("the llama.cpp backend has no port")
        req_prompt = (
            self._multimodal_prompt(prompt, embeddings) if embeddings else prompt
        )
        payload = {
            "prompt": req_prompt,
            "n_predict": int(max_new),
            "stream": True,
            "return_tokens": True,
            "cache_prompt": True,
            "n_keep": 0,
        }
        payload.update(self._sampling(sampling))
        body = json.dumps(payload)
        start = time.monotonic()
        first_token_at = None
        generated = 0
        prompt_tokens = len(prompt)
        reused = 0
        finish = "length"
        conn = self._conn
        if conn is None:
            conn = http.client.HTTPConnection(
                "127.0.0.1", self._port, timeout=REQUEST_TIMEOUT_S
            )
        stream_clean = False
        try:
            try:
                conn.request(
                    "POST",
                    "/completion",
                    body=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                # Reconnect once if a pooled keep-alive connection was closed by the server.
                if conn is not self._conn:
                    raise
                self._close_conn()
                conn = http.client.HTTPConnection(
                    "127.0.0.1", self._port, timeout=REQUEST_TIMEOUT_S
                )
                conn.request(
                    "POST",
                    "/completion",
                    body=body,
                    headers={
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read().decode("utf-8", "replace")[:1000]
                raise ValueError(f"llama.cpp: HTTP {resp.status}: {err}")
            while True:
                if cancel.is_set():
                    break
                line = resp.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text or not text.startswith("data: "):
                    continue
                data = text[6:].strip()
                if data == "[DONE]":
                    stream_clean = True
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("tokens_evaluated") is not None:
                    prompt_tokens = int(chunk.get("tokens_evaluated") or prompt_tokens)
                if chunk.get("tokens_cached") is not None:
                    reused = int(chunk.get("tokens_cached") or 0)
                toks = chunk.get("tokens") or []
                if not toks and chunk.get("token") is not None:
                    toks = [chunk["token"]]
                for tok in toks:
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    generated += 1
                    yield int(tok)
                if chunk.get("stop") is True:
                    finish = "stop"
                    # Drain the trailing [DONE] line if present so the keep-alive stream stays aligned.
                    while True:
                        tail_line = resp.readline()
                        if not tail_line:
                            break
                        if tail_line.strip() == b"data: [DONE]":
                            stream_clean = True
                            break
                    break
        except (OSError, http.client.HTTPException) as exc:
            self._close_conn()
            raise EngineDied(f"llama.cpp backend connection failed: {exc}") from exc
        finally:
            if stream_clean and not cancel.is_set():
                self._conn = conn
            else:
                if conn is self._conn:
                    self._conn = None
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
        end = time.monotonic()
        prompt_ms = (
            (first_token_at if first_token_at is not None else end) - start
        ) * 1000.0
        decode_ms = (
            ((end - first_token_at) * 1000.0) if first_token_at is not None else 0.0
        )
        self.last = {
            "generated": generated,
            "prompt_tokens": prompt_tokens,
            "prompt_ms": prompt_ms,
            "decode_ms": decode_ms,
            "finish": finish,
            "reused": min(reused, prompt_tokens),
            "windows": 1,
            "hits": 0,
            "lookups": 0,
            "file_reads": 0,
            "offloaded": 0,
            "prompt_read": max(0, prompt_tokens - reused),
        }
