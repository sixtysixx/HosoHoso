import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.engine import gguf_model  # noqa: E402
from serve.engine.llama_server import LlamaServerEngine  # noqa: E402


class GgufModelConfigTests(unittest.TestCase):
    def test_model_config_enables_moe_cache_fit_and_disk_prompt_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_path = root / "NemoChonk-Test.gguf"
            model_path.write_bytes(b"GGUF")
            cache_dir = root / "cache"
            meta = {
                "general.architecture": "nemochonk",
                "general.name": "NemoChonk-Test",
                "nemochonk.context_length": 262144,
                "tokenizer.ggml.eos_token_id": 2,
            }
            spec = SimpleNamespace(model=str(model_path), alias="NemoChonk", vision="off", reasoning_effort="high")
            with mock.patch.object(gguf_model, "_metadata", return_value=meta), \
                 mock.patch.object(gguf_model, "_tokenizer_files", return_value=({"vocab.json": b"{}", "chat_template.jinja": b"{{messages}}"}, cache_dir)), \
                 mock.patch.object(gguf_model, "llama_server_binary", return_value=root / "llama-server.exe"):
                cfg = gguf_model.model_config(spec, ["--max-context", "131072", "--kv", "int8", "--n-gpu-layers", "12"])

            args = cfg["llama"]["args"]
            self.assertIn("--moe-cache-fit", args)
            self.assertIn("--cache-disk", args)
            disk_dir = args[args.index("--cache-disk") + 1]
            self.assertEqual(Path(disk_dir), cache_dir / "prompt-cache")
            self.assertTrue(Path(disk_dir).is_dir())
            self.assertEqual(args[args.index("-c") + 1], "131072")
            self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
            self.assertEqual(args[args.index("--n-gpu-layers") + 1], "12")

    def test_model_config_accepts_nemotron_h_moe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_path = root / "Nemotron-Labs-Cascade-3-30B-A3B.gguf"
            model_path.write_bytes(b"GGUF")
            cache_dir = root / "cache"
            meta = {
                "general.architecture": "nemotron_h_moe",
                "general.name": "Nemotron-Labs-Cascade-3-30B-A3B",
                "nemotron_h_moe.context_length": 1048576,
                "tokenizer.ggml.eos_token_id": 11,
            }
            spec = SimpleNamespace(model=str(model_path), alias="Cascade-3", vision="off", reasoning_effort=None)
            with mock.patch.object(gguf_model, "_metadata", return_value=meta), \
                 mock.patch.object(gguf_model, "_tokenizer_files", return_value=({"vocab.json": b"{}", "chat_template.jinja": b"{{messages}}"}, cache_dir)), \
                 mock.patch.object(gguf_model, "llama_server_binary", return_value=root / "llama-server.exe"):
                cfg = gguf_model.model_config(spec, ["--max-context", "131072", "--kv", "int8"])

            self.assertEqual(cfg["arch"], "nemotron_h_moe")
            self.assertEqual(cfg["model_name"], "Cascade-3")
            args = cfg["llama"]["args"]
            self.assertEqual(args[args.index("-c") + 1], "131072")
            self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
            self.assertIn("--moe-cache-fit", args)
            self.assertIn("--jinja", args)
            self.assertNotIn("--mmproj", args)

    def test_model_config_accepts_muse_glimmer_and_omni(self):
        for arch, ctx in (("muse-glimmer", 1048576), ("nemotron_h_omni", 262144)):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                model_path = root / "model.gguf"
                model_path.write_bytes(b"GGUF")
                cache_dir = root / "cache"
                meta = {"general.architecture": arch, "general.name": arch, f"{arch}.context_length": ctx}
                spec = SimpleNamespace(model=str(model_path), alias=arch, vision="off", reasoning_effort=None)
                with mock.patch.object(gguf_model, "_metadata", return_value=meta), \
                     mock.patch.object(gguf_model, "_tokenizer_files", return_value=({"vocab.json": b"{}"}, cache_dir)), \
                     mock.patch.object(gguf_model, "llama_server_binary", return_value=root / "llama-server.exe"):
                    cfg = gguf_model.model_config(spec, [])
                self.assertEqual(cfg["arch"], arch)
                self.assertEqual(cfg["llama"]["args"][cfg["llama"]["args"].index("-c") + 1], str(ctx))


class _FakeResp:
    def __init__(self, lines: list[bytes], status: int = 200):
        self.status = status
        self._buf = io.BytesIO(b"".join(lines))

    def readline(self) -> bytes:
        return self._buf.readline()

    def read(self) -> bytes:
        return self._buf.read()


class _FakeConn:
    instances: list["_FakeConn"] = []

    def __init__(self, host: str, port: int, timeout: float = 0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.requests: list[str] = []
        self.closed = False
        self.responses: list[_FakeResp] = []
        _FakeConn.instances.append(self)

    def request(self, method: str, path: str, body: str = "", headers: dict | None = None):
        self.requests.append(path)

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        self.closed = True


class LlamaServerEngineConnTests(unittest.TestCase):
    def _engine(self) -> LlamaServerEngine:
        cfg = {
            "llama_bin": "llama-server.exe",
            "llama": {"model": "m.gguf", "alias": "a", "max_context": 4096, "eos_token_id": 2, "args": []},
        }
        eng = LlamaServerEngine(cfg)
        eng.proc = SimpleNamespace(poll=lambda: None)
        eng._port = 12345
        return eng

    def test_reuses_keepalive_connection_on_clean_stream(self):
        _FakeConn.instances.clear()
        eng = self._engine()
        sse = [
            b'data: {"tokens": [42], "tokens_evaluated": 10, "tokens_cached": 8}\n\n',
            b'data: {"tokens": [], "stop": true}\n\n',
            b"data: [DONE]\n\n",
        ]
        with mock.patch.object(http.client, "HTTPConnection", side_effect=lambda h, p, timeout=0: _FakeConn(h, p, timeout)):
            # Pre-seed two responses on the single connection that will be created.
            def make_conn(h, p, timeout=0):
                c = _FakeConn(h, p, timeout)
                c.responses = [_FakeResp(sse), _FakeResp(sse)]
                return c

            with mock.patch.object(http.client, "HTTPConnection", side_effect=make_conn):
                out1 = list(eng.generate([1, 2, 3], 4, {}, threading.Event()))
                out2 = list(eng.generate([1, 2, 3, 4], 4, {}, threading.Event()))

        self.assertEqual(out1, [42])
        self.assertEqual(out2, [42])
        self.assertEqual(len(_FakeConn.instances), 1)
        self.assertFalse(_FakeConn.instances[0].closed)
        self.assertEqual(len(_FakeConn.instances[0].requests), 2)

    def test_closes_connection_on_cancel(self):
        _FakeConn.instances.clear()
        eng = self._engine()
        cancel = threading.Event()
        sse = [b'data: {"tokens": [7]}\n\n', b'data: {"tokens": [8]}\n\n']

        def make_conn(h, p, timeout=0):
            c = _FakeConn(h, p, timeout)
            c.responses = [_FakeResp(sse)]
            return c

        with mock.patch.object(http.client, "HTTPConnection", side_effect=make_conn):
            gen = eng.generate([1, 2], 4, {}, cancel)
            first = next(gen)
            cancel.set()
            rest = list(gen)

        self.assertEqual(first, 7)
        self.assertEqual(rest, [])
        self.assertTrue(_FakeConn.instances[0].closed)
        self.assertIsNone(eng._conn)


if __name__ == "__main__":
    unittest.main()
