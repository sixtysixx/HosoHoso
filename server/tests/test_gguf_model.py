import http.client
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.engine import gguf_model  # noqa: E402
from server.engine.llama_server import LlamaServerEngine  # noqa: E402


class LlamaServerBinaryTests(unittest.TestCase):
    def test_explicit_flag_path_wins(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "custom-llama-server"
            exe.write_bytes(b"exe")
            got = gguf_model.llama_server_binary(["--llama-server", str(exe)])
            self.assertEqual(got, exe.resolve())

    def test_missing_explicit_path_errors(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing-llama-server"
            with self.assertRaises(ValueError) as cm:
                gguf_model.llama_server_binary(["--llama-server", str(missing)])
            self.assertIn("--llama-server", str(cm.exception))

    def test_env_var_is_ignored_and_repo_candidates_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_llama = root / "bin" / "llama"
            bin_llama.mkdir(parents=True)
            name = "llama-server.exe" if os.name == "nt" else "llama-server"
            expected = bin_llama / name
            expected.write_bytes(b"exe")
            env_exe = root / "env-llama-server"
            env_exe.write_bytes(b"env")
            with (
                mock.patch.object(gguf_model, "ROOT", root),
                mock.patch.dict(os.environ, {"LLAMA_SERVER": str(env_exe)}),
            ):
                got = gguf_model.llama_server_binary([])
            self.assertEqual(got, expected.resolve())

    def test_missing_binary_error_names_flag(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(gguf_model, "ROOT", Path(td)):
                with self.assertRaises(ValueError) as cm:
                    gguf_model.llama_server_binary([])
            msg = str(cm.exception)
            self.assertIn("--llama-server", msg)
            self.assertNotIn("LLAMA_SERVER", msg)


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
            spec = SimpleNamespace(
                model=str(model_path),
                alias="NemoChonk",
                vision="off",
                reasoning_effort="high",
            )
            with (
                mock.patch.object(gguf_model, "_metadata", return_value=meta),
                mock.patch.object(
                    gguf_model,
                    "_tokenizer_files",
                    return_value=(
                        {"vocab.json": b"{}", "chat_template.jinja": b"{{messages}}"},
                        cache_dir,
                    ),
                ),
                mock.patch.object(
                    gguf_model,
                    "llama_server_binary",
                    return_value=root / "llama-server.exe",
                ),
            ):
                cfg = gguf_model.model_config(
                    spec,
                    ["--max-context", "131072", "--kv", "int8", "--n-gpu-layers", "12"],
                )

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

    def test_model_config_forwards_moe_cache_and_mtp_flags(self):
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
            spec = SimpleNamespace(
                model=str(model_path),
                alias="NemoChonk",
                vision="off",
                reasoning_effort="high",
            )
            with (
                mock.patch.object(gguf_model, "_metadata", return_value=meta),
                mock.patch.object(
                    gguf_model,
                    "_tokenizer_files",
                    return_value=(
                        {"vocab.json": b"{}", "chat_template.jinja": b"{{messages}}"},
                        cache_dir,
                    ),
                ),
                mock.patch.object(
                    gguf_model,
                    "llama_server_binary",
                    return_value=root / "llama-server.exe",
                ),
            ):
                cfg = gguf_model.model_config(
                    spec,
                    [
                        "--max-context",
                        "262144",
                        "--kv",
                        "int8",
                        "--moe-cache-mib",
                        "4096",
                        "--moe-cache-cpu-share",
                        "0.0",
                        "--load-mode",
                        "dio",
                        "--ubatch-size",
                        "512",
                        "--threads",
                        "12",
                        "--threads-batch",
                        "12",
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-n-max",
                        "1",
                    ],
                )

            args = cfg["llama"]["args"]
            self.assertIn("-cmoe", args)
            self.assertNotIn("--moe-cache-fit", args)
            self.assertEqual(args[args.index("--moe-cache-mib") + 1], "4096")
            self.assertEqual(args[args.index("--moe-cache-cpu-share") + 1], "0.0")
            self.assertEqual(args[args.index("-lm") + 1], "dio")
            self.assertEqual(args[args.index("-ub") + 1], "512")
            self.assertEqual(args[args.index("-t") + 1], "12")
            self.assertEqual(args[args.index("-tb") + 1], "12")
            self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "1")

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
            spec = SimpleNamespace(
                model=str(model_path),
                alias="Cascade-3",
                vision="off",
                reasoning_effort=None,
            )
            with (
                mock.patch.object(gguf_model, "_metadata", return_value=meta),
                mock.patch.object(
                    gguf_model,
                    "_tokenizer_files",
                    return_value=(
                        {"vocab.json": b"{}", "chat_template.jinja": b"{{messages}}"},
                        cache_dir,
                    ),
                ),
                mock.patch.object(
                    gguf_model,
                    "llama_server_binary",
                    return_value=root / "llama-server.exe",
                ),
            ):
                cfg = gguf_model.model_config(
                    spec, ["--max-context", "131072", "--kv", "int8"]
                )

            self.assertEqual(cfg["arch"], "nemotron_h_moe")
            self.assertEqual(cfg["model_name"], "Cascade-3")
            args = cfg["llama"]["args"]
            self.assertEqual(args[args.index("-c") + 1], "131072")
            self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
            self.assertIn("--moe-cache-fit", args)
            self.assertIn("--jinja", args)
            self.assertNotIn("--mmproj", args)

    def test_model_config_accepts_gemma4(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_path = root / "NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
            model_path.write_bytes(b"GGUF")
            cache_dir = root / "cache"
            meta = {
                "general.architecture": "gemma4",
                "general.name": "NVIDIA Nemotron 3.5 Bolt E4B",
                "gemma4.context_length": 65536,
                "tokenizer.ggml.eos_token_id": 2,
            }
            spec = SimpleNamespace(
                model=str(model_path),
                alias="Bolt-E4B",
                vision="off",
                reasoning_effort=None,
            )
            with (
                mock.patch.object(gguf_model, "_metadata", return_value=meta),
                mock.patch.object(
                    gguf_model,
                    "_tokenizer_files",
                    return_value=(
                        {"vocab.json": b"{}", "chat_template.jinja": b"{{messages}}"},
                        cache_dir,
                    ),
                ),
                mock.patch.object(
                    gguf_model,
                    "llama_server_binary",
                    return_value=root / "llama-server.exe",
                ),
            ):
                cfg = gguf_model.model_config(
                    spec, ["--max-context", "8192", "--kv", "int8"]
                )

            self.assertEqual(cfg["arch"], "gemma4")
            self.assertEqual(cfg["model_name"], "Bolt-E4B")
            args = cfg["llama"]["args"]
            self.assertEqual(args[args.index("-c") + 1], "8192")
            self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
            self.assertIn("--moe-cache-fit", args)
            self.assertNotIn("--mmproj", args)

    def test_model_config_accepts_muse_glimmer_and_omni(self):
        for arch, ctx in (("muse-glimmer", 1048576), ("nemotron_h_omni", 262144)):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                model_path = root / "model.gguf"
                model_path.write_bytes(b"GGUF")
                cache_dir = root / "cache"
                meta = {
                    "general.architecture": arch,
                    "general.name": arch,
                    f"{arch}.context_length": ctx,
                }
                spec = SimpleNamespace(
                    model=str(model_path),
                    alias=arch,
                    vision="off",
                    reasoning_effort=None,
                )
                with (
                    mock.patch.object(gguf_model, "_metadata", return_value=meta),
                    mock.patch.object(
                        gguf_model,
                        "_tokenizer_files",
                        return_value=({"vocab.json": b"{}"}, cache_dir),
                    ),
                    mock.patch.object(
                        gguf_model,
                        "llama_server_binary",
                        return_value=root / "llama-server.exe",
                    ),
                ):
                    cfg = gguf_model.model_config(spec, [])
                self.assertEqual(cfg["arch"], arch)
                self.assertEqual(
                    cfg["llama"]["args"][cfg["llama"]["args"].index("-c") + 1], str(ctx)
                )


class LlamaVisionTests(unittest.TestCase):
    def test_multimodal_prompt_uses_server_media_marker(self):
        from server.engine.llama_server import LlamaServerEngine

        class _Tok:
            def decode(self, ids):
                return "".join(chr(i) for i in ids)

        engine = LlamaServerEngine(
            {"llama": {"model": "m", "alias": "a", "args": []}, "llama_bin": "x"},
            tok=_Tok(),
        )
        engine.media_marker = "<__media_deadbeef__>"
        with tempfile.TemporaryDirectory() as tmp:
            emb = Path(tmp) / "emb.json"
            emb.write_text(
                json.dumps({"pad_id": 5, "images": ["aGVsbG8="]}), encoding="utf-8"
            )
            req = engine._multimodal_prompt([ord("a"), 5, ord("b")], str(emb))
        self.assertEqual(req["prompt_string"], "a<__media_deadbeef__>b")
        self.assertEqual(req["multimodal_data"], ["aGVsbG8="])

    def test_encode_resolves_lazy_tokenizer(self):
        from server.engine.llama_server import LlamaVision
        from server.util.lazy import Lazy

        class _Tok:
            def encode(self, text, parse_special=False):
                return [123] if text == "[IMG]" else [1, 2]

        vision = LlamaVision(
            {"mode": "dynamic", "mmproj": "x.gguf"},
            tok=Lazy(lambda: _Tok()),
            pad_token="[IMG]",
        )
        path, counts = vision.encode([b"\x89PNG\r\n\x1a\n"])
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(payload["pad_id"], 123)
        self.assertEqual(len(payload["images"]), 1)
        self.assertEqual(counts, [1])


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

    def request(
        self, method: str, path: str, body: str = "", headers: dict | None = None
    ):
        self.requests.append(path)

    def getresponse(self):
        return self.responses.pop(0)

    def close(self):
        self.closed = True


class LlamaServerEngineConnTests(unittest.TestCase):
    def _engine(self) -> LlamaServerEngine:
        cfg = {
            "llama_bin": "llama-server.exe",
            "llama": {
                "model": "m.gguf",
                "alias": "a",
                "max_context": 4096,
                "eos_token_id": 2,
                "args": [],
            },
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
        with mock.patch.object(
            http.client,
            "HTTPConnection",
            side_effect=lambda h, p, timeout=0: _FakeConn(h, p, timeout),
        ):
            # Pre-seed two responses on the single connection that will be created.
            def make_conn(h, p, timeout=0):
                c = _FakeConn(h, p, timeout)
                c.responses = [_FakeResp(sse), _FakeResp(sse)]
                return c

            with mock.patch.object(
                http.client, "HTTPConnection", side_effect=make_conn
            ):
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
