"""experimental_speed_projection: the request line's `cvec=0|1`, which turns the control vector a server loaded off
(`cvec_set_enabled` in engine/src/models/qwen4exp/kernels/cvec.cu) or leaves it on."""

from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

import pathlib as _hv_path
import sys as _hv_sys

_hv_root = next(
    p
    for p in _hv_path.Path(__file__).resolve().parents
    if (p / "tools" / "HosoVerify" / "checks" / "python").is_dir()
)
_hv_sys.path.insert(0, str(_hv_root / "tools" / "HosoVerify" / "checks" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.engine.mock import MockEngine  # noqa: E402
from server.engine.process import ProcessEngine  # noqa: E402
from server.frontend import ChatTemplate  # noqa: E402
from server.handler import serve  # noqa: E402
from server.service import Service  # noqa: E402
from server.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KEY = "experimental_speed_projection"


class RequestLine(unittest.TestCase):
    def test_off_asks_for_the_stock_model(self):
        self.assertEqual(ProcessEngine.projection_key({KEY: False}), " cvec=0")

    def test_on_and_absent_leave_the_vector_on(self):
        self.assertEqual(ProcessEngine.projection_key({KEY: True}), " cvec=1")
        self.assertEqual(ProcessEngine.projection_key({}), "")

    def test_only_a_bool_switches(self):
        for value in (None, 0, 1, "false", "true", [], {}):
            self.assertEqual(ProcessEngine.projection_key({KEY: value}), "", value)

    def test_it_travels_with_the_other_sampling_keys(self):
        self.assertEqual(
            ProcessEngine.sampling_keys({KEY: False, "temperature": 0.0}), " cvec=0"
        )
        self.assertEqual(
            ProcessEngine.sampling_keys({KEY: True, "top_p": 0.5}), " top_p=0.5 cvec=1"
        )
        self.assertEqual(
            ProcessEngine.sampling_keys({"temperature": 0.5}), " temperature=0.5"
        )


class Http(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok", max_context=4096)
        self.httpd = serve(
            Service(
                self.engine,
                tok,
                ChatTemplate.from_file(ROOT / "server/chat_template.jinja"),
            ),
            port=0,
        )
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def sent(self, **extra) -> str:
        """The sampling keys of the one request the engine was sent for this body."""
        self.engine.requests.clear()
        body = {
            "model": "hosohoso",
            "max_tokens": 4,
            "temperature": 0,
            "messages": [{"role": "user", "content": "hi"}],
            **extra,
        }
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(r.status, 200)
        return ProcessEngine.sampling_keys(self.engine.requests[0][1])

    def test_false_reaches_the_engine_as_cvec_0(self):
        self.assertIn(" cvec=0", self.sent(**{KEY: False}))
        self.assertIn(" cvec=1", self.sent(**{KEY: True}))

    def test_absent_sends_no_cvec_key(self):
        for extra in ({}, {KEY: None}):
            with self.subTest(extra=extra):
                self.assertNotIn("cvec=", self.sent(**extra))


if __name__ == "__main__":
    unittest.main()
