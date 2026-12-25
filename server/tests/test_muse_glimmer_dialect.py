import base64
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from server.engine.mock import MockEngine
from server.handler import serve
from server.models import dialect_for
from server.models.muse_glimmer import MuseGlimmer, MuseParser, PATCH
from server.service import Service
from server.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MUSE_TEMPLATE = (FIXTURES / "muse_chat_template.jinja").read_text(encoding="utf-8")


class MuseTokenizer(ByteTokenizer):
    """Stand-in tokenizer: one id per byte, Muse's specials as ids >= 256."""

    SPECIALS = [
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>",
        "<|end_of_text|>",
        "<|patch|>",
        "<|video|>",
    ]


class MuseGlimmerDialectTests(unittest.TestCase):
    def test_dialect_registered_for_both_architecture_names(self):
        for arch in ("muse-glimmer", "muse_glimmer"):
            self.assertIsInstance(dialect_for(arch), MuseGlimmer)

    def test_image_pad_and_start_match_chat_template(self):
        d = MuseGlimmer()
        # Muse's chat template writes <|patch|> for each image row and has no vision_start token.
        self.assertEqual(d.image_pad, "<|patch|>")
        self.assertEqual(d.image_start, "")

    def test_parser_splits_recipient_blocks(self):
        parser = MuseParser(thinking=True)
        events = []
        events += parser.feed("<|start|>assistant to=self<|message|>plan<|eom|>")
        events += parser.feed("<|start|>assistant to=user<|message|>hello<|eot|>")
        events += parser.finish()
        self.assertEqual([e.kind for e in events], ["reasoning", "content"])
        self.assertEqual([e.text for e in events], ["plan", "hello"])

    def test_parser_holds_partial_blocks(self):
        parser = MuseParser(thinking=True)
        self.assertEqual(parser.feed("<|start|>assistant to=self<|message|>part"), [])
        events = parser.feed("ial<|eom|>")
        self.assertEqual([(e.kind, e.text) for e in events], [("reasoning", "partial")])

    def test_parser_parses_atem_tool_call(self):
        parser = MuseParser(
            thinking=True,
            tools=[
                {
                    "name": "bash",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                    },
                }
            ],
        )
        body = (
            "<|start|>assistant to=tool<|message|><atem:function_calls>\n"
            '<atem:invoke name="bash">\n<atem:parameter name="command">ls</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        )
        events = parser.feed(body) + parser.finish()
        self.assertEqual([e.kind for e in events], ["tool_call"])
        self.assertEqual(
            (events[0].call.name, events[0].call.arguments), ("bash", {"command": "ls"})
        )

    def test_effort_maps_high_to_xhigh(self):
        d = dialect_for("muse-glimmer")
        self.assertEqual(d.effort_level("high"), "xhigh")
        self.assertEqual(d.effort_level("medium"), "medium")


class MuseImageExpansionTests(unittest.TestCase):
    """Muse-Glimmer's chat template writes <|patch|> for each image row; the dialect expands one pad per encoded
    row, and text that spells <|patch|> stays text."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tok = MuseTokenizer()
        self.dialect = MuseGlimmer()
        self.engine = MockEngine(self.tok, "ok", max_context=4096)
        self.engine.scripts = [self.tok.encode("ok", parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        rows = [3, 5]

        class Enc:
            in_engine = True
            mode = "dynamic"

            def read(self, sources, allowed=None):
                return list(sources)

            def encode(self, sources):
                p = Path(tmp.name) / "rows.sve"
                p.write_bytes(b"rows")
                return p, rows[: len(sources)]

        self.encoder = Enc()
        self.svc = Service(
            self.engine,
            self.tok,
            self.dialect.template(MUSE_TEMPLATE),
            model_name="muse",
            dialect=self.dialect,
            vision=self.encoder,
        )
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def pads(self):
        pad = self.tok.encode(PATCH, parse_special=True)[0]
        return self.engine.last_prompt.count(pad)

    def openai(self, *parts):
        return self.post(
            "/v1/chat/completions",
            {
                "model": "muse",
                "max_tokens": 50,
                "messages": [{"role": "user", "content": list(parts)}],
            },
        )

    def test_expand_images_directly(self):
        """_expand_images turns each <|patch|> pad into one pad per encoded row; a pad not after image_start is text."""
        svc = self.svc
        pad = self.tok.encode(PATCH, parse_special=True)[0]
        # one image, 3 rows: a single pad -> 3 pads
        ids = [1, 2, pad, 3, 4]
        out = svc._expand_images(ids, [3])
        self.assertEqual(out.count(pad), 3)
        # two images, 3 and 5 rows
        ids = [1, pad, 2, pad, 3]
        out = svc._expand_images(ids, [3, 5])
        self.assertEqual(out.count(pad), 8)
        # more pads than images -> refused
        with self.assertRaises(ValueError):
            svc._expand_images([pad, pad], [3])
        # fewer pads than images -> refused
        with self.assertRaises(ValueError):
            svc._expand_images([pad], [3, 5])

    def test_a_picture_takes_one_pad_per_row(self):
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()
        self.openai(
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
            {"type": "text", "text": "What is this?"},
        )
        # the mock engine's script is read as reasoning; what matters is no 400 and the pad count
        self.assertEqual(self.pads(), 3)

    def test_two_pictures_keep_their_order(self):
        url = (
            "data:image/png;base64,"
            + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()
        )
        self.openai(
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "and"},
            {"type": "image_url", "image_url": {"url": url + "AA"}},
        )
        self.assertEqual(self.pads(), 8)

    def test_text_that_spells_the_pad_stays_text(self):
        self.openai(
            {"type": "text", "text": "one row is " + PATCH + " per picture"},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()
                },
            },
        )
        self.assertEqual(self.pads(), 3)  # the picture's rows only


if __name__ == "__main__":
    unittest.main()
