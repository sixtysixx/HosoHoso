import unittest

from serve.models import dialect_for
from serve.models.muse_glimmer import MuseGlimmer, MuseParser


class MuseGlimmerDialectTests(unittest.TestCase):
    def test_dialect_registered_for_both_architecture_names(self):
        for arch in ("muse-glimmer", "muse_glimmer"):
            self.assertIsInstance(dialect_for(arch), MuseGlimmer)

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
        parser = MuseParser(thinking=True, tools=[{"name": "bash", "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}}}}])
        body = ('<|start|>assistant to=tool<|message|><atem:function_calls>\n'
                '<atem:invoke name="bash">\n<atem:parameter name="command">ls</atem:parameter>\n'
                '</atem:invoke>\n</atem:function_calls><|eot|>')
        events = parser.feed(body) + parser.finish()
        self.assertEqual([e.kind for e in events], ["tool_call"])
        self.assertEqual((events[0].call.name, events[0].call.arguments), ("bash", {"command": "ls"}))

    def test_effort_maps_high_to_xhigh(self):
        d = dialect_for("muse-glimmer")
        self.assertEqual(d.effort_level("high"), "xhigh")
        self.assertEqual(d.effort_level("medium"), "medium")


if __name__ == "__main__":
    unittest.main()
