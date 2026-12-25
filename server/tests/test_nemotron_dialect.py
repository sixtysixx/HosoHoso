import unittest

from server.models import dialect_for
from server.models.nemotron import Nemotron


class NemotronDialectTests(unittest.TestCase):
    def test_dialect_registered_for_both_architecture_names(self):
        for arch in ("nemotron_h", "nemotron_h_moe"):
            self.assertIsInstance(dialect_for(arch), Nemotron)

    def test_history_switch_maps_to_template_switch(self):
        d = dialect_for("nemotron_h_moe")
        self.assertEqual(
            d.template_kwargs({"preserve_reasoning": True}),
            {"truncate_history_thinking": False},
        )
        self.assertEqual(
            d.template_kwargs({"preserve_reasoning": False}),
            {"truncate_history_thinking": True},
        )

    def test_caps_match_template(self):
        d = dialect_for("nemotron_h_moe")
        self.assertTrue(d.caps["supports_tool_calls"])
        self.assertTrue(d.caps["supports_system_role"])
        self.assertFalse(d.caps["supports_reasoning_effort"])
        self.assertEqual(d.supported_efforts(), ["none"])


if __name__ == "__main__":
    unittest.main()
