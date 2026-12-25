"""Unit tests for the knowledge-injection data/training CLI scripts (numpy-only env)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
TOOLS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from HosoFinetune import knowledge_data

KNOWLEDGE_DATA = os.path.join(TOOLS_DIR, "HosoFinetune", "knowledge_data.py")
TRAIN_KNOWLEDGE = os.path.join(TOOLS_DIR, "HosoFinetune", "train_knowledge.py")


class TestKnowledgeData(unittest.TestCase):
    def test_chunk_wiki_paragraphs(self):
        text = ("a" * 250) + "\n\n" + ("b" * 250) + "\n\n" + "short"
        chunks = knowledge_data.chunk_wiki(text, 200, 1000)
        self.assertEqual(len(chunks), 1)
        self.assertIn("a" * 250, chunks[0])
        self.assertIn("b" * 250, chunks[0])
        self.assertNotIn("short", chunks[0])

    def test_build_writes_jsonl_from_wiki(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = os.path.join(tmp, "wiki.txt")
            # distinct long paragraphs so dedupe keeps multiple chunks
            with open(txt, "w", encoding="utf-8") as f:
                f.write("".join(f"para {i} " * 60 + "\n\n" for i in range(20)))
            out = os.path.join(tmp, "out")
            summary = knowledge_data.build(
                out,
                sft_root=os.path.join(tmp, "no-such-sft-root"),
                wiki_files=[txt],
                max_per_source=100,
                val_frac=0.1,
                seed=0,
                vision=False,
            )
            self.assertGreater(summary["train"], 0)
            self.assertGreater(summary["val"], 0)
            with open(os.path.join(out, "train.jsonl"), encoding="utf-8") as f:
                first = json.loads(f.readline())
            self.assertEqual(first["source"], "wiki")
            self.assertTrue(first["text"])

    def test_knowledge_data_help(self):
        script = KNOWLEDGE_DATA
        res = subprocess.run(
            [sys.executable, script, "--help"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        for flag in (
            "--sft-root",
            "--wiki",
            "--max-per-source",
            "--val-frac",
            "--vision",
        ):
            self.assertIn(flag, res.stdout)

    def test_train_knowledge_help(self):
        script = TRAIN_KNOWLEDGE
        res = subprocess.run(
            [sys.executable, script, "--help"], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        for flag in (
            "--model",
            "--train",
            "--export-dir",
            "--max-steps",
            "--attn-implementation",
            "--vision",
        ):
            self.assertIn(flag, res.stdout)


if __name__ == "__main__":
    unittest.main()
