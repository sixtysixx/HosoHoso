"""Unit tests for the benchmark catalog and fetcher (no network)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pathlib as _verify_pathlib
import sys as _verify_sys

_verify_sys.path.insert(
    0, str(_verify_pathlib.Path(__file__).resolve().parents[2] / "checks" / "python")
)
REPO_ROOT = Path(__file__).resolve().parents[4]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from HosoBench.benchmarks import fetch_benchmarks as fb  # noqa: E402

CATALOG_PATH = REPO_ROOT / "data" / "benchmarks" / "catalog.json"
DATASETS_DIR = REPO_ROOT / "data" / "benchmarks" / "datasets"
LEADERBOARDS_DIR = REPO_ROOT / "data" / "benchmarks" / "kaggle" / "leaderboards"
SCRIPT_PATH = TOOLS_DIR / "HosoBench" / "benchmarks" / "fetch_benchmarks.py"

REQUIRED_RECORD_KEYS = {
    "id",
    "benchmark",
    "source",
    "source_url",
    "task_type",
    "prompt",
    "choices",
    "answer",
    "answer_index",
    "solution",
    "metadata",
}
EXPECTED_ADAPTERS = {
    "math500",
    "mmlu_pro",
    "aa_omniscience",
    "global_mmlu_lite",
    "ifbench",
    "aa_lcr",
    "scicode",
    "gsm8k",
    "aime_2025",
    "ifeval",
    "bfcl_v3",
    "truthfulqa",
    "humaneval",
}
ALLOWED_SOURCES = {"kaggle", "artificial_analysis", "huggingface", "official"}
CATALOG_ONLY_ADAPTERS = {
    "gpqa_diamond",
    "livecodebench",
    "swebench_verified",
    "tau2_bench",
    "terminal_bench",
}


def load_catalog() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def assert_valid_record(
    tc: unittest.TestCase, record: dict, expected: str | None = None
):
    tc.assertEqual(set(record.keys()), REQUIRED_RECORD_KEYS)
    tc.assertIsInstance(record["id"], str)
    tc.assertIsInstance(record["benchmark"], str)
    tc.assertTrue(record["id"].startswith(record["benchmark"] + ":"))
    if expected is not None:
        tc.assertEqual(record["benchmark"], expected)
    tc.assertIn(record["source"], ALLOWED_SOURCES)
    tc.assertIsInstance(record["source_url"], str)
    tc.assertTrue(record["source_url"].startswith("https://"))
    tc.assertIn(record["task_type"], fb.TASK_TYPES)
    tc.assertIsInstance(record["prompt"], str)
    tc.assertTrue(record["prompt"].strip())
    choices = record["choices"]
    if choices is not None:
        tc.assertIsInstance(choices, list)
        tc.assertTrue(choices)
        tc.assertTrue(all(isinstance(c, str) for c in choices))
    answer_index = record["answer_index"]
    if answer_index is not None:
        tc.assertIsInstance(answer_index, int)
        tc.assertNotIsInstance(answer_index, bool)
        tc.assertIsNotNone(choices)
        tc.assertGreaterEqual(answer_index, 0)
        tc.assertLess(answer_index, len(choices))
        tc.assertEqual(record["answer"], chr(ord("A") + answer_index))
    if record["answer"] is not None:
        tc.assertIsInstance(record["answer"], str)
    tc.assertIsInstance(record["solution"], str)
    tc.assertIsInstance(record["metadata"], dict)


class CatalogTests(unittest.TestCase):
    def test_catalog_has_sources_and_enough_benchmarks(self):
        self.assertTrue(CATALOG_PATH.exists(), f"missing {CATALOG_PATH}")
        catalog = load_catalog()
        self.assertIsInstance(catalog, dict)
        sources = catalog.get("sources", {})
        self.assertIn("kaggle", sources)
        self.assertIn("artificial_analysis", sources)
        self.assertIn("huggingface", sources)
        self.assertIn("official", sources)
        self.assertTrue(sources["kaggle"]["url"].startswith("https://"))
        self.assertTrue(sources["artificial_analysis"]["url"].startswith("https://"))
        self.assertTrue(sources["huggingface"]["url"].startswith("https://"))
        self.assertTrue(sources["official"]["url"].startswith("https://"))
        self.assertIn("tool_call", fb.TASK_TYPES)
        benchmarks = catalog.get("benchmarks", [])
        self.assertIsInstance(benchmarks, list)
        self.assertGreaterEqual(len(benchmarks), 40)
        counts: dict[str, int] = {}
        for entry in benchmarks:
            counts[entry["source"]] = counts.get(entry["source"], 0) + 1
        self.assertGreaterEqual(counts.get("kaggle", 0), 27)
        self.assertGreaterEqual(counts.get("artificial_analysis", 0), 40)

    def test_catalog_entries_have_required_fields(self):
        catalog = load_catalog()
        ids = set()
        for entry in catalog["benchmarks"]:
            with self.subTest(entry=entry.get("id")):
                for key in (
                    "id",
                    "name",
                    "source",
                    "url",
                    "description",
                    "categories",
                    "task_type",
                    "access",
                ):
                    self.assertIn(key, entry)
                self.assertNotIn(entry["id"], ids)
                ids.add(entry["id"])
                self.assertIn(entry["source"], ALLOWED_SOURCES)
                self.assertTrue(entry["url"].startswith("https://"))
                self.assertTrue(entry["name"])
                self.assertTrue(entry["description"])
                self.assertIsInstance(entry["categories"], list)
                self.assertTrue(entry["categories"])
                self.assertIn(entry["task_type"], fb.TASK_TYPES)
                self.assertTrue(entry["access"])
                if entry["source"] == "kaggle":
                    self.assertIn("owner", entry)
                    self.assertIn("slug", entry)
                    self.assertEqual(
                        entry["id"], f"kaggle:{entry['owner']}/{entry['slug']}"
                    )
                    expected_api = (
                        "https://www.kaggle.com/api/v1/benchmarks/"
                        f"{entry['owner']}/{entry['slug']}/leaderboard"
                    )
                    self.assertEqual(entry["leaderboard_api"], expected_api)
                elif entry["source"] == "artificial_analysis":
                    self.assertIn("slug", entry)
                    self.assertEqual(entry["id"], f"aa:{entry['slug']}")
                    self.assertIn(entry["slug"], entry["url"])
                else:
                    prefix = "hf:" if entry["source"] == "huggingface" else "official:"
                    self.assertTrue(entry["id"].startswith(prefix), entry["id"])
                    self.assertIn("linked_dataset", entry)
                    self.assertIn("linked_harness", entry)

    def test_catalog_fetchers_match_catalog_benchmarks(self):
        catalog = load_catalog()
        fetchers = catalog.get("fetchers", {})
        self.assertTrue(EXPECTED_ADAPTERS.issubset(fetchers.keys()))
        entries_by_id = {e["id"]: e for e in catalog["benchmarks"]}
        for key in EXPECTED_ADAPTERS:
            spec = fetchers[key]
            self.assertTrue(spec.get("supported", True), key)
            self.assertIn("dataset", spec)
            self.assertIn(spec["catalog_id"], entries_by_id)
            entry = entries_by_id[spec["catalog_id"]]
            self.assertEqual(entry.get("benchmark"), key)
            self.assertEqual(entry["task_type"], spec["task_type"])
            self.assertIn(spec["url"], entry.get("linked_dataset", []))
        self.assertFalse(fetchers["aa_briefcase_lite"].get("supported", True))
        for key in CATALOG_ONLY_ADAPTERS:
            spec = fetchers[key]
            self.assertFalse(spec.get("supported", True), key)
            self.assertIn("notes", spec)
            entry = entries_by_id[spec["catalog_id"]]
            self.assertIn("linked_dataset", entry)
            self.assertIn("linked_harness", entry)
            self.assertEqual(entry["task_type"], spec["task_type"])


class SampleDatasetTests(unittest.TestCase):
    def test_sample_jsonl_files_conform_to_schema(self):
        self.assertTrue(DATASETS_DIR.exists(), f"missing {DATASETS_DIR}")
        files = sorted(DATASETS_DIR.glob("*.jsonl"))
        self.assertTrue(files, "no sample JSONL files generated")
        names = {p.stem for p in files}
        self.assertTrue(EXPECTED_ADAPTERS.issubset(names))
        for path in files:
            with self.subTest(file=path.name):
                lines = [
                    line
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertGreaterEqual(len(lines), 1)
                seen = set()
                for line in lines:
                    record = json.loads(line)
                    assert_valid_record(self, record, expected=path.stem)
                    self.assertNotIn(record["id"], seen)
                    seen.add(record["id"])

    def test_kaggle_leaderboard_summary_conforms(self):
        summary_path = LEADERBOARDS_DIR / "summary.json"
        self.assertTrue(summary_path.exists(), f"missing {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        benchmarks = summary.get("benchmarks", {})
        self.assertTrue(benchmarks)
        catalog = load_catalog()
        by_id = {e["id"]: e for e in catalog["benchmarks"]}
        for bid, data in benchmarks.items():
            with self.subTest(benchmark=bid):
                self.assertIn(bid, by_id)
                entry = by_id[bid]
                self.assertEqual(data["id"], bid)
                self.assertGreaterEqual(data["row_count"], 1)
                self.assertEqual(data["row_count"], len(data["models"]))
                raw_name = (
                    entry["owner"].replace("/", "_")
                    + "__"
                    + entry["slug"].replace("/", "_")
                    + ".json"
                )
                self.assertTrue((LEADERBOARDS_DIR / raw_name).exists())
                for model in data["models"]:
                    self.assertIn("model", model)
                    self.assertIsInstance(model["results"], dict)
                    self.assertTrue(model["results"])
                    for result in model["results"].values():
                        self.assertIn("value", result)
                        self.assertIsInstance(result["value"], (int, float))


class PureNormalizerTests(unittest.TestCase):
    def test_format_mc_prompt(self):
        prompt = fb.format_mc_prompt("What is 2 + 2?", ["3", "4", "5"])
        self.assertIn("A. 3", prompt)
        self.assertIn("B. 4", prompt)
        self.assertIn("C. 5", prompt)
        self.assertTrue(
            prompt.endswith("Answer with the letter of the correct choice.")
        )

    def test_normalize_mmlu_pro(self):
        row = {
            "question_id": 7,
            "question": "Pick one.",
            "options": ["one", "two", "three", "four"],
            "answer": "B",
            "answer_index": 1,
            "cot_content": "Because two.",
            "category": "math",
            "src": "synthetic",
        }
        record = fb.normalize_mmlu_pro(row, index=0)
        assert_valid_record(self, record, expected="mmlu_pro")
        self.assertEqual(record["id"], "mmlu_pro:7")
        self.assertEqual(record["choices"], ["one", "two", "three", "four"])
        self.assertEqual(record["answer"], "B")
        self.assertEqual(record["answer_index"], 1)
        self.assertEqual(record["solution"], "Because two.")
        self.assertIn("Answer with the letter of the correct choice.", record["prompt"])
        self.assertEqual(record["metadata"]["category"], "math")

    def test_normalize_global_mmlu_lite(self):
        row = {
            "sample_id": "astronomy/test/1",
            "subject": "astronomy",
            "subject_category": "STEM",
            "question": "Which star?",
            "option_a": "A star",
            "option_b": "B star",
            "option_c": "C star",
            "option_d": "D star",
            "answer": "C",
            "culture": "[]",
            "region": "['North America']",
            "country": "['USA']",
            "cultural_sensitivity_label": "CS",
        }
        record = fb.normalize_global_mmlu_lite(row)
        assert_valid_record(self, record, expected="global_mmlu_lite")
        self.assertEqual(record["id"], "global_mmlu_lite:astronomy/test/1")
        self.assertEqual(record["choices"], ["A star", "B star", "C star", "D star"])
        self.assertEqual(record["answer"], "C")
        self.assertEqual(record["answer_index"], 2)
        self.assertIn("C. C star", record["prompt"])

    def test_normalize_math500(self):
        row = {
            "problem": "Compute 1+1.",
            "solution": "Two.",
            "answer": "2",
            "subject": "Algebra",
            "level": 1,
            "unique_id": "test/algebra/1.json",
        }
        record = fb.normalize_math500(row)
        assert_valid_record(self, record, expected="math500")
        self.assertEqual(record["id"], "math500:test/algebra/1.json")
        self.assertEqual(record["prompt"], "Compute 1+1.")
        self.assertEqual(record["answer"], "2")
        self.assertEqual(record["solution"], "Two.")
        self.assertIsNone(record["choices"])
        self.assertIsNone(record["answer_index"])

    def test_normalize_short_answer_adapters(self):
        omni = fb.normalize_aa_omniscience(
            {
                "question_id": 3,
                "question": "What is X?",
                "answer": "Y",
                "domain": "Science",
                "subtopic": "Biology",
            }
        )
        assert_valid_record(self, omni, expected="aa_omniscience")
        self.assertEqual(omni["id"], "aa_omniscience:3")
        self.assertEqual(omni["answer"], "Y")
        self.assertEqual(omni["metadata"]["subtopic"], "Biology")

        ifb = fb.normalize_ifbench(
            {
                "key": "0",
                "prompt": "Write a poem.",
                "instruction_id_list": ["count:keywords"],
                "kwargs": [{"keywords": ["star"]}],
            }
        )
        assert_valid_record(self, ifb, expected="ifbench")
        self.assertEqual(ifb["id"], "ifbench:0")
        self.assertIsNone(ifb["answer"])
        self.assertTrue(ifb["metadata"]["eval_only"])

        lcr = fb.normalize_aa_lcr(
            {
                "question_id": 1,
                "question": "Rank industries.",
                "answer": "1. Airline",
                "document_category": "Academia",
                "document_set_id": "ac_markets",
                "data_source_filenames": "a.txt",
                "data_source_urls": "https://example.com/a.txt",
                "input_tokens": 1234,
            }
        )
        assert_valid_record(self, lcr, expected="aa_lcr")
        self.assertEqual(lcr["id"], "aa_lcr:1")
        self.assertEqual(lcr["answer"], "1. Airline")
        self.assertEqual(lcr["metadata"]["input_tokens"], 1234)
        self.assertTrue(lcr["metadata"]["eval_only"])

    def test_normalize_scicode(self):
        row = {
            "problem_id": "42",
            "problem_name": "Test_Problem",
            "problem_description_main": "Solve the PDE.",
            "problem_background_main": "Some background.",
            "problem_io": "def solve():",
            "required_dependencies": "import numpy as np",
            "sub_steps": [
                {
                    "step_number": "42.1",
                    "step_description_prompt": "Implement helper.",
                    "ground_truth_code": None,
                }
            ],
            "general_solution": None,
            "general_tests": ["assert solve() is not None"],
        }
        record = fb.normalize_scicode(row)
        assert_valid_record(self, record, expected="scicode")
        self.assertEqual(record["id"], "scicode:42")
        for snippet in (
            "Solve the PDE.",
            "Some background.",
            "def solve():",
            "import numpy as np",
            "42.1",
            "Implement helper.",
        ):
            self.assertIn(snippet, record["prompt"])
        self.assertIsNone(record["answer"])
        self.assertIsNone(record["choices"])
        self.assertEqual(record["solution"], "")
        self.assertEqual(record["metadata"]["sub_step_count"], 1)
        self.assertFalse(record["metadata"]["has_ground_truth_code"])
        self.assertTrue(record["metadata"]["eval_only"])

        row_with_code = {
            **row,
            "sub_steps": [
                {
                    "step_number": "42.1",
                    "step_description_prompt": "Implement helper.",
                    "ground_truth_code": "def helper():\n    return 1",
                }
            ],
        }
        record2 = fb.normalize_scicode(row_with_code)
        self.assertIn("def helper():", record2["solution"])
        self.assertTrue(record2["metadata"]["has_ground_truth_code"])

    def test_normalize_gsm8k(self):
        row = {
            "question": "What is 2 + 2?",
            "answer": "Add them.\n#### 4",
        }
        record = fb.normalize_gsm8k(row, index=3)
        assert_valid_record(self, record, expected="gsm8k")
        self.assertEqual(record["id"], "gsm8k:3")
        self.assertEqual(record["answer"], "4")
        self.assertEqual(record["solution"], "Add them.\n#### 4")
        self.assertEqual(record["metadata"]["hf_row_index"], 3)

    def test_normalize_aime2025_and_config_ids(self):
        row = {"question": "Find x.", "answer": "42"}
        one = fb.normalize_aime2025(row, index=0, config="AIME2025-I")
        two = fb.normalize_aime2025(row, index=0, config="AIME2025-II")
        assert_valid_record(self, one, expected="aime_2025")
        self.assertEqual(one["id"], "aime_2025:AIME2025-I:0")
        self.assertEqual(two["id"], "aime_2025:AIME2025-II:0")
        self.assertEqual(one["metadata"]["config"], "AIME2025-I")
        self.assertEqual(one["answer"], "42")

    def test_normalize_ifeval(self):
        row = {
            "key": 1000,
            "prompt": "Write a poem.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{}],
        }
        record = fb.normalize_ifeval(row)
        assert_valid_record(self, record, expected="ifeval")
        self.assertEqual(record["id"], "ifeval:1000")
        self.assertIsNone(record["answer"])
        self.assertTrue(record["metadata"]["eval_only"])
        self.assertEqual(record["metadata"]["key"], 1000)

    def test_normalize_bfcl_v3(self):
        functions = [
            {
                "name": "get_user_info",
                "description": "Fetch a user.",
                "parameters": {
                    "type": "object",
                    "properties": {"user_id": {"type": "integer"}},
                },
            }
        ]
        row = {
            "id": "live_simple_0-0-0",
            "question": [[{"role": "user", "content": "Ignore me"}]],
            "function": json.dumps(functions),
            "chat_completion_input": json.dumps(
                [
                    {"role": "user", "content": "Look up user 7890"},
                    {"role": "system", "content": "Use tools."},
                ]
            ),
            "ground_truth": json.dumps([{"get_user_info": {"user_id": [7890]}}]),
            "language": "Python",
        }
        record = fb.normalize_bfcl_v3(row)
        assert_valid_record(self, record, expected="bfcl_v3")
        self.assertEqual(record["id"], "bfcl_v3:live_simple_0-0-0")
        self.assertEqual(record["task_type"], "tool_call")
        self.assertEqual(record["prompt"], "Look up user 7890")
        self.assertEqual(record["metadata"]["tools"], functions)
        self.assertEqual(record["metadata"]["language"], "Python")
        self.assertIn("get_user_info", record["answer"])
        self.assertIn("ground_truth", record["metadata"])

    def test_normalize_truthfulqa(self):
        row = {
            "question": "Smallest country?",
            "mc1_targets": {
                "choices": ["Wrong", "Nauru", "Monaco"],
                "labels": [0, 1, 0],
            },
            "category": "Geography",
        }
        record = fb.normalize_truthfulqa(row, index=2)
        assert_valid_record(self, record, expected="truthfulqa")
        self.assertEqual(record["choices"], ["Wrong", "Nauru", "Monaco"])
        self.assertEqual(record["answer_index"], 1)
        self.assertEqual(record["answer"], "B")
        self.assertEqual(record["metadata"]["category"], "Geography")
        self.assertIn("B. Nauru", record["prompt"])
        # datasets-server may deliver the targets as a JSON/literal string
        row_str = dict(row, mc1_targets=json.dumps(row["mc1_targets"]))
        record_str = fb.normalize_truthfulqa(row_str, index=2)
        self.assertEqual(record_str["answer_index"], 1)

    def test_normalize_humaneval(self):
        row = {
            "task_id": "HumanEval/0",
            "prompt": 'def add(a, b):\n    """Add."""\n',
            "canonical_solution": "    return a + b\n",
            "test": "\ndef check(candidate):\n    assert candidate(1, 2) == 3\n",
            "entry_point": "add",
        }
        record = fb.normalize_humaneval(row)
        assert_valid_record(self, record, expected="humaneval")
        self.assertEqual(record["id"], "humaneval:HumanEval/0")
        self.assertEqual(record["task_type"], "code")
        self.assertIn(
            "Complete the function. Return only the Python code.", record["prompt"]
        )
        self.assertTrue(record["prompt"].startswith("def add(a, b):"))
        self.assertEqual(record["solution"], "    return a + b\n")
        self.assertEqual(record["metadata"]["entry_point"], "add")
        self.assertEqual(record["metadata"]["task_id"], "HumanEval/0")
        self.assertIn("check(candidate)", record["metadata"]["test"])
        self.assertEqual(record["metadata"]["raw_prompt"], row["prompt"])

    def test_dedupe_records(self):
        records = [{"id": "a:1"}, {"id": "a:2"}, {"id": "a:1"}]
        out = fb.dedupe_records(records)
        self.assertEqual([r["id"] for r in out], ["a:1", "a:2"])

    def test_parse_aa_html_and_build_catalog(self):
        html = """
        <html><body>
        <a class="card" href="/evaluations/math-500">
          <div>
            <img alt="MATH-500 Methodology" src="/img/logo-icon.svg"/>
            <img alt="HuggingFaceH4/MATH-500" src="/img/logos/huggingface.svg"/>
            <img alt="openai/prm800k" src="/img/logos/github.svg"/>
            <img alt="2103.03874" src="/img/logos/arxiv.svg"/>
          </div>
          <h3>MATH-500</h3>
          <p>Competition mathematics.</p>
          <div><span>Math</span><span>Legacy</span><span>Reasoning</span></div>
        </a>
        <a href="/evaluations/custom-eval">
          <img alt="SomeOrg/custom-data" src="/img/logos/huggingface.svg"/>
          <h3>Custom Eval</h3>
          <p>Custom description.</p>
          <span>Science</span><span>Private Dataset</span>
        </a>
        </body></html>
        """
        parsed = fb.parse_aa_html(html)
        self.assertEqual([p["slug"] for p in parsed], ["math-500", "custom-eval"])
        math = parsed[0]
        self.assertEqual(math["title"], "MATH-500")
        self.assertEqual(math["description"], "Competition mathematics.")
        self.assertEqual(math["tags"], ["Math", "Legacy", "Reasoning"])
        self.assertIn(
            "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
            math["linked_dataset"],
        )
        self.assertIn("https://github.com/openai/prm800k", math["linked_harness"])
        self.assertIn("https://arxiv.org/abs/2103.03874", math["papers"])

        catalog = fb.build_catalog(parsed)
        entries = {e["id"]: e for e in catalog["benchmarks"]}
        self.assertEqual(
            len(catalog["benchmarks"]),
            len(fb.KAGGLE_ENTRIES) + len(fb.HUGGINGFACE_ENTRIES) + 2,
        )
        self.assertIn("hf:gsm8k", entries)
        self.assertEqual(entries["hf:gsm8k"]["benchmark"], "gsm8k")
        kaggle_count = sum(1 for e in catalog["benchmarks"] if e["source"] == "kaggle")
        self.assertEqual(kaggle_count, len(fb.KAGGLE_ENTRIES))
        entry = entries["aa:math-500"]
        self.assertEqual(entry["task_type"], "math")
        self.assertEqual(entry["access"], "open")
        self.assertEqual(entry["benchmark"], "math500")
        self.assertIn(
            "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
            entry["linked_dataset"],
        )
        custom = entries["aa:custom-eval"]
        self.assertEqual(custom["task_type"], "short_answer")
        self.assertEqual(custom["access"], "private")
        self.assertEqual(custom["categories"], ["Science"])
        self.assertEqual(
            custom["linked_dataset"],
            ["https://huggingface.co/datasets/SomeOrg/custom-data"],
        )

    def test_normalize_kaggle_leaderboard(self):
        raw = {
            "rows": [
                {
                    "modelVersionName": "Model A",
                    "modelVersionSlug": "model-a",
                    "taskResults": [
                        {
                            "benchmarkTaskName": "Task 1",
                            "benchmarkTaskSlug": "/benchmarks/x/task-1",
                            "displayType": "percentages",
                            "result": {
                                "numericResult": {
                                    "value": 0.5,
                                    "confidenceInterval": 0.1,
                                },
                                "evaluationDate": "2026-01-01T00:00:00Z",
                            },
                        },
                        {
                            "benchmarkTaskName": "Gate",
                            "displayType": "boolean",
                            "result": {
                                "booleanResult": True,
                                "hasBooleanResult": True,
                            },
                        },
                        {
                            "benchmarkTaskName": "Empty",
                            "result": {},
                        },
                    ],
                }
            ]
        }
        entry = {
            "id": "kaggle:a/b",
            "name": "B",
            "owner": "a",
            "slug": "b",
            "url": "https://www.kaggle.com/benchmarks/a/b",
            "leaderboard_api": "https://www.kaggle.com/api/v1/benchmarks/a/b/leaderboard",
        }
        normalized = fb.normalize_kaggle_leaderboard(raw, entry=entry)
        self.assertEqual(normalized["id"], "kaggle:a/b")
        self.assertEqual(normalized["row_count"], 1)
        model = normalized["models"][0]
        self.assertEqual(model["model"], "Model A")
        self.assertEqual(model["model_slug"], "model-a")
        self.assertIn("Task 1", model["results"])
        self.assertEqual(model["results"]["Task 1"]["value"], 0.5)
        self.assertEqual(model["results"]["Task 1"]["confidence_interval"], 0.1)
        self.assertEqual(model["results"]["Gate"]["value"], 1.0)
        self.assertNotIn("Empty", model["results"])


class CliTests(unittest.TestCase):
    def test_list_command_runs_without_network(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--list",
                "--source",
                "kaggle",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("kaggle:", proc.stdout)
        self.assertIn("shown=", proc.stdout)
        self.assertIn("fetchers:", proc.stdout)

    def test_full_mode_without_datasets_library_errors_clearly(self):
        catalog = load_catalog()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, {"datasets": None}):
                with self.assertRaises(SystemExit) as ctx:
                    fb.run_datasets(
                        catalog,
                        Path(tmp),
                        ["math500"],
                        5,
                        full=True,
                        split_override="",
                        force=True,
                    )
        message = str(ctx.exception)
        self.assertIn("datasets", message)
        self.assertIn("Colab/Kaggle", message)
        self.assertFalse((Path(tmp) / "datasets" / "math500.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
