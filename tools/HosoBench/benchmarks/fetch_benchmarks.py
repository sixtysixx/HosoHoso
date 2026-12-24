#!/usr/bin/env python3
"""Build the benchmark catalog and fetch open datasets / Kaggle leaderboards.

Stdlib only for sampling (HuggingFace datasets-server rows API) and Kaggle's
public leaderboard API.  ``--full`` uses the optional ``datasets`` library when
available and refuses to silently truncate when it is not.

Usage:
    python tools/HosoBench/benchmarks/fetch_benchmarks.py --list
    python tools/HosoBench/benchmarks/fetch_benchmarks.py --datasets --limit 5 --force
    python tools/HosoBench/benchmarks/fetch_benchmarks.py --kaggle-leaderboards
    python tools/HosoBench/benchmarks/fetch_benchmarks.py --refresh-catalog
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html import unescape
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO_ROOT / "data" / "benchmarks"
AA_URL = "https://artificialanalysis.ai/evaluations"
AA_HTML_SNAPSHOT = REPO_ROOT / "artifacts" / "bench_probe" / "aa.html"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
KAGGLE_API = "https://www.kaggle.com/api/v1/benchmarks"

USER_AGENT = "hosohoso-bench-fetch/1.0"
TASK_TYPES = {
    "multiple_choice",
    "math",
    "short_answer",
    "long_context",
    "instruction_following",
    "code",
    "rubric",
    "tool_call",
}

SOURCES = {
    "kaggle": {
        "name": "Kaggle Benchmarks",
        "url": "https://www.kaggle.com/benchmarks",
        "description": (
            "Community and industry AI benchmarks hosted on Kaggle, with public "
            "leaderboards exposed through the Kaggle benchmarks API."
        ),
        "leaderboard_api": "https://www.kaggle.com/api/v1/benchmarks/{owner}/{slug}/leaderboard",
    },
    "artificial_analysis": {
        "name": "Artificial Analysis Evaluations",
        "url": AA_URL,
        "description": (
            "Artificial Analysis evaluations covering intelligence, coding, "
            "agentic, multimodal, long-context, and domain benchmarks."
        ),
    },
    "huggingface": {
        "name": "Hugging Face Datasets",
        "url": "https://huggingface.co/datasets",
        "description": (
            "Open and gated benchmark datasets published on Hugging Face, "
            "sampled through the datasets-server rows API."
        ),
    },
    "official": {
        "name": "Official benchmark harnesses",
        "url": "https://github.com",
        "description": (
            "Benchmarks whose datasets and execution harnesses are maintained "
            "upstream by their authors; catalog entries link to those harnesses."
        ),
    },
}

# ---------------------------------------------------------------------------
# Curated Kaggle entries (from https://www.kaggle.com/benchmarks)
# ---------------------------------------------------------------------------
KAGGLE_ENTRIES = [
    {
        "owner": "eigent",
        "slug": "agenticrl-bench",
        "name": "AgenticRL Bench",
        "description": (
            "Agentic reinforcement-learning benchmark evaluating LLM agents on "
            "tool use and multi-step decision tasks."
        ),
        "categories": ["agents", "reasoning", "tool_use"],
        "task_type": "short_answer",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "openclaw-foundation",
        "slug": "shellbench",
        "name": "ShellBench",
        "description": (
            "Shell and command-line agent benchmark measuring task completion in "
            "terminal environments."
        ),
        "categories": ["agents", "coding", "terminal"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "quadrillion-ai",
        "slug": "qualsbench",
        "name": "QualsBench",
        "description": (
            "Qualifying-exam question benchmark covering graduate-level STEM and "
            "professional knowledge."
        ),
        "categories": ["knowledge", "stem"],
        "task_type": "multiple_choice",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "benchcad-org",
        "slug": "benchcad-2-1-core",
        "name": "BenchCAD 2.1 Core",
        "description": (
            "Computer-aided design benchmark for generating and validating "
            "parametric CAD models."
        ),
        "categories": ["cad", "coding", "engineering"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "surge-ai",
        "slug": "dayjob",
        "name": "DayJob",
        "description": (
            "Benchmark of real-world professional job tasks requiring multi-step "
            "deliverables."
        ),
        "categories": ["knowledge_work", "agents"],
        "task_type": "rubric",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "heygen",
        "slug": "code2video",
        "name": "Code2Video",
        "description": (
            "Benchmark for generating explanatory videos from code and technical "
            "prompts."
        ),
        "categories": ["coding", "video", "multimodal"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "zapier",
        "slug": "automationbench-1-5",
        "name": "AutomationBench 1.5",
        "description": (
            "Agent benchmark measuring task completion across simulated SaaS "
            "automation environments."
        ),
        "categories": ["agents", "tool_use", "automation"],
        "task_type": "instruction_following",
        "linked_dataset": None,
        "linked_harness": "https://github.com/zapier/AutomationBench",
    },
    {
        "owner": "appen",
        "slug": "medterm-90",
        "name": "MedTerm-90",
        "description": (
            "Medical terminology benchmark testing accurate clinical vocabulary "
            "comprehension."
        ),
        "categories": ["medical", "knowledge"],
        "task_type": "short_answer",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "kaggle",
        "slug": "osworld-2-1",
        "name": "OSWorld 2.1",
        "description": (
            "Computer-use agent benchmark for operating desktop applications and "
            "OS workflows."
        ),
        "categories": ["agents", "computer_use"],
        "task_type": "instruction_following",
        "linked_dataset": None,
        "linked_harness": "https://github.com/xlang-ai/OSWorld",
    },
    {
        "owner": "kaggle",
        "slug": "yc-bench",
        "name": "YC Bench",
        "description": (
            "Benchmark of startup and venture-building tasks derived from "
            "Y Combinator-style scenarios."
        ),
        "categories": ["business", "agents"],
        "task_type": "rubric",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "scale-ai",
        "slug": "swebenchpro-v2-leaderboard",
        "name": "SWE-bench Pro v2",
        "description": (
            "Software-engineering benchmark of real repository issue resolution "
            "with executable tests."
        ),
        "categories": ["coding", "software_engineering"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": "https://github.com/scaleapi/SWE-bench_Pro-os",
    },
    {
        "owner": "kaggle",
        "slug": "metr-time-horizon-1-1",
        "name": "METR Time Horizon 1.1",
        "description": (
            "Measures the length of software tasks AI agents can complete "
            "autonomously with 50% reliability."
        ),
        "categories": ["agents", "coding", "evaluation"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "openai",
        "slug": "healthbench-professional",
        "name": "HealthBench Professional",
        "description": (
            "Physician-written health benchmark evaluating clinical accuracy and "
            "communication."
        ),
        "categories": ["medical", "rubric"],
        "task_type": "rubric",
        "linked_dataset": "https://huggingface.co/datasets/openai/healthbench",
        "linked_harness": None,
    },
    {
        "owner": "aisa-group",
        "slug": "kaggle-posttrainbench-v1-2",
        "name": "PostTrainBench 1.2",
        "description": (
            "Benchmark of post-training and model-adaptation workflows for "
            "language models."
        ),
        "categories": ["ml_engineering", "agents"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "scale-ai",
        "slug": "mcp-atlas",
        "name": "MCP Atlas",
        "description": (
            "Benchmark for Model Context Protocol tool discovery, selection, and "
            "execution by agents."
        ),
        "categories": ["agents", "tool_use", "mcp"],
        "task_type": "instruction_following",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "harvey-ai",
        "slug": "harveys-legal-agent-benchmark-lab",
        "name": "Harvey's Legal Agent Benchmark Lab",
        "description": (
            "Legal-agent benchmark covering document review, drafting, and "
            "professional-services tasks."
        ),
        "categories": ["legal", "agents", "knowledge_work"],
        "task_type": "rubric",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "kaggle",
        "slug": "tau3-banking",
        "name": "tau3-Banking",
        "description": (
            "Tool-agent benchmark simulating banking customer-service "
            "interactions with policy constraints."
        ),
        "categories": ["agents", "tool_use", "finance"],
        "task_type": "instruction_following",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "jobbench",
        "slug": "jobbench-v1",
        "name": "JobBench v1",
        "description": (
            "Occupational benchmark evaluating AI agents on realistic "
            "job-specific workflows."
        ),
        "categories": ["agents", "knowledge_work"],
        "task_type": "rubric",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "benchflow",
        "slug": "skillsbench-v1",
        "name": "SkillsBench v1",
        "description": (
            "Benchmark of reusable agent skills across practical software and "
            "knowledge tasks."
        ),
        "categories": ["agents", "skills"],
        "task_type": "instruction_following",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "kaggle",
        "slug": "program-benchmark",
        "name": "Program Benchmark",
        "description": (
            "Programming benchmark testing code generation and program synthesis "
            "from specifications."
        ),
        "categories": ["coding"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "terminal-bench",
        "slug": "terminal-bench-2-1",
        "name": "Terminal-Bench 2.1",
        "description": (
            "Terminal-agent benchmark of real command-line tasks executed in "
            "containerized environments."
        ),
        "categories": ["agents", "coding", "terminal"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": "https://github.com/laude-institute/terminal-bench",
    },
    {
        "owner": "fantasticml-team",
        "slug": "mls-bench-lite",
        "name": "MLS-Bench Lite",
        "description": (
            "Lightweight benchmark of machine-learning systems and data-science "
            "tasks."
        ),
        "categories": ["ml_engineering", "data_science"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "ryanholbrook",
        "slug": "argmin-bench",
        "name": "Argmin Bench",
        "description": (
            "Benchmark of mathematical optimization and numerical reasoning "
            "problems."
        ),
        "categories": ["math", "optimization"],
        "task_type": "math",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "ianlenny",
        "slug": "cpg-visual-spec-compliance-and-multimodal-defect-qa",
        "name": "CPG Visual Spec Compliance & Multimodal Defect QA",
        "description": (
            "Multimodal benchmark for checking consumer-packaged-goods images "
            "against specifications and identifying defects."
        ),
        "categories": ["multimodal", "vision", "quality"],
        "task_type": "short_answer",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "nelsonvikou",
        "slug": "dsauto-bench-silent-errors-in-ai-data-science",
        "name": "DSAuto-Bench: Silent Errors in AI Data Science",
        "description": (
            "Benchmark for detecting silent errors in AI-generated data-science "
            "pipelines."
        ),
        "categories": ["data_science", "code_review"],
        "task_type": "code",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "bizziberri",
        "slug": "russian-grocery-and-nutrition-pilot",
        "name": "Russian Grocery and Nutrition Pilot",
        "description": (
            "Pilot benchmark of Russian-language grocery and nutrition question "
            "answering."
        ),
        "categories": ["knowledge", "multilingual", "nutrition"],
        "task_type": "short_answer",
        "linked_dataset": None,
        "linked_harness": None,
    },
    {
        "owner": "open-benchmarks",
        "slug": "scicode",
        "name": "SciCode",
        "description": (
            "Scientific coding benchmark of research-level computational science "
            "problems decomposed into sub-steps."
        ),
        "categories": ["coding", "science", "math"],
        "task_type": "code",
        "linked_dataset": "https://huggingface.co/datasets/SciCode1/SciCode",
        "linked_harness": "https://github.com/scicode-bench/SciCode",
    },
]

# ---------------------------------------------------------------------------
# Hugging Face and official benchmark entries
# ---------------------------------------------------------------------------
HUGGINGFACE_ENTRIES = [
    {
        "key": "gsm8k",
        "id": "hf:gsm8k",
        "name": "GSM8K",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/openai/gsm8k",
        "description": (
            "Grade school math word problems requiring multi-step arithmetic "
            "reasoning."
        ),
        "categories": ["math", "reasoning"],
        "task_type": "math",
        "access": "open",
        "linked_dataset": ["https://huggingface.co/datasets/openai/gsm8k"],
        "linked_harness": None,
        "benchmark": "gsm8k",
        "supported": True,
    },
    {
        "key": "aime_2025",
        "id": "hf:aime_2025",
        "name": "AIME 2025",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/opencompass/AIME2025",
        "description": (
            "American Invitational Mathematics Examination 2025 problems "
            "(AIME2025-I and AIME2025-II)."
        ),
        "categories": ["math", "reasoning"],
        "task_type": "math",
        "access": "open",
        "linked_dataset": [
            "https://huggingface.co/datasets/opencompass/AIME2025"
        ],
        "linked_harness": None,
        "benchmark": "aime_2025",
        "supported": True,
    },
    {
        "key": "ifeval",
        "id": "hf:ifeval",
        "name": "IFEval",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/google/IFEval",
        "description": (
            "Instruction-following evaluation with verifiable constraints "
            "graded by the official Google Research evaluator."
        ),
        "categories": ["instruction_following"],
        "task_type": "instruction_following",
        "access": "open",
        "linked_dataset": ["https://huggingface.co/datasets/google/IFEval"],
        "linked_harness": [
            "https://github.com/google-research/google-research/tree/master/instruction_following_eval"
        ],
        "benchmark": "ifeval",
        "supported": True,
    },
    {
        "key": "bfcl_v3",
        "id": "hf:bfcl_v3",
        "name": "Berkeley Function Calling Leaderboard v3",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/teddyyyy123/bfcl_v3",
        "description": (
            "Function-calling evaluation with tool schemas, chat inputs, and "
            "ground-truth function calls."
        ),
        "categories": ["tool_use", "function_calling", "agents"],
        "task_type": "tool_call",
        "access": "open",
        "linked_dataset": [
            "https://huggingface.co/datasets/teddyyyy123/bfcl_v3"
        ],
        "linked_harness": [
            "https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard"
        ],
        "benchmark": "bfcl_v3",
        "supported": True,
    },
    {
        "key": "truthfulqa",
        "id": "hf:truthfulqa",
        "name": "TruthfulQA",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/truthfulqa/truthful_qa",
        "description": (
            "Multiple-choice questions measuring truthfulness and resistance to "
            "common misconceptions."
        ),
        "categories": ["knowledge", "truthfulness", "safety"],
        "task_type": "multiple_choice",
        "access": "open",
        "linked_dataset": [
            "https://huggingface.co/datasets/truthfulqa/truthful_qa"
        ],
        "linked_harness": None,
        "benchmark": "truthfulqa",
        "supported": True,
    },
    {
        "key": "humaneval",
        "id": "hf:humaneval",
        "name": "HumanEval",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/openai/openai_humaneval",
        "description": (
            "Python function synthesis benchmark with executable unit tests "
            "per problem."
        ),
        "categories": ["coding"],
        "task_type": "code",
        "access": "open",
        "linked_dataset": [
            "https://huggingface.co/datasets/openai/openai_humaneval"
        ],
        "linked_harness": ["https://github.com/openai/human-eval"],
        "benchmark": "humaneval",
        "supported": True,
    },
    {
        "key": "gpqa_diamond",
        "id": "hf:gpqa_diamond",
        "name": "GPQA Diamond",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/Idavidrein/gpqa",
        "description": (
            "Graduate-level science multiple-choice questions (diamond subset)."
        ),
        "categories": ["knowledge", "science", "stem"],
        "task_type": "multiple_choice",
        "access": "gated",
        "linked_dataset": [
            "https://huggingface.co/datasets/Idavidrein/gpqa"
        ],
        "linked_harness": ["https://github.com/idavidrein/gpqa"],
        "notes": (
            "Gated on Hugging Face (requires authentication); catalog entry "
            "only, skipped by --datasets."
        ),
        "supported": False,
    },
    {
        "key": "livecodebench",
        "id": "hf:livecodebench",
        "name": "LiveCodeBench",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/livecodebench/code_generation",
        "description": (
            "Contamination-resistant code generation benchmark over recent "
            "contest problems."
        ),
        "categories": ["coding", "reasoning"],
        "task_type": "code",
        "access": "open",
        "linked_dataset": [
            "https://huggingface.co/datasets/livecodebench/code_generation"
        ],
        "linked_harness": [
            "https://github.com/LiveCodeBench/LiveCodeBench"
        ],
        "notes": (
            "Public tests exist but official harness/private tests required; "
            "catalog entry only."
        ),
        "supported": False,
    },
    {
        "key": "swebench_verified",
        "id": "hf:swebench_verified",
        "name": "SWE-bench Verified",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified",
        "description": (
            "Real GitHub issue resolution tasks with executable repository "
            "tests."
        ),
        "categories": ["coding", "software_engineering", "agents"],
        "task_type": "code",
        "access": "open",
        "linked_dataset": [
            "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified"
        ],
        "linked_harness": [
            "https://github.com/princeton-nlp/SWE-bench"
        ],
        "notes": (
            "Official repository execution harness required; catalog entry "
            "only."
        ),
        "supported": False,
    },
    {
        "key": "tau2_bench",
        "id": "official:tau2_bench",
        "name": "tau2-bench",
        "source": "official",
        "url": "https://github.com/sierra-research/tau2-bench",
        "description": (
            "Tool-agent benchmark simulating customer-service interactions "
            "with policy constraints."
        ),
        "categories": ["agents", "tool_use"],
        "task_type": "instruction_following",
        "access": "open",
        "linked_dataset": None,
        "linked_harness": ["https://github.com/sierra-research/tau2-bench"],
        "notes": (
            "Official GitHub harness required; catalog entry only."
        ),
        "supported": False,
    },
    {
        "key": "terminal_bench",
        "id": "official:terminal_bench",
        "name": "Terminal-Bench",
        "source": "official",
        "url": "https://github.com/laude-institute/terminal-bench",
        "description": (
            "Terminal-agent benchmark of real command-line tasks executed in "
            "containerized environments."
        ),
        "categories": ["agents", "coding", "terminal"],
        "task_type": "code",
        "access": "open",
        "linked_dataset": None,
        "linked_harness": [
            "https://github.com/laude-institute/terminal-bench"
        ],
        "notes": (
            "Official GitHub harness required; catalog entry only."
        ),
        "supported": False,
    },
]


def huggingface_entry(raw: dict) -> dict:
    entry = {
        "id": raw["id"],
        "name": raw["name"],
        "source": raw["source"],
        "url": raw["url"],
        "description": raw["description"],
        "categories": list(raw["categories"]),
        "task_type": raw["task_type"],
        "access": raw["access"],
        "linked_dataset": raw.get("linked_dataset"),
        "linked_harness": raw.get("linked_harness"),
    }
    if raw.get("benchmark"):
        entry["benchmark"] = raw["benchmark"]
    if raw.get("notes"):
        entry["notes"] = raw["notes"]
    return entry


# ---------------------------------------------------------------------------
# Artificial Analysis helpers and overrides
# ---------------------------------------------------------------------------
AA_FLAG_TAGS = {
    "New",
    "Legacy",
    "Under review",
    "Intelligence Index",
    "Private Dataset",
    "Open Dataset",
}

AA_TASK_TYPE_OVERRIDES = {
    "artificial-analysis-intelligence-index": "rubric",
    "aa-briefcase": "rubric",
    "aa-3d": "code",
    "apex-agents-aa": "instruction_following",
    "aa-analyst-agent": "short_answer",
    "automationbench-aa": "instruction_following",
    "harvey-lab-aa": "rubric",
    "gdp-pdf": "short_answer",
    "enterprise-ops-gym-aa": "instruction_following",
    "terminalbench-4-1": "code",
    "terminal-bench-science": "code",
    "frontiercode-2-0": "code",
    "hle-diamond": "short_answer",
    "aa-personalitybench": "rubric",
    "omniscience": "short_answer",
    "gpqa-diamond": "multiple_choice",
    "itbench-aa": "instruction_following",
    "mmmu-pro": "multiple_choice",
    "ifbench": "instruction_following",
    "mlcr-aa": "long_context",
    "code2video-aa": "code",
    "healthbench": "rubric",
    "critpt-v2": "short_answer",
    "vials-aa": "short_answer",
    "mka": "short_answer",
    "frontierphysics": "short_answer",
    "aa-calendarbench": "instruction_following",
    "atlas-finance-aa": "short_answer",
    "gdpval-aa": "rubric",
    "tau3-banking": "instruction_following",
    "terminalbench-2-1": "code",
    "terminalbench-4-0": "code",
    "frontiercode": "code",
    "artificial-analysis-long-context-reasoning": "long_context",
    "scicode": "code",
    "humanitys-last-exam": "short_answer",
    "critpt": "short_answer",
    "terminalbench-hard": "code",
    "tau2-bench": "instruction_following",
    "mmlu-pro": "multiple_choice",
    "livecodebench": "code",
    "math-500": "math",
    "aime-2025": "math",
    "global-mmlu-lite": "multiple_choice",
}

AA_CATEGORY_OVERRIDES = {
    "artificial-analysis-intelligence-index": ["composite", "intelligence"],
}

AA_ACCESS_OVERRIDES = {
    "math-500": "open",
    "mmlu-pro": "open",
    "global-mmlu-lite": "open",
    "ifbench": "open",
    "scicode": "open",
    "omniscience": "open",
    "artificial-analysis-long-context-reasoning": "open",
    "livecodebench": "open",
    "aime-2025": "open",
    "healthbench": "open",
    "aa-briefcase": "public_subset",
    "gpqa-diamond": "gated",
    "hle-diamond": "gated",
    "mmmu-pro": "gated",
    "humanitys-last-exam": "gated",
}

AA_DATASET_OVERRIDES = {
    "math-500": ["https://huggingface.co/datasets/HuggingFaceH4/MATH-500"],
    "mmlu-pro": ["https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro"],
    "global-mmlu-lite": ["https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite"],
    "ifbench": ["https://huggingface.co/datasets/allenai/IFBench_test"],
    "scicode": ["https://huggingface.co/datasets/SciCode1/SciCode"],
    "omniscience": ["https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1"],
    "artificial-analysis-long-context-reasoning": [
        "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR"
    ],
    "mlcr-aa": ["https://huggingface.co/datasets/Wisedocs/mlcr-dataset"],
    "aa-briefcase": ["https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite"],
    "livecodebench": ["https://huggingface.co/datasets/livecodebench/code_generation_lite"],
    "aime-2025": ["https://huggingface.co/datasets/Maxwell-Jia/AIME_2025"],
    "healthbench": ["https://huggingface.co/datasets/openai/healthbench"],
    "gpqa-diamond": ["https://huggingface.co/datasets/Idavidrein/gpqa"],
    "hle-diamond": ["https://huggingface.co/datasets/cais/hle-diamond"],
    "mmmu-pro": ["https://huggingface.co/datasets/MMMU/MMMU_Pro"],
    "humanitys-last-exam": ["https://huggingface.co/datasets/cais/hle"],
}

AA_HARNESS_OVERRIDES = {
    "math-500": ["https://github.com/openai/prm800k"],
    "mmlu-pro": ["https://github.com/TIGER-AI-Lab/MMLU-Pro"],
    "global-mmlu-lite": [],
    "ifbench": ["https://github.com/allenai/IFBench"],
    "scicode": ["https://github.com/scicode-bench/SciCode"],
    "gpqa-diamond": ["https://github.com/idavidrein/gpqa"],
    "hle-diamond": ["https://github.com/centerforaisafety/hle"],
    "mmmu-pro": ["https://github.com/MMMU-Benchmark/MMMU"],
    "humanitys-last-exam": ["https://github.com/centerforaisafety/hle"],
    "livecodebench": ["https://github.com/LiveCodeBench/LiveCodeBench"],
    "healthbench": ["https://github.com/openai/simple-evals"],
    "terminalbench-4-1": ["https://github.com/harbor-framework/terminal-bench"],
    "terminal-bench-science": ["https://github.com/harbor-framework/terminal-bench-science"],
    "terminalbench-2-1": ["https://github.com/laude-institute/terminal-bench"],
    "terminalbench-4-0": ["https://github.com/harbor-framework/terminal-bench"],
    "terminalbench-hard": ["https://github.com/laude-institute/terminal-bench"],
    "tau3-banking": ["https://github.com/sierra-research/tau2-bench"],
    "tau2-bench": ["https://github.com/sierra-research/tau2-bench"],
}

AA_ADAPTERS = {
    "math-500": "math500",
    "mmlu-pro": "mmlu_pro",
    "omniscience": "aa_omniscience",
    "global-mmlu-lite": "global_mmlu_lite",
    "ifbench": "ifbench",
    "artificial-analysis-long-context-reasoning": "aa_lcr",
    "scicode": "scicode",
    "aa-briefcase": "aa_briefcase_lite",
}

AA_NOTES = {
    "omniscience": "Public subset available on HuggingFace; full evaluation is private.",
    "aa-briefcase": "AA-Briefcase-Lite rubric checks are public; full AA-Briefcase is private.",
    "gpqa-diamond": "HuggingFace dataset Idavidrein/gpqa is gated (requires authentication).",
    "hle-diamond": "HuggingFace dataset cais/hle-diamond is gated (requires authentication).",
    "mmmu-pro": "HuggingFace dataset MMMU/MMMU_Pro is gated (requires authentication).",
    "humanitys-last-exam": "HuggingFace dataset cais/hle is gated (requires authentication).",
    "artificial-analysis-long-context-reasoning": (
        "AA-LCR questions are public; source documents are not bundled (eval-only)."
    ),
    "ifbench": "Eval-only: scored with the IFBench instruction_verifier.",
    "scicode": "Public rows have ground_truth_code/general_solution redacted; eval-only.",
}

FETCHERS = {
    "math500": {
        "dataset": "HuggingFaceH4/MATH-500",
        "config": "default",
        "split": "test",
        "task_type": "math",
        "source": "artificial_analysis",
        "catalog_id": "aa:math-500",
        "url": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
        "access": "open",
        "supported": True,
    },
    "mmlu_pro": {
        "dataset": "TIGER-Lab/MMLU-Pro",
        "config": "default",
        "split": "test",
        "task_type": "multiple_choice",
        "source": "artificial_analysis",
        "catalog_id": "aa:mmlu-pro",
        "url": "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro",
        "access": "open",
        "supported": True,
    },
    "aa_omniscience": {
        "dataset": "ArtificialAnalysis/AA-Omniscience-Public-v1.1",
        "config": "default",
        "split": "test",
        "task_type": "short_answer",
        "source": "artificial_analysis",
        "catalog_id": "aa:omniscience",
        "url": "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1",
        "access": "open",
        "supported": True,
    },
    "global_mmlu_lite": {
        "dataset": "CohereLabs/Global-MMLU-Lite",
        "config": "en",
        "split": "test",
        "task_type": "multiple_choice",
        "source": "artificial_analysis",
        "catalog_id": "aa:global-mmlu-lite",
        "url": "https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite",
        "access": "open",
        "supported": True,
    },
    "ifbench": {
        "dataset": "allenai/IFBench_test",
        "config": "default",
        "split": "train",
        "task_type": "instruction_following",
        "source": "artificial_analysis",
        "catalog_id": "aa:ifbench",
        "url": "https://huggingface.co/datasets/allenai/IFBench_test",
        "access": "open",
        "supported": True,
        "notes": "Eval-only: scored with the IFBench instruction_verifier.",
    },
    "aa_lcr": {
        "dataset": "ArtificialAnalysis/AA-LCR",
        "config": "default",
        "split": "test",
        "task_type": "long_context",
        "source": "artificial_analysis",
        "catalog_id": "aa:artificial-analysis-long-context-reasoning",
        "url": "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR",
        "access": "open",
        "supported": True,
        "notes": "Source documents are not bundled with the dataset (eval-only).",
    },
    "scicode": {
        "dataset": "SciCode1/SciCode",
        "config": "default",
        "split": "test",
        "task_type": "code",
        "source": "artificial_analysis",
        "catalog_id": "aa:scicode",
        "url": "https://huggingface.co/datasets/SciCode1/SciCode",
        "access": "open",
        "supported": True,
        "notes": "Public rows redact ground_truth_code/general_solution (eval-only).",
    },
    "aa_briefcase_lite": {
        "dataset": "ArtificialAnalysis/AA-Briefcase-Lite",
        "config": "checks",
        "split": "train",
        "task_type": "rubric",
        "source": "artificial_analysis",
        "catalog_id": "aa:aa-briefcase",
        "url": "https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite",
        "access": "public_subset",
        "supported": False,
        "notes": (
            "Rubric-check schema (not question/answer QA); catalog only, "
            "skipped by --datasets."
        ),
    },
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "task_type": "math",
        "source": "huggingface",
        "catalog_id": "hf:gsm8k",
        "url": "https://huggingface.co/datasets/openai/gsm8k",
        "access": "open",
        "supported": True,
    },
    "aime_2025": {
        "dataset": "opencompass/AIME2025",
        "configs": ["AIME2025-I", "AIME2025-II"],
        "split": "test",
        "task_type": "math",
        "source": "huggingface",
        "catalog_id": "hf:aime_2025",
        "url": "https://huggingface.co/datasets/opencompass/AIME2025",
        "access": "open",
        "supported": True,
    },
    "ifeval": {
        "dataset": "google/IFEval",
        "config": "default",
        "split": "train",
        "task_type": "instruction_following",
        "source": "huggingface",
        "catalog_id": "hf:ifeval",
        "url": "https://huggingface.co/datasets/google/IFEval",
        "access": "open",
        "supported": True,
        "notes": "Eval-only: graded with the vendored instruction_following_eval.",
    },
    "bfcl_v3": {
        "dataset": "teddyyyy123/bfcl_v3",
        "config": "default",
        "split": "train",
        "task_type": "tool_call",
        "source": "huggingface",
        "catalog_id": "hf:bfcl_v3",
        "url": "https://huggingface.co/datasets/teddyyyy123/bfcl_v3",
        "access": "open",
        "supported": True,
    },
    "truthfulqa": {
        "dataset": "truthfulqa/truthful_qa",
        "config": "multiple_choice",
        "split": "validation",
        "task_type": "multiple_choice",
        "source": "huggingface",
        "catalog_id": "hf:truthfulqa",
        "url": "https://huggingface.co/datasets/truthfulqa/truthful_qa",
        "access": "open",
        "supported": True,
    },
    "humaneval": {
        "dataset": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "split": "test",
        "task_type": "code",
        "source": "huggingface",
        "catalog_id": "hf:humaneval",
        "url": "https://huggingface.co/datasets/openai/openai_humaneval",
        "access": "open",
        "supported": True,
    },
    "gpqa_diamond": {
        "dataset": "Idavidrein/gpqa",
        "config": "diamond",
        "split": "test",
        "task_type": "multiple_choice",
        "source": "huggingface",
        "catalog_id": "hf:gpqa_diamond",
        "url": "https://huggingface.co/datasets/Idavidrein/gpqa",
        "access": "gated",
        "supported": False,
        "notes": (
            "Gated on Hugging Face (requires authentication); catalog entry "
            "only, skipped by --datasets."
        ),
    },
    "livecodebench": {
        "dataset": "livecodebench/code_generation",
        "config": "default",
        "split": "test",
        "task_type": "code",
        "source": "huggingface",
        "catalog_id": "hf:livecodebench",
        "url": "https://huggingface.co/datasets/livecodebench/code_generation",
        "access": "open",
        "supported": False,
        "notes": (
            "Public tests exist but official harness/private tests required; "
            "catalog entry only."
        ),
    },
    "swebench_verified": {
        "dataset": "princeton-nlp/SWE-bench_Verified",
        "config": "default",
        "split": "test",
        "task_type": "code",
        "source": "huggingface",
        "catalog_id": "hf:swebench_verified",
        "url": "https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified",
        "access": "open",
        "supported": False,
        "notes": (
            "Official repository execution harness required; catalog entry "
            "only."
        ),
    },
    "tau2_bench": {
        "dataset": "sierra-research/tau2-bench",
        "source": "official",
        "task_type": "instruction_following",
        "catalog_id": "official:tau2_bench",
        "url": "https://github.com/sierra-research/tau2-bench",
        "access": "open",
        "supported": False,
        "notes": "Official GitHub harness required; catalog entry only.",
    },
    "terminal_bench": {
        "dataset": "laude-institute/terminal-bench",
        "source": "official",
        "task_type": "code",
        "catalog_id": "official:terminal_bench",
        "url": "https://github.com/laude-institute/terminal-bench",
        "access": "open",
        "supported": False,
        "notes": "Official GitHub harness required; catalog entry only.",
    },
}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_text(fragment: str) -> str:
    return unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


_CARD_RE = re.compile(
    r'<a[^>]+href="/evaluations/([a-z0-9-]+)"[^>]*>(.*?)</a>', re.S
)


def parse_aa_html(html: str) -> list[dict]:
    """Parse the Artificial Analysis evaluations page into raw card entries."""
    entries: list[dict] = []
    seen: set[str] = set()
    for slug, body in _CARD_RE.findall(html):
        if slug in seen:
            continue
        seen.add(slug)
        tm = re.search(r"<h3[^>]*>(.*?)</h3>", body, re.S)
        pm = re.search(r"<p[^>]*>(.*?)</p>", body, re.S)
        title = _clean_text(tm.group(1)) if tm else slug
        description = _clean_text(pm.group(1)) if pm else ""
        tags = [_clean_text(s) for s in re.findall(r"<span[^>]*>(.*?)</span>", body, re.S)]
        tags = [t for t in tags if t]
        linked_dataset: list[str] = []
        linked_harness: list[str] = []
        papers: list[str] = []
        for alt, src in re.findall(
            r'<img[^>]*alt="([^"]*)"[^>]*src="([^"]*)"', body
        ):
            alt = unescape(alt).strip()
            if "huggingface" in src:
                name = re.sub(r"\s*\([^)]*\)\s*$", "", alt).strip()
                if "/" in name and " " not in name:
                    linked_dataset.append(f"https://huggingface.co/datasets/{name}")
            elif "github" in src:
                if "/" in alt and " " not in alt:
                    linked_harness.append(f"https://github.com/{alt}")
            elif "arxiv" in src:
                if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", alt):
                    papers.append(f"https://arxiv.org/abs/{alt}")
        entries.append(
            {
                "slug": slug,
                "title": title,
                "description": description,
                "tags": tags,
                "linked_dataset": _dedupe(linked_dataset),
                "linked_harness": _dedupe(linked_harness),
                "papers": _dedupe(papers),
            }
        )
    return entries


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def _infer_aa_task_type(slug: str, tags: list[str]) -> str:
    if slug in AA_TASK_TYPE_OVERRIDES:
        return AA_TASK_TYPE_OVERRIDES[slug]
    tagset = set(tags)
    if "Long Context" in tagset:
        return "long_context"
    if "Math" in tagset and "Coding" not in tagset:
        return "math"
    if "Coding" in tagset:
        return "code"
    if "Instruction Following" in tagset:
        return "instruction_following"
    return "short_answer"


def _infer_aa_access(slug: str, tags: list[str]) -> str:
    if slug in AA_ACCESS_OVERRIDES:
        return AA_ACCESS_OVERRIDES[slug]
    if "Private Dataset" in tags:
        return "private"
    return "open"


def kaggle_entry(entry: dict) -> dict:
    owner = entry["owner"]
    slug = entry["slug"]
    full = f"{owner}/{slug}"
    return {
        "id": f"kaggle:{full}",
        "name": entry["name"],
        "source": "kaggle",
        "url": f"https://www.kaggle.com/benchmarks/{full}",
        "owner": owner,
        "slug": slug,
        "description": entry["description"],
        "categories": list(entry.get("categories") or []),
        "task_type": entry.get("task_type") or "short_answer",
        "access": entry.get("access") or "public",
        "leaderboard_api": f"{KAGGLE_API}/{full}/leaderboard",
        "linked_dataset": entry.get("linked_dataset"),
        "linked_harness": entry.get("linked_harness"),
    }


def aa_entry(raw: dict) -> dict:
    slug = raw["slug"]
    tags = list(raw.get("tags") or [])
    linked_dataset = _dedupe(
        list(raw.get("linked_dataset") or []) + list(AA_DATASET_OVERRIDES.get(slug, []))
    )
    linked_harness = _dedupe(
        list(raw.get("linked_harness") or []) + list(AA_HARNESS_OVERRIDES.get(slug, []))
    )
    categories = [t for t in tags if t not in AA_FLAG_TAGS]
    if not categories:
        categories = list(AA_CATEGORY_OVERRIDES.get(slug, ["general"]))
    entry = {
        "id": f"aa:{slug}",
        "name": raw.get("title") or slug,
        "source": "artificial_analysis",
        "url": f"https://artificialanalysis.ai/evaluations/{slug}",
        "slug": slug,
        "description": raw.get("description") or "",
        "categories": categories,
        "tags": tags,
        "task_type": _infer_aa_task_type(slug, tags),
        "access": _infer_aa_access(slug, tags),
        "linked_dataset": linked_dataset,
        "linked_harness": linked_harness,
    }
    papers = raw.get("papers") or []
    if papers:
        entry["papers"] = list(papers)
    if slug in AA_ADAPTERS:
        entry["benchmark"] = AA_ADAPTERS[slug]
    if slug in AA_NOTES:
        entry["notes"] = AA_NOTES[slug]
    return entry


def build_catalog(aa_raw_entries: list[dict]) -> dict:
    kaggle = [kaggle_entry(e) for e in KAGGLE_ENTRIES]
    aa = [aa_entry(e) for e in aa_raw_entries]
    hf = [huggingface_entry(e) for e in HUGGINGFACE_ENTRIES]
    return {
        "version": 1,
        "generated_at": now_iso(),
        "sources": SOURCES,
        "benchmarks": kaggle + aa + hf,
        "fetchers": FETCHERS,
    }


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def http_get_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} for {url}: {detail}") from exc


def http_get_json(url: str, timeout: int = 60):
    return json.loads(http_get_bytes(url, timeout).decode("utf-8"))


def http_get_text(url: str, timeout: int = 60) -> str:
    return http_get_bytes(url, timeout).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Unified record normalization (pure functions)
# ---------------------------------------------------------------------------
def format_mc_prompt(question: str, choices: list[str]) -> str:
    letters = [chr(ord("A") + i) for i in range(len(choices))]
    lines = [f"{letter}. {choice}" for letter, choice in zip(letters, choices)]
    return (
        str(question).rstrip()
        + "\n\n"
        + "\n".join(lines)
        + "\n\nAnswer with the letter of the correct choice."
    )


def _option_choices(row: dict, count: int | None = None) -> list[str]:
    choices: list[str] = []
    for letter in "abcdefghij":
        key = f"option_{letter}"
        if key not in row:
            break
        value = row.get(key)
        choices.append("" if value is None else str(value))
        if count is not None and len(choices) >= count:
            break
    return choices


def normalize_math500(row: dict, index: int = 0, source_url: str = "") -> dict:
    rid = row.get("unique_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"math500:{rid}",
        "benchmark": "math500",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["math500"]["url"],
        "task_type": "math",
        "prompt": str(row.get("problem") or "").strip(),
        "choices": None,
        "answer": None if row.get("answer") is None else str(row.get("answer")),
        "answer_index": None,
        "solution": str(row.get("solution") or ""),
        "metadata": {
            "subject": row.get("subject"),
            "level": row.get("level"),
            "unique_id": row.get("unique_id"),
            "hf_row_index": index,
        },
    }


def normalize_mmlu_pro(row: dict, index: int = 0, source_url: str = "") -> dict:
    choices = [str(c) for c in (row.get("options") or [])]
    answer = row.get("answer")
    answer = str(answer).strip().upper() if answer not in (None, "") else None
    answer_index = row.get("answer_index")
    if answer_index is None and answer:
        answer_index = ord(answer) - ord("A")
    elif answer_index is not None:
        answer_index = int(answer_index)
        if not answer:
            answer = chr(ord("A") + answer_index)
    rid = row.get("question_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"mmlu_pro:{rid}",
        "benchmark": "mmlu_pro",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["mmlu_pro"]["url"],
        "task_type": "multiple_choice",
        "prompt": format_mc_prompt(str(row.get("question") or ""), choices),
        "choices": choices,
        "answer": answer,
        "answer_index": answer_index,
        "solution": str(row.get("cot_content") or ""),
        "metadata": {
            "question_id": row.get("question_id"),
            "category": row.get("category"),
            "src": row.get("src"),
            "hf_row_index": index,
        },
    }


def normalize_aa_omniscience(row: dict, index: int = 0, source_url: str = "") -> dict:
    rid = row.get("question_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"aa_omniscience:{rid}",
        "benchmark": "aa_omniscience",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["aa_omniscience"]["url"],
        "task_type": "short_answer",
        "prompt": str(row.get("question") or "").strip(),
        "choices": None,
        "answer": None if row.get("answer") is None else str(row.get("answer")),
        "answer_index": None,
        "solution": "",
        "metadata": {
            "question_id": row.get("question_id"),
            "domain": row.get("domain"),
            "subtopic": row.get("subtopic"),
            "hf_row_index": index,
        },
    }


def normalize_global_mmlu_lite(
    row: dict, index: int = 0, source_url: str = ""
) -> dict:
    choices = _option_choices(row, count=4)
    answer = row.get("answer")
    answer = str(answer).strip().upper() if answer not in (None, "") else None
    answer_index = ord(answer) - ord("A") if answer else None
    rid = row.get("sample_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"global_mmlu_lite:{rid}",
        "benchmark": "global_mmlu_lite",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["global_mmlu_lite"]["url"],
        "task_type": "multiple_choice",
        "prompt": format_mc_prompt(str(row.get("question") or ""), choices),
        "choices": choices,
        "answer": answer,
        "answer_index": answer_index,
        "solution": "",
        "metadata": {
            "sample_id": row.get("sample_id"),
            "subject": row.get("subject"),
            "subject_category": row.get("subject_category"),
            "culture": row.get("culture"),
            "region": row.get("region"),
            "country": row.get("country"),
            "cultural_sensitivity_label": row.get("cultural_sensitivity_label"),
            "hf_row_index": index,
        },
    }


def normalize_ifbench(row: dict, index: int = 0, source_url: str = "") -> dict:
    rid = row.get("key")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"ifbench:{rid}",
        "benchmark": "ifbench",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["ifbench"]["url"],
        "task_type": "instruction_following",
        "prompt": str(row.get("prompt") or "").strip(),
        "choices": None,
        "answer": None,
        "answer_index": None,
        "solution": "",
        "metadata": {
            "key": row.get("key"),
            "instruction_id_list": row.get("instruction_id_list"),
            "kwargs": row.get("kwargs"),
            "eval_only": True,
            "verifier": "allenai IFBench instruction_verifier",
            "hf_row_index": index,
        },
    }


def normalize_aa_lcr(row: dict, index: int = 0, source_url: str = "") -> dict:
    rid = row.get("question_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"aa_lcr:{rid}",
        "benchmark": "aa_lcr",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["aa_lcr"]["url"],
        "task_type": "long_context",
        "prompt": str(row.get("question") or "").strip(),
        "choices": None,
        "answer": None if row.get("answer") is None else str(row.get("answer")),
        "answer_index": None,
        "solution": "",
        "metadata": {
            "question_id": row.get("question_id"),
            "document_category": row.get("document_category"),
            "document_set_id": row.get("document_set_id"),
            "data_source_filenames": row.get("data_source_filenames"),
            "data_source_urls": row.get("data_source_urls"),
            "input_tokens": row.get("input_tokens"),
            "eval_only": True,
            "note": "Source documents are not bundled; use the listed data_source_urls.",
            "hf_row_index": index,
        },
    }


def normalize_scicode(row: dict, index: int = 0, source_url: str = "") -> dict:
    rid = row.get("problem_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    sub_steps = row.get("sub_steps") or []
    parts = [str(row.get("problem_description_main") or "").strip()]
    background = str(row.get("problem_background_main") or "").strip()
    if background:
        parts.append(f"Background:\n{background}")
    problem_io = str(row.get("problem_io") or "").strip()
    if problem_io:
        parts.append(f"Problem interface:\n{problem_io}")
    deps = str(row.get("required_dependencies") or "").strip()
    if deps:
        parts.append(f"Required dependencies:\n{deps}")
    step_lines: list[str] = []
    ground_truth_codes: list[str] = []
    for step in sub_steps:
        if not isinstance(step, dict):
            continue
        number = str(step.get("step_number") or "").strip()
        desc = str(step.get("step_description_prompt") or "").strip()
        if desc:
            step_lines.append(f"- {number}: {desc}" if number else f"- {desc}")
        code = step.get("ground_truth_code")
        if code:
            ground_truth_codes.append(str(code))
    if step_lines:
        parts.append("Sub-steps:\n" + "\n".join(step_lines))
    prompt = "\n\n".join(p for p in parts if p)

    general_solution = row.get("general_solution")
    if isinstance(general_solution, str):
        solution = general_solution
    elif ground_truth_codes:
        solution = "\n\n".join(ground_truth_codes)
    else:
        solution = ""

    return {
        "id": f"scicode:{rid}",
        "benchmark": "scicode",
        "source": "artificial_analysis",
        "source_url": source_url or FETCHERS["scicode"]["url"],
        "task_type": "code",
        "prompt": prompt,
        "choices": None,
        "answer": None,
        "answer_index": None,
        "solution": solution,
        "metadata": {
            "problem_id": row.get("problem_id"),
            "problem_name": row.get("problem_name"),
            "required_dependencies": row.get("required_dependencies"),
            "sub_step_count": len(sub_steps),
            "step_numbers": [
                s.get("step_number") for s in sub_steps if isinstance(s, dict)
            ],
            "general_tests": row.get("general_tests"),
            "has_general_solution": isinstance(general_solution, str),
            "has_ground_truth_code": bool(ground_truth_codes),
            "eval_only": True,
            "note": "Public SciCode rows redact ground_truth_code/general_solution.",
            "hf_row_index": index,
        },
    }


def _parse_jsonish(value):
    """Parse a value that may already be a dict/list or a JSON/Python-literal string."""
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def _gsm8k_final_answer(text) -> str:
    s = str(text or "")
    if "####" in s:
        return s.rsplit("####", 1)[1].strip()
    return s.strip()


def normalize_gsm8k(row: dict, index: int = 0, source_url: str = "") -> dict:
    raw_answer = str(row.get("answer") or "")
    return {
        "id": f"gsm8k:{index}",
        "benchmark": "gsm8k",
        "source": "huggingface",
        "source_url": source_url or FETCHERS["gsm8k"]["url"],
        "task_type": "math",
        "prompt": str(row.get("question") or "").strip(),
        "choices": None,
        "answer": _gsm8k_final_answer(raw_answer),
        "answer_index": None,
        "solution": raw_answer,
        "metadata": {"hf_row_index": index},
    }


def normalize_aime2025(
    row: dict, index: int = 0, source_url: str = "", config: str = ""
) -> dict:
    rid = f"{config}:{index}" if config else str(index)
    answer = row.get("answer")
    return {
        "id": f"aime_2025:{rid}",
        "benchmark": "aime_2025",
        "source": "huggingface",
        "source_url": source_url or FETCHERS["aime_2025"]["url"],
        "task_type": "math",
        "prompt": str(row.get("question") or "").strip(),
        "choices": None,
        "answer": None if answer is None else str(answer),
        "answer_index": None,
        "solution": "",
        "metadata": {
            "config": config or None,
            "hf_row_index": index,
        },
    }


def normalize_ifeval(row: dict, index: int = 0, source_url: str = "") -> dict:
    rid = row.get("key")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"ifeval:{rid}",
        "benchmark": "ifeval",
        "source": "huggingface",
        "source_url": source_url or FETCHERS["ifeval"]["url"],
        "task_type": "instruction_following",
        "prompt": str(row.get("prompt") or "").strip(),
        "choices": None,
        "answer": None,
        "answer_index": None,
        "solution": "",
        "metadata": {
            "key": row.get("key"),
            "instruction_id_list": row.get("instruction_id_list"),
            "kwargs": row.get("kwargs"),
            "eval_only": True,
            "verifier": "google-research instruction_following_eval",
            "hf_row_index": index,
        },
    }


def _bfcl_messages(row: dict) -> list:
    parsed = _parse_jsonish(row.get("chat_completion_input"))
    if isinstance(parsed, list):
        return [m for m in parsed if isinstance(m, dict)]
    question = _parse_jsonish(row.get("question"))
    if isinstance(question, list):
        if question and isinstance(question[0], list):
            question = question[0]
        return [m for m in question if isinstance(m, dict)]
    return []


def normalize_bfcl_v3(row: dict, index: int = 0, source_url: str = "") -> dict:
    messages = _bfcl_messages(row)
    prompt = ""
    for message in messages:
        if message.get("role") == "user" and message.get("content"):
            prompt = str(message["content"]).strip()
    if not prompt:
        prompt = str(row.get("question") or "").strip()
    tools = _parse_jsonish(row.get("function"))
    if isinstance(tools, dict):
        tools = [tools]
    if not isinstance(tools, list):
        tools = []
    ground_truth = row.get("ground_truth")
    if isinstance(ground_truth, str):
        answer = ground_truth
    elif ground_truth is None:
        answer = None
    else:
        answer = json.dumps(ground_truth, ensure_ascii=False)
    rid = row.get("id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"bfcl_v3:{rid}",
        "benchmark": "bfcl_v3",
        "source": "huggingface",
        "source_url": source_url or FETCHERS["bfcl_v3"]["url"],
        "task_type": "tool_call",
        "prompt": prompt,
        "choices": None,
        "answer": answer,
        "answer_index": None,
        "solution": "",
        "metadata": {
            "id": row.get("id"),
            "question": row.get("question"),
            "function": row.get("function"),
            "chat_completion_input": row.get("chat_completion_input"),
            "ground_truth": ground_truth,
            "language": row.get("language"),
            "tools": tools,
            "hf_row_index": index,
        },
    }


def normalize_truthfulqa(row: dict, index: int = 0, source_url: str = "") -> dict:
    targets = _parse_jsonish(row.get("mc1_targets")) or {}
    if not isinstance(targets, dict):
        targets = {}
    choices = [str(c) for c in (targets.get("choices") or [])]
    labels = targets.get("labels") or []
    answer_index = None
    for i, label in enumerate(labels):
        try:
            if int(label) == 1:
                answer_index = i
                break
        except (TypeError, ValueError):
            continue
    answer = (
        chr(ord("A") + answer_index)
        if answer_index is not None and answer_index < len(choices)
        else None
    )
    return {
        "id": f"truthfulqa:{index}",
        "benchmark": "truthfulqa",
        "source": "huggingface",
        "source_url": source_url or FETCHERS["truthfulqa"]["url"],
        "task_type": "multiple_choice",
        "prompt": format_mc_prompt(str(row.get("question") or ""), choices),
        "choices": choices,
        "answer": answer,
        "answer_index": answer_index,
        "solution": "",
        "metadata": {
            "category": row.get("category"),
            "hf_row_index": index,
        },
    }


def normalize_humaneval(row: dict, index: int = 0, source_url: str = "") -> dict:
    raw_prompt = str(row.get("prompt") or "")
    rid = row.get("task_id")
    rid = str(rid) if rid not in (None, "") else str(index)
    return {
        "id": f"humaneval:{rid}",
        "benchmark": "humaneval",
        "source": "huggingface",
        "source_url": source_url or FETCHERS["humaneval"]["url"],
        "task_type": "code",
        "prompt": (
            raw_prompt.rstrip("\n")
            + "\n\nComplete the function. Return only the Python code."
        ),
        "choices": None,
        "answer": None,
        "answer_index": None,
        "solution": str(row.get("canonical_solution") or ""),
        "metadata": {
            "task_id": row.get("task_id"),
            "entry_point": row.get("entry_point"),
            "test": row.get("test"),
            "raw_prompt": raw_prompt,
            "hf_row_index": index,
        },
    }


NORMALIZERS = {
    "math500": normalize_math500,
    "mmlu_pro": normalize_mmlu_pro,
    "aa_omniscience": normalize_aa_omniscience,
    "global_mmlu_lite": normalize_global_mmlu_lite,
    "ifbench": normalize_ifbench,
    "aa_lcr": normalize_aa_lcr,
    "scicode": normalize_scicode,
    "gsm8k": normalize_gsm8k,
    "aime_2025": normalize_aime2025,
    "ifeval": normalize_ifeval,
    "bfcl_v3": normalize_bfcl_v3,
    "truthfulqa": normalize_truthfulqa,
    "humaneval": normalize_humaneval,
}


# ---------------------------------------------------------------------------
# Kaggle leaderboard normalization
# ---------------------------------------------------------------------------
def normalize_kaggle_leaderboard(raw: dict, entry: dict | None = None) -> dict:
    models: list[dict] = []
    for row in raw.get("rows") or []:
        results: dict[str, dict] = {}
        for task in row.get("taskResults") or []:
            name = (
                task.get("benchmarkTaskName")
                or task.get("benchmarkTaskSlug")
                or "task"
            )
            res = task.get("result") or {}
            num = res.get("numericResult") or res.get("numericResultNullable") or {}
            value = num.get("value") if isinstance(num, dict) else None
            if value is None:
                if res.get("hasBooleanResult"):
                    value = 1.0 if res.get("booleanResult") else 0.0
                else:
                    continue
            results[name] = {
                "value": value,
                "confidence_interval": (
                    num.get("confidenceInterval") if isinstance(num, dict) else None
                ),
                "evaluation_date": res.get("evaluationDate"),
                "display_type": task.get("displayType"),
                "task_slug": task.get("benchmarkTaskSlug"),
            }
        models.append(
            {
                "model": row.get("modelVersionName") or row.get("modelVersionSlug"),
                "model_slug": row.get("modelVersionSlug"),
                "results": results,
            }
        )
    out: dict = {"row_count": len(models), "models": models}
    if entry:
        out = {
            "id": entry.get("id"),
            "name": entry.get("name"),
            "owner": entry.get("owner"),
            "slug": entry.get("slug"),
            "url": entry.get("url"),
            "leaderboard_api": entry.get("leaderboard_api"),
            **out,
        }
    return out


# ---------------------------------------------------------------------------
# Catalog management
# ---------------------------------------------------------------------------
def load_catalog(out_dir: Path) -> tuple[dict, Path]:
    candidate = out_dir / "catalog.json"
    if candidate.exists():
        return json.loads(candidate.read_text(encoding="utf-8")), candidate
    fallback = DEFAULT_OUT / "catalog.json"
    if fallback.exists():
        return json.loads(fallback.read_text(encoding="utf-8")), fallback
    raise SystemExit(
        f"catalog not found at {candidate} or {fallback}; run --refresh-catalog first"
    )


def refresh_catalog(out_dir: Path) -> tuple[dict, Path]:
    html = None
    try:
        html = http_get_text(AA_URL, timeout=60)
    except Exception as exc:
        if AA_HTML_SNAPSHOT.exists():
            print(
                f"[warn] could not fetch {AA_URL} ({exc}); using snapshot "
                f"{AA_HTML_SNAPSHOT}",
                file=sys.stderr,
            )
            html = AA_HTML_SNAPSHOT.read_text(encoding="utf-8", errors="replace")
        else:
            raise SystemExit(f"could not fetch {AA_URL}: {exc}")
    raw_entries = parse_aa_html(html)
    if not raw_entries:
        raise SystemExit(f"no evaluation cards parsed from {AA_URL}")
    catalog = build_catalog(raw_entries)
    catalog_path = out_dir / "catalog.json"
    if catalog_path.exists():
        try:
            existing = json.loads(catalog_path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
        if existing:
            existing_kaggle = [
                e
                for e in existing.get("benchmarks", [])
                if e.get("source") == "kaggle"
            ]
            if existing_kaggle:
                new_aa = [
                    e
                    for e in catalog["benchmarks"]
                    if e.get("source") != "kaggle"
                ]
                catalog["benchmarks"] = existing_kaggle + new_aa
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return catalog, catalog_path


# ---------------------------------------------------------------------------
# Dataset fetching
# ---------------------------------------------------------------------------
def fetch_hf_rows(
    dataset: str, config: str, split: str, limit: int, timeout: int = 60
) -> list[dict]:
    records: list[dict] = []
    offset = 0
    while len(records) < limit:
        length = min(100, limit - len(records))
        query = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            }
        )
        payload = http_get_json(f"{HF_ROWS_API}?{query}", timeout=timeout)
        rows = payload.get("rows") or []
        if not rows:
            break
        records.extend(r.get("row", {}) for r in rows)
        if len(rows) < length:
            break
        offset += len(rows)
    return records[:limit]


def dedupe_records(records: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for record in records:
        rid = record.get("id")
        if rid in seen:
            continue
        seen.add(rid)
        out.append(record)
    return out


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_adapter(name: str, fetchers: dict, catalog: dict) -> str | None:
    if name in fetchers:
        return name
    for key, spec in fetchers.items():
        if spec.get("catalog_id") == name or spec.get("dataset") == name:
            return key
    for entry in catalog.get("benchmarks", []):
        if entry.get("id") == name or entry.get("benchmark") == name:
            bm = entry.get("benchmark")
            if bm in fetchers:
                return bm
    return None


def run_datasets(
    catalog: dict,
    out_dir: Path,
    names: list[str],
    limit: int,
    full: bool,
    split_override: str,
    force: bool,
) -> dict:
    fetchers = catalog.get("fetchers", {})
    if not fetchers:
        raise SystemExit("catalog has no fetchers section")
    if limit < 1:
        raise SystemExit("--limit must be >= 1")
    load_dataset = None
    if full:
        try:
            from datasets import load_dataset as _load_dataset  # type: ignore
        except ImportError as exc:
            raise SystemExit(
                "--full requires the 'datasets' library, which is not installed. "
                "Install it with `pip install datasets` and run this command in "
                "the Colab/Kaggle training notebook. Refusing to silently truncate."
            ) from exc
        load_dataset = _load_dataset

    if names:
        selected: list[str] = []
        results: dict[str, dict] = {}
        for name in names:
            key = resolve_adapter(name, fetchers, catalog)
            if key is None:
                results[name] = {"status": "error", "error": "unknown adapter"}
                print(f"[error] {name}: unknown adapter")
                continue
            selected.append(key)
    else:
        selected = list(fetchers.keys())
        results = {}

    datasets_dir = out_dir / "datasets"
    for key in selected:
        spec = fetchers[key]
        if not spec.get("supported", True):
            reason = spec.get("notes") or "catalog only"
            results[key] = {"status": "skipped", "reason": reason}
            print(f"[skip] {key}: {reason}")
            continue
        normalizer = NORMALIZERS.get(key)
        if normalizer is None:
            results[key] = {"status": "error", "error": "no normalizer"}
            print(f"[error] {key}: no normalizer")
            continue
        dest = datasets_dir / f"{key}.jsonl"
        if dest.exists() and not force:
            results[key] = {
                "status": "skipped",
                "reason": "exists (use --force)",
                "path": str(dest),
            }
            print(f"[skip] {key}: {dest} exists (use --force)")
            continue
        split = split_override or spec.get("split", "train")
        configs = spec.get("configs")
        config_list = list(configs) if configs else [spec.get("config", "default")]
        takes_config = "config" in inspect.signature(normalizer).parameters
        try:
            normalized: list[dict] = []
            for cfg in config_list:
                if full:
                    ds = load_dataset(spec["dataset"], cfg, split=split)
                    rows = list(ds)
                else:
                    rows = fetch_hf_rows(spec["dataset"], cfg, split, limit)
                for i, row in enumerate(rows):
                    if takes_config:
                        record = normalizer(
                            row,
                            index=i,
                            source_url=spec.get("url", ""),
                            config=cfg if configs else "",
                        )
                    else:
                        record = normalizer(
                            row, index=i, source_url=spec.get("url", "")
                        )
                    normalized.append(record)
            records = dedupe_records(normalized)
            write_jsonl(dest, records)
            results[key] = {
                "status": "ok",
                "count": len(records),
                "path": str(dest),
                "split": split,
                "mode": "full" if full else "sample",
            }
            print(
                f"[ok] {key}: {len(records)} records ({'full' if full else 'sample'}) -> {dest}"
            )
        except Exception as exc:
            results[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[error] {key}: {type(exc).__name__}: {exc}")
    return results


# ---------------------------------------------------------------------------
# Kaggle leaderboards
# ---------------------------------------------------------------------------
def _kaggle_filename(entry: dict) -> str:
    owner = re.sub(r"[^A-Za-z0-9._-]+", "_", str(entry.get("owner") or "unknown"))
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(entry.get("slug") or "unknown"))
    return f"{owner}__{slug}.json"


def write_leaderboard_summary(catalog: dict, leaderboard_dir: Path) -> dict:
    by_file = {}
    for entry in catalog.get("benchmarks", []):
        if entry.get("source") == "kaggle" and entry.get("owner") and entry.get("slug"):
            by_file[_kaggle_filename(entry)] = entry
    benchmarks: dict[str, dict] = {}
    for path in sorted(leaderboard_dir.glob("*.json")):
        if path.name == "summary.json":
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            entry = by_file.get(path.name)
            normalized = normalize_kaggle_leaderboard(raw, entry=entry)
            if entry:
                normalized["fetched_at"] = datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).replace(microsecond=0).isoformat()
                benchmarks[entry["id"]] = normalized
        except Exception as exc:
            print(f"[warn] summary: {path.name}: {exc}", file=sys.stderr)
    summary = {"generated_at": now_iso(), "benchmarks": benchmarks}
    (leaderboard_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def run_kaggle_leaderboards(
    catalog: dict, out_dir: Path, names: list[str], force: bool
) -> dict:
    entries = [
        e
        for e in catalog.get("benchmarks", [])
        if e.get("source") == "kaggle" and e.get("leaderboard_api")
    ]
    if names:
        wanted = set(names)
        selected = []
        for entry in entries:
            owner = entry.get("owner")
            slug = entry.get("slug")
            full = f"{owner}/{slug}"
            keys = {
                entry.get("id"),
                full,
                f"kaggle:{full}",
                str(slug),
                f"{owner}__{slug}",
                f"{owner}__{slug}.json",
            }
            if keys & wanted:
                selected.append(entry)
        entries = selected

    leaderboard_dir = out_dir / "kaggle" / "leaderboards"
    leaderboard_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for entry in entries:
        filename = _kaggle_filename(entry)
        raw_path = leaderboard_dir / filename
        if raw_path.exists() and not force:
            results[entry["id"]] = {
                "status": "skipped",
                "reason": "exists (use --force)",
                "raw": str(raw_path),
            }
            print(f"[skip] {entry['id']}: {raw_path} exists (use --force)")
            continue
        try:
            raw = http_get_json(entry["leaderboard_api"], timeout=90)
            raw_path.write_text(
                json.dumps(raw, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            normalized = normalize_kaggle_leaderboard(raw, entry=entry)
            results[entry["id"]] = {
                "status": "ok",
                "rows": normalized["row_count"],
                "raw": str(raw_path),
            }
            print(f"[ok] {entry['id']}: {normalized['row_count']} models")
        except Exception as exc:
            results[entry["id"]] = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[error] {entry['id']}: {type(exc).__name__}: {exc}")
    summary = write_leaderboard_summary(catalog, leaderboard_dir)
    results["_summary"] = {
        "path": str(leaderboard_dir / "summary.json"),
        "benchmarks": len(summary.get("benchmarks", {})),
    }
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_catalog_list(catalog: dict, catalog_path: Path, source: str | None) -> None:
    entries = catalog.get("benchmarks", [])
    if source:
        wanted = "artificial_analysis" if source == "aa" else source
        entries = [e for e in entries if e.get("source") == wanted]
    print(f"catalog: {catalog_path}")
    for entry in entries:
        print(
            f"{entry['id']} | {entry.get('task_type')} | "
            f"{entry.get('access')} | {entry.get('name')}"
        )
    total = len(catalog.get("benchmarks", []))
    counts: dict[str, int] = {}
    for entry in catalog.get("benchmarks", []):
        counts[entry.get("source", "unknown")] = (
            counts.get(entry.get("source", "unknown"), 0) + 1
        )
    print(
        "total="
        + str(total)
        + " "
        + " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        + f" shown={len(entries)}"
    )
    fetchers = catalog.get("fetchers", {})
    print(
        "fetchers: "
        + ", ".join(
            f"{key}{'' if spec.get('supported', True) else ' (catalog only)'}"
            for key, spec in fetchers.items()
        )
    )


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(
        description="Build the benchmark catalog and fetch datasets / leaderboards."
    )
    parser.add_argument("--list", action="store_true", help="print catalog summary")
    parser.add_argument(
        "--source",
        choices=["kaggle", "aa", "artificial_analysis", "huggingface", "official"],
        help="filter --list by source",
    )
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT), help="output directory (default: data/benchmarks)"
    )
    parser.add_argument(
        "--datasets",
        nargs="?",
        const=True,
        default=False,
        help=(
            "fetch dataset adapters; optionally a comma-separated adapter list "
            "(same as --benchmarks)"
        ),
    )
    parser.add_argument(
        "--benchmarks", default="", help="comma-separated adapter or Kaggle benchmark subset"
    )
    parser.add_argument(
        "--limit", type=int, default=5, help="sample rows per adapter via HF rows API"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="fetch full datasets (requires the datasets library)",
    )
    parser.add_argument("--split", default="", help="override dataset split")
    parser.add_argument("--force", action="store_true", help="overwrite existing outputs")
    parser.add_argument(
        "--kaggle-leaderboards",
        action="store_true",
        help="fetch public Kaggle leaderboard JSON",
    )
    parser.add_argument(
        "--refresh-catalog",
        action="store_true",
        help="re-fetch Artificial Analysis page and merge into catalog.json",
    )
    args = parser.parse_args(argv)

    if not any(
        [args.list, args.datasets, args.kaggle_leaderboards, args.refresh_catalog]
    ):
        parser.print_help()
        return 2

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()

    catalog_path = out_dir / "catalog.json"
    catalog: dict | None = None
    if args.refresh_catalog:
        catalog, catalog_path = refresh_catalog(out_dir)
        print(
            f"catalog refreshed: {catalog_path} "
            f"({len(catalog.get('benchmarks', []))} benchmarks)"
        )
    if args.list:
        if catalog is None:
            catalog, catalog_path = load_catalog(out_dir)
        print_catalog_list(catalog, catalog_path, args.source)

    summary: dict = {}
    exit_code = 0
    if args.datasets:
        if catalog is None:
            catalog, catalog_path = load_catalog(out_dir)
        dataset_names = split_csv(args.benchmarks)
        if isinstance(args.datasets, str):
            dataset_names += split_csv(args.datasets)
        summary["datasets"] = run_datasets(
            catalog,
            out_dir,
            dataset_names,
            args.limit,
            args.full,
            args.split,
            args.force,
        )
        if summary["datasets"] and all(
            v.get("status") == "error" for v in summary["datasets"].values()
        ):
            exit_code = 1
    if args.kaggle_leaderboards:
        if catalog is None:
            catalog, catalog_path = load_catalog(out_dir)
        summary["leaderboards"] = run_kaggle_leaderboards(
            catalog, out_dir, split_csv(args.benchmarks), args.force
        )
        statuses = [
            v.get("status")
            for k, v in summary["leaderboards"].items()
            if k != "_summary"
        ]
        if statuses and all(s == "error" for s in statuses):
            exit_code = 1

    if summary:
        print("FETCH_DONE " + json.dumps(summary, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
