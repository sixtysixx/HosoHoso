# Benchmarks and benchmark-derived fine-tuning

This page covers the benchmark tooling: a catalog of public benchmarks from
[Kaggle Benchmarks](https://www.kaggle.com/benchmarks),
[Artificial Analysis Evaluations](https://artificialanalysis.ai/evaluations),
[Hugging Face Datasets](https://huggingface.co/datasets), and official upstream
harnesses, adapters that download open datasets into one unified JSONL schema,
a runner that scores a local HosoHoso server, a manifest-driven model/preset
matrix runner, and a converter that turns benchmark records into supervised
fine-tuning (SFT) text for `tools/HosoFinetune/train_knowledge.py`.

## Sources

- **Kaggle Benchmarks:** <https://www.kaggle.com/benchmarks>. The catalog lists
  benchmark metadata (title, owner/slug, description, tags, links). Public
  leaderboards are available from the unauthenticated API endpoint
  `https://www.kaggle.com/api/v1/benchmarks/<owner>/<slug>/leaderboard`
  (for example `open-benchmarks/scicode`). Private tasks and private
  leaderboards are not reachable without Kaggle credentials and are not fetched.
- **Artificial Analysis Evaluations:** <https://artificialanalysis.ai/evaluations>.
  The catalog lists all published evaluations (for example `aa-briefcase`,
  `omniscience`, `gpqa-diamond`, `ifbench`, `mmlu-pro`, `math-500`,
  `scicode`, `artificial-analysis-long-context-reasoning`), with links to the
  evaluation page and, where one exists, the public dataset or harness.
- **Hugging Face Datasets:** <https://huggingface.co/datasets>. Open datasets
  are sampled through the datasets-server `/rows` API (`gsm8k`, `aime_2025`,
  `ifeval`, `bfcl_v3`, `truthfulqa`, `humaneval`); gated or harness-dependent
  entries (`gpqa_diamond`, `livecodebench`, `swebench_verified`) stay in the
  catalog as links and are skipped by the fetcher with a reason.
- **Official benchmark harnesses:** <https://github.com>. Catalog-only entries
  whose datasets and execution harnesses are maintained upstream
  (`tau2_bench`, `terminal_bench`).

The catalog is stored in `data/benchmarks/catalog.json`. Each entry records the
benchmark id, source, source URL, task type, dataset/harness links where known,
and whether a local dataset adapter exists. Kaggle leaderboard snapshots are
saved alongside the catalog under `data/benchmarks/`.

## Open dataset adapters

These datasets are public on Hugging Face and are fetched through the
datasets-server `/rows` API (or the `datasets` library when installed):

| Benchmark id       | Hugging Face dataset                                                                                                           | Config / split                       | Task type               |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------ | ----------------------- |
| `math500`          | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)                                               | `default` / `test`                   | `math`                  |
| `mmlu_pro`         | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)                                                       | `default` / `test`                   | `multiple_choice`       |
| `aa_omniscience`   | [ArtificialAnalysis/AA-Omniscience-Public-v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) | `default` / `test`                   | `short_answer`          |
| `global_mmlu_lite` | [CohereLabs/Global-MMLU-Lite](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite)                                     | `en` / `test`                        | `multiple_choice`       |
| `ifbench`          | [allenai/IFBench_test](https://huggingface.co/datasets/allenai/IFBench_test)                                                   | `default` / `train`                  | `instruction_following` |
| `aa_lcr`           | [ArtificialAnalysis/AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR)                                         | `default` / `test`                   | `long_context`          |
| `scicode`          | [SciCode1/SciCode](https://huggingface.co/datasets/SciCode1/SciCode)                                                           | `default` / `test`                   | `code`                  |
| `gsm8k`            | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)                                                                   | `main` / `test`                      | `math`                  |
| `aime_2025`        | [opencompass/AIME2025](https://huggingface.co/datasets/opencompass/AIME2025)                                                   | `AIME2025-I`, `AIME2025-II` / `test` | `math`                  |
| `ifeval`           | [google/IFEval](https://huggingface.co/datasets/google/IFEval)                                                                 | `default` / `train`                  | `instruction_following` |
| `bfcl_v3`          | [teddyyyy123/bfcl_v3](https://huggingface.co/datasets/teddyyyy123/bfcl_v3)                                                     | `default` / `train`                  | `tool_call`             |
| `truthfulqa`       | [truthfulqa/truthful_qa](https://huggingface.co/datasets/truthfulqa/truthful_qa)                                               | `multiple_choice` / `validation`     | `multiple_choice`       |
| `humaneval`        | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval)                                             | `openai_humaneval` / `test`          | `code`                  |

Catalog-only entries (no local dataset adapter, skipped with a reason):

| Key                 | Source       | URL                                                                                                  | Task type               | Reason                                          |
| ------------------- | ------------ | ---------------------------------------------------------------------------------------------------- | ----------------------- | ----------------------------------------------- |
| `gpqa_diamond`      | Hugging Face | [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa)                                   | `multiple_choice`       | Gated on Hugging Face (requires authentication) |
| `livecodebench`     | Hugging Face | [livecodebench/code_generation](https://huggingface.co/datasets/livecodebench/code_generation)       | `code`                  | Official harness/private tests required         |
| `swebench_verified` | Hugging Face | [princeton-nlp/SWE-bench_Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) | `code`                  | Official repository execution harness required  |
| `tau2_bench`        | Official     | [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)                          | `instruction_following` | Official GitHub harness required                |
| `terminal_bench`    | Official     | [laude-institute/terminal-bench](https://github.com/laude-institute/terminal-bench)                  | `code`                  | Official GitHub harness required                |

`aa_briefcase_lite` ([ArtificialAnalysis/AA-Briefcase-Lite](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite))
is rubric-structured rather than question/answer, so it appears in the catalog
without a dataset adapter. Gated or unavailable datasets such as GPQA, HLE, and
MMMU-Pro are linked from the catalog but skipped by the fetcher with a clear
message.

## Commands

List the catalog:

```bash
python tools/HosoBench/benchmarks/fetch_benchmarks.py --list
```

Fetch a small sample of every open dataset adapter into
`data/benchmarks/datasets/<benchmark_id>.jsonl`:

```bash
python tools/HosoBench/benchmarks/fetch_benchmarks.py --datasets --limit 5
```

Omit `--limit` to fetch the full split when the `datasets` library is
available; otherwise the datasets-server API is sampled with the requested
limit. Fetch public Kaggle leaderboards for catalog entries that have one:

```bash
python tools/HosoBench/benchmarks/fetch_benchmarks.py --kaggle-leaderboards
```

Run benchmarks against a local HosoHoso server (OpenAI-compatible endpoint):

```bash
python tools/HosoBench/benchmarks/run_benchmarks.py \
  --base-url http://127.0.0.1:8099/v1 \
  --model Qwen4-35B-A3B-Abliterated \
  --datasets math500,mmlu_pro --limit 5
```

Run the official IFEval and HumanEval runners (IFEval reads
`data/benchmarks/datasets/ifeval.jsonl` and grades strict/loose with the
vendored Google Research evaluator; HumanEval executes generated code in an
isolated temp directory with `-I`, cleared `PYTHONPATH`, and a 15 s timeout):

```bash
python tools/HosoBench/scripts/eval_suite.py --bench ifeval_jsonl --tag <tag> --model <alias> --limit 50
python tools/HosoBench/scripts/eval_suite.py --bench humaneval --tag <tag> --model <alias> --limit 50
```

Generate and run the deterministic tool-calling smoke suite:

```bash
python tools/HosoBench/benchmarks/tool_calling.py \
  --base-url http://127.0.0.1:8099/v1 --model <alias>
```

Run the manifest-driven model/preset matrix (one server on 127.0.0.1:8099 at a
time, speed + accuracy + tool calling + vision smoke, evidence under `--out`):

```bash
python tools/HosoBench/benchmarks/run_model_matrix.py \
  --matrix data/benchmarks/model_matrix.json \
  --out results/benchmarks/<run-tag> \
  --benchmarks mmlu_pro,math500,gsm8k,aime_2025,truthfulqa,ifeval_jsonl,humaneval,bfcl_v3,tool_calling \
  --limit 50 --speed --tool-calling --vision-smoke
```

`--dry-run` prints every planned command without starting a server. The
manifest records each model's source URL, license, size, SHA-256, preset,
context/KV/vision settings, and benchmark list; free downloads live under
`models/downloaded/` (ignored by git) and are never committed.

Measured results: [results.md](results.md) ([results.pdf](results.pdf)) and
[qwen4-ft-abliterated.md](qwen4-ft-abliterated.md); PDF: [index.pdf](index.pdf).

### Related files and tool map

| Path                                                                                                                   | Contents                                                    |
| ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| [`tools/HosoBench/benchmarks/fetch_benchmarks.py`](../../tools/HosoBench/benchmarks/fetch_benchmarks.py)               | Catalog listing, dataset adapters, Kaggle leaderboard fetch |
| [`tools/HosoBench/benchmarks/run_benchmarks.py`](../../tools/HosoBench/benchmarks/run_benchmarks.py)                   | OpenAI-compatible local server runner and scorer            |
| [`tools/HosoBench/benchmarks/run_model_matrix.py`](../../tools/HosoBench/benchmarks/run_model_matrix.py)               | Manifest-driven model/preset matrix runner                  |
| [`tools/HosoBench/benchmarks/make_finetune_data.py`](../../tools/HosoBench/benchmarks/make_finetune_data.py)           | Benchmark records to `{"text": ...}` SFT JSONL              |
| [`tools/HosoBench/benchmarks/distillkit_sft.py`](../../tools/HosoBench/benchmarks/distillkit_sft.py)                   | DistillKit `DistillationTrainer` + QLoRA launcher           |
| [`tools/HosoBench/benchmarks/tool_calling.py`](../../tools/HosoBench/benchmarks/tool_calling.py)                       | Deterministic tool-calling smoke suite                      |
| [`tools/HosoBench/benchmarks/lean_facts.py`](../../tools/HosoBench/benchmarks/lean_facts.py)                           | Facts exported to the Lean invariant model                  |
| [`tests/lean/BenchmarkInvariants.lean`](../../tests/lean/BenchmarkInvariants.lean)                                     | Lean model of benchmark invariants                          |
| [`tools/HosoVerify/tests/Python/test_benchmarks_lean.py`](../../tools/HosoVerify/tests/Python/test_benchmarks_lean.py) | Lean invariant tests                                        |
| [`data/benchmarks/model_matrix.json`](../../data/benchmarks/model_matrix.json)                                         | Model/preset matrix manifest                                |
| [`data/benchmarks/catalog.json`](../../data/benchmarks/catalog.json)                                                   | Benchmark catalog                                           |
| [`tools/HosoBench/scripts/eval_suite.py`](../../tools/HosoBench/scripts/eval_suite.py)                                 | IFEval and HumanEval runners                                |
| [`docs/benchmarks/results.md`](results.md)                                                                             | Measured matrix results, reduced limits, NOT MEASURED rows  |
| [`docs/benchmarks/qwen4-ft-abliterated.md`](qwen4-ft-abliterated.md)                                                   | Qwen4 FT abliterated results and paired baseline re-grades  |
| [`docs/benchmarks/results.pdf`](results.pdf)                                                                           | PDF of the matrix results                                   |
| [`docs/benchmarks/index.pdf`](index.pdf)                                                                               | PDF of this page                                            |

Generate benchmark-derived SFT text for fine-tuning:

```bash
python tools/HosoBench/benchmarks/make_finetune_data.py --out-dir data/benchmarks/finetune
```

## Fine-tuning notebook

`notebooks/finetune_qwen4_benchmarks.ipynb` is a self-contained Colab/Kaggle
notebook that installs `notebooks/requirements.txt`, generates or uploads
benchmark-derived SFT JSONL, and runs the QLoRA fine-tune through
`tools/HosoFinetune/train_knowledge.py`, exporting a merged bf16 Hugging Face
checkpoint for GGUF/HosoHoso conversion. On Kaggle, enable a GPU accelerator and
add the datasets/training files as notebook inputs; on Colab, mount Google
Drive or upload the train/val JSONL. The notebook accepts the output of
`make_finetune_data.py` directly.

## Unified JSONL schema

Every dataset adapter and runner record is one JSON object per line:

```json
{
  "id": "<benchmark_id>:<record_id>",
  "benchmark": "<benchmark_id>",
  "source": "kaggle",
  "source_url": "https://...",
  "task_type": "multiple_choice",
  "prompt": "fully formatted user prompt",
  "choices": ["A. ...", "B. ..."],
  "answer": "A",
  "answer_index": 0,
  "solution": "optional worked solution or rationale",
  "metadata": {}
}
```

- `source` is `"kaggle"`, `"artificial_analysis"`, `"huggingface"`, or
  `"official"`.
- `task_type` is one of `multiple_choice`, `math`, `short_answer`,
  `long_context`, `instruction_following`, `code`, `rubric`, or `tool_call`.
- `prompt` is ready to send to a chat model. For multiple choice it includes
  the lettered choices and an answer-format instruction.
- `choices` is a list or `null`; `answer` is the canonical answer string or
  letter or `null`; `answer_index` is the matching zero-based index or `null`.
- `solution` is a worked solution or rationale when the source provides one,
  otherwise `""`.
- `metadata` preserves source-specific fields (subject, category, difficulty,
  culture, instruction ids, and so on).

## Scoring behavior

`run_benchmarks.py` scores `multiple_choice`, `math`, and `short_answer`
records:

- **Multiple choice:** extracts the predicted letter (or matches a choice) and
  compares it with `answer` / `answer_index`.
- **Math:** normalizes the final answer and compares it with the canonical
  `answer`, accepting equivalent numeric/symbolic forms where supported.
- **Short answer:** normalizes casing/whitespace/punctuation and checks for the
  canonical answer.
- **Tool call:** sends `metadata.tools` as OpenAI `tools` with
  `tool_choice: "auto"`, parses `message.tool_calls` into `{name, arguments}`
  (arguments parsed as JSON objects), and scores `1` only when every expected
  call matches in order; malformed arguments score `0` and missing/unparseable
  ground truth scores `None`. The summary includes `tool_call_accuracy` and each
  result record stores the parsed `tool_calls`.

`long_context`, `instruction_following`, `code`, and `rubric` records are saved
with model responses but are **not scored** locally by `run_benchmarks.py`:
`aa_lcr` does not bundle its source documents, `ifbench` requires the external
`instruction_verifier` scoring harness, `scicode` is a multi-step code benchmark
with its own test harness, and rubric checks need a rubric grader. `ifeval` is
graded by `tools/HosoBench/scripts/eval_suite.py --bench ifeval_jsonl` with the vendored strict
and loose evaluators; `humaneval` is graded by `tools/HosoBench/scripts/eval_suite.py --bench
humaneval` by executing `prompt + response + test` in an isolated subprocess.

## Benchmark-derived SFT format

`make_finetune_data.py` converts benchmark records (excluding held-out
evaluation splits you choose to reserve) into JSONL where each line is:

```json
{ "text": "<formatted prompt>\n\n<worked solution or canonical answer>" }
```

This is the same `{"text": ...}` corpus format consumed by
`tools/HosoFinetune/train_knowledge.py` and the knowledge pipeline described in the
[HosoHoso component index](../compression/index.md) ([HosoHoso Compression](../compression/compression.md), [HosoHoso Finetune](../compression/finetune.md)). For math and code records the solution
field is used when present; for multiple choice and short answer the canonical
answer is used as the target. The script writes `train.jsonl` and `val.jsonl`
under `--out-dir` so the notebook can train and evaluate directly.

## Honest limitations

- **Kaggle:** only public benchmark metadata and public leaderboard endpoints
  are accessible. Private tasks, private leaderboards, and tasks requiring
  Kaggle authentication are not fetched.
- **Gated datasets:** GPQA, Humanity's Last Exam (HLE), and MMMU-Pro are gated
  or unavailable without credentials. They remain catalog links and are skipped
  by adapters with a message.
- **Artificial Analysis:** several AA evaluations are private or run on
  proprietary harnesses; only the public evaluation pages and the open datasets
  listed above are available locally.
- **Contamination risk:** training on benchmark questions can inflate scores on
  those same benchmarks and does not imply general capability. Do not train on
  the split you report, and evaluate on held-out splits or benchmarks the model
  has not seen.
- **Unscored tasks:** local runs do not reproduce official harness scoring for
  long-context, instruction-following, code, or rubric benchmarks. Use the
  official harnesses for comparable leaderboard numbers.
- **Sampling:** without the `datasets` library, dataset fetches are samples via
  the datasets-server API limited by `--limit`; full-split numbers require the
  full download.
- **Tool calling:** BFCL v3 scoring compares exact JSON arguments in order; it
  does not unwrap BFCL's list-wrapped scalar ground-truth values or run the
  official AST/executable BFCL checker. The deterministic `tool_calling` suite
  is a small smoke set, not a leaderboard.
- **HumanEval:** the runner executes untrusted generated code only in a fresh
  temp directory with `-I`, cleared `PYTHONPATH`, and a 15 s timeout; it is not a
  container sandbox.
- **Free models:** Muse-Glimmer 1.5 30B GGUF is Apache-2.0
  (`meta-models/Muse-Glimmer-1.5-30B-GGUF`); NVIDIA Nemotron 3.5 Bolt E4B is
  OpenMDW-1.1 (post-trained on Gemma 4, Apache-2.0) via
  `bartowski/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`. Weights are downloaded under
  `models/downloaded/`, checked by SHA-256, and never committed.
- **Matrix coverage:** all 13 local variants run sequentially on one RTX 4080 SUPER 16 GB (`sm_89`);
  `max_context` is 8192 for chat benchmark runs, and per-benchmark limits are
  recorded in [results.md](results.md). `inkling-mx8` runs on `sm_89` through the
  Ada FP8 fallback in `engine/src/prefill/moe_mxfp8.cu` (enabled in
  `engine/src/models/inkling2/prompt.cpp`); native compression presets are labels of
  the shipped packs, and PPL/KLD are only reported when a matching reference
  exists under `models/`.
- **Prose extraction:** `gsm8k`, `mmlu_pro`, and `truthfulqa` regex extraction
  expects boxed or prefixed answers and can under-score concise prose responses.
