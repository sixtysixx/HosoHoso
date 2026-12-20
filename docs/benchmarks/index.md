# Benchmarks and benchmark-derived fine-tuning

This page covers the benchmark tooling: a catalog of public benchmarks from
[Kaggle Benchmarks](https://www.kaggle.com/benchmarks) and
[Artificial Analysis Evaluations](https://artificialanalysis.ai/evaluations),
adapters that download open datasets into one unified JSONL schema, a runner
that scores a local Swaggifier server, and a converter that turns benchmark records
into supervised fine-tuning (SFT) text for `tools/swaggifier/finetune/train_knowledge.py`.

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

The catalog is stored in `data/benchmarks/catalog.json`. Each entry records the
benchmark id, source, source URL, task type, dataset/harness links where known,
and whether a local dataset adapter exists. Kaggle leaderboard snapshots are
saved alongside the catalog under `data/benchmarks/`.

## Open dataset adapters

These datasets are public on Hugging Face and are fetched through the
datasets-server `/rows` API (or the `datasets` library when installed):

| Benchmark id       | Hugging Face dataset                                                                                                           | Config / split      | Task type               |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------ | ------------------- | ----------------------- |
| `math500`          | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)                                               | `default` / `test`  | `math`                  |
| `mmlu_pro`         | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)                                                       | `default` / `test`  | `multiple_choice`       |
| `aa_omniscience`   | [ArtificialAnalysis/AA-Omniscience-Public-v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) | `default` / `test`  | `short_answer`          |
| `global_mmlu_lite` | [CohereLabs/Global-MMLU-Lite](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite)                                     | `en` / `test`       | `multiple_choice`       |
| `ifbench`          | [allenai/IFBench_test](https://huggingface.co/datasets/allenai/IFBench_test)                                                   | `default` / `train` | `instruction_following` |
| `aa_lcr`           | [ArtificialAnalysis/AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR)                                         | `default` / `test`  | `long_context`          |
| `scicode`          | [SciCode1/SciCode](https://huggingface.co/datasets/SciCode1/SciCode)                                                           | `default` / `test`  | `code`                  |

`aa_briefcase_lite` ([ArtificialAnalysis/AA-Briefcase-Lite](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite))
is rubric-structured rather than question/answer, so it appears in the catalog
without a dataset adapter. Gated or unavailable datasets such as GPQA, HLE, and
MMMU-Pro are linked from the catalog but skipped by the fetcher with a clear
message.

## Commands

List the catalog:

```bash
python tools/benchmarks/fetch_benchmarks.py --list
```

Fetch a small sample of every open dataset adapter into
`data/benchmarks/datasets/<benchmark_id>.jsonl`:

```bash
python tools/benchmarks/fetch_benchmarks.py --datasets --limit 5
```

Omit `--limit` to fetch the full split when the `datasets` library is
available; otherwise the datasets-server API is sampled with the requested
limit. Fetch public Kaggle leaderboards for catalog entries that have one:

```bash
python tools/benchmarks/fetch_benchmarks.py --kaggle-leaderboards
```

Run benchmarks against a local Swaggifier server (OpenAI-compatible endpoint):

```bash
python tools/benchmarks/run_benchmarks.py \
  --base-url http://127.0.0.1:8099/v1 \
  --model Qwen4-35B-A3B-Abliterated \
  --datasets math500,mmlu_pro --limit 5
```

Generate benchmark-derived SFT text for fine-tuning:

```bash
python tools/benchmarks/make_finetune_data.py --out-dir data/benchmarks/finetune
```

## Fine-tuning notebook

`notebooks/finetune_qwen4_benchmarks.ipynb` is a self-contained Colab/Kaggle
notebook that installs `notebooks/requirements.txt`, generates or uploads
benchmark-derived SFT JSONL, and runs the QLoRA fine-tune through
`tools/swaggifier/finetune/train_knowledge.py`, exporting a merged bf16 Hugging Face
checkpoint for GGUF/Swaggifier conversion. On Kaggle, enable a GPU accelerator and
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

- `source` is `"kaggle"` or `"artificial_analysis"`.
- `task_type` is one of `multiple_choice`, `math`, `short_answer`,
  `long_context`, `instruction_following`, `code`, or `rubric`.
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

`long_context`, `instruction_following`, `code`, and `rubric` records are saved
with model responses but are **not scored** locally: `aa_lcr` does not bundle
its source documents, `ifbench` requires the external `instruction_verifier`
scoring harness, `scicode` is a multi-step code benchmark with its own test
harness, and rubric checks need a rubric grader. Treat their outputs as
generation artifacts for external evaluation, not pass/fail numbers.

## Benchmark-derived SFT format

`make_finetune_data.py` converts benchmark records (excluding held-out
evaluation splits you choose to reserve) into JSONL where each line is:

```json
{ "text": "<formatted prompt>\n\n<worked solution or canonical answer>" }
```

This is the same `{"text": ...}` corpus format consumed by
`tools/swaggifier/finetune/train_knowledge.py` and the knowledge pipeline described in
[Swaggifier](../compression/index.md) ([Swaggified Compression](../compression/compression.md), [Swaggified Finetune](../compression/finetune.md)). For math and code records the solution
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
