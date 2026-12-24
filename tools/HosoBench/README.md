# HosoBench

Benchmarks, evaluation runners, and the quality suite for HosoHoso.

- `benchmarks/`: dataset catalog and adapters, fetcher, runner, model matrix,
  SFT data generation, DistillKit launcher, Lean facts.
- `scripts/`: `eval_suite.py`, `run_benchmarks.py`, `summarize.py`, and report
  renderers.
- `quality_suite/`: KLD/top-1 scoring, extraction, and reference helpers.

```sh
python tools/HosoBench/benchmarks/fetch_benchmarks.py --datasets --limit 5
python tools/HosoBench/benchmarks/run_benchmarks.py --base-url http://127.0.0.1:8080/v1 \
  --model local-model --datasets math500,mmlu_pro --limit 5
python tools/HosoBench/scripts/eval_suite.py --bench ifeval --limit 20 \
  --tag smoke --model local-model --base-url http://127.0.0.1:8080
```

Docs: [benchmarks](../docs/benchmarks/index.md),
[quality suite](../docs/precision/quality-suite.md).
