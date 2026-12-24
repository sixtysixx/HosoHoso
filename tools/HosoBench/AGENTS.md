# HosoBench

Benchmark and evaluation tooling for HosoHoso.

- `benchmarks/`: dataset catalog, adapters, fetcher, runner, model matrix, SFT
  data, DistillKit launcher, Lean facts.
- `scripts/`: shell-facing evaluation runners and report renderers.
- `quality_suite/`: KLD/top-1 scoring and extraction.

Keep dataset adapters model-agnostic and read results from the benchmark docs.
Run the narrowest test that covers a change; catalog tests live in
`tools/HosoVerify/tests/Python/test_benchmarks_catalog.py`.
