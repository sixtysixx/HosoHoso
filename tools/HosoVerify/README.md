# HosoVerify

HosoVerify holds the repository's tests and checks, separated by language:

```text
tools/HosoVerify/
├── tests/Python/     Python unit and tool tests
├── tests/cpp/        C++/CUDA tests (ctest) and Lean invariants
├── tests/rust/       HosoHarness Rust tests and mock servers
├── checks/python/    Python repository checks and release/community scripts
├── checks/shell/     Shell invariant checks and sanitizer runner
├── port/             Architecture porting helpers
└── patches/          Local patches
```

## Commands

```sh
# C++/CUDA tests (after a configured build)
ctest --test-dir build -L cpu -j 8 --output-on-failure

# Python server tests
python -m unittest discover -s server/tests -t .

# Python tool tests
python -m unittest discover -s tools/HosoVerify/tests/Python -t .

# Repository checks
python tools/HosoVerify/checks/python/check_model_layering.py
bash tools/HosoVerify/checks/shell/check_stderr_logging.sh
```

## Conventions

- Keep tests in the language directory that matches their runtime.
- Keep `.allow` lists beside the check scripts that read them.
- A check that needs the repository root must compute it from its own path
  after the move; do not rely on the old `tools/` depth.
