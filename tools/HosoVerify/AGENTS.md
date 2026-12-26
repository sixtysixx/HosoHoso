# HosoVerify

Central test and check tree for HosoHoso.

- `tests/Python/`: Python unittest modules for tools and features.
- `tests/cpp/`: C++/CUDA ctest sources and Lean invariants.
- `checks/python/`: invariant checks, community checks, release helpers.
- `checks/shell/`: shell invariant checks and sanitizer runner.
- `port/` and `patches/`: porting helpers and local patches.

Run the narrowest check that covers a change. Do not move test logic back
into feature directories; add it here and reference it from the feature's
README when needed.
