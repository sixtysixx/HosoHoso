# Batch tests and bench

Back to [batched decoding](batching.md).

## Tests and bench

- **Kernel parity:** each segment-aware kernel against the same segments run one call each, bitwise
  (`<model>_kernels_parity`).
- **Batch check** (`--diag-batch-check`, `model/batch_check.hpp`): through the session interface only, windows of 1 to 3
  rows of each session alone from a fresh start (the prompt read again from position 0, twice: a session that does not repeat
  itself alone is reported, since its bits depend on its history), then the same windows with every session started fresh and
  batched in order, in reverse order and in pairs; every row's pick and each window's logits bitwise the alone run's. A
  window is compared only with one that followed the same windows: a session's state moves with each window it runs, so a
  solo window and a batch window run one after the other on the same state are not comparable.
  The control pass reruns the company pass from a fresh start and must match it bitwise: it shows a late commit.
- **CLI identity:** greedy tokens of the branch against main, plain and drafted (`--spec 1` and default), short and 16K
  prompts: one slot is unchanged.
- **Serve identity** (`tools/HosoVerify/checks/python/batch_identity.py`): each prompt first in a one-slot engine, then in an engine
  of N slots (`--max-running N`) alone in slot 0 and all together, one per slot; every slot's tokens must equal the one-slot run's, greedy,
  at 2, 4 and 8 slots; `--prompt-tokens N` cuts the prompts short, so they take the windowed read.
- **Throughput:** the same tool's aggregate tokens per second (every slot's tokens over the wall time from the first slot's
  start to the last one's end) at 1, 2, 4 and 8 slots, drafting on and with `--spec 1`, main against the branch, the bench
  fixtures (conv, struct, prose). Label every result with its cards and power limits. Main's numbers are the in-turn
  windows. Results live on the benchmark pages, not here.
- **CTest:** `model_layering` and the CPU tests without a GPU.
