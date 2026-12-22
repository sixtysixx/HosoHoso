# Server operations and diagnostics

Back to [running the server](running.md).

## Prompts beside decoding slots

A prompt of up to 16,384 tokens is read at once, and the slots wait a few seconds. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.
When the card has free memory for the read's buffers, the read keeps them outside the expert cache, which leaves the
decoding slots' experts where they are, so it does not change their replies. On a card without that room the read
borrows the cache's last slots, and a reply decoding beside it can then differ by near-ties.

## Request timing fields

The API's `timings` object and the matching `done`-line values are request-level wall-clock totals, not single-window CUDA timings. `prompt_ms` covers prompt reading; `decode_ms` covers decoding after prompt setup, including host time and gaps between decode windows or engine passes that belong to the request. A request that moves between solo and batch execution accumulates the applicable parts, so compare these fields with other request-level measurements. Use the engine log or `hosohoso-bench` window metrics when you need a per-window or kernel-oriented rate.

When the engine reports decode windows, `timings.decode_windows` counts them and `timings.decode_window_tokens` counts output tokens from those passes. Dividing the latter by the former gives the server log's `dl` before rounding. The counts include prompt-lookup windows and are independent of draft acceptance.

## Trimming RAM: `POST /v1/trim`

`POST /v1/trim` (body `{}`) asks the engine to give RAM back without a reload: parked conversations and the live one go to
the disk tier (`--conversation-cache-disk-mib`), the mapped experts view and the pooled checkpoint blocks are released, the
free heap returns to the OS, and on Windows the working set's unlocked pages are trimmed (the page-locked resident experts
and checkpoint pool stay). Idle, it answers `200 {"status": "ok", "before_mib": N, "after_mib": M}` (free RAM). While a
request runs it answers `409 {"status": "busy"}` and does nothing; the engine trims itself then, as below. Not loaded or
asleep: `200` with that status.

When the RAM guard judges the RAM critical during a request, the engine runs the same give-backs first and lets the request
run on for up to 30 s while the OS pages the trimmed memory out; the request stops only if the RAM is still critical after
that, or falls below the hard floor. While idle, a drop below the guard's floor trims at once rather than at the next
request's admission.

## Flight recorder: `POST /v1/trace`

With `--trace-ring`, the engine keeps its last seconds of trace events in RAM. `POST /v1/trace` with a JSON body (`{}`;
like the other control routes it needs `Content-Type: application/json`, else `415`) asks for a dump and answers
`200 {"path": FILE}`: the JSON file opens in [ui.perfetto.dev](https://ui.perfetto.dev).

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8080/v1/trace
```

The dump works also while a request decodes; it needs no gap between requests. A refusal answers `409` with the reason
(the recorder is off without `--trace-ring`, or a dump is still being written), `503` when the engine cannot be asked
and `504` when it did not answer in time. `bin/hosohoso serve --debug` turns the recorder on for every model; `--trace-dir`
says where the dumps go, and `--trace-gap-ms` lets a long decode gap dump it on its own
([diagnostics](configuration/diagnostics.md)).

## External GPU ownership: `POST /sleep` and `POST /wake`

Send an empty JSON object (`{}`), with `Content-Type: application/json` and the configured API key. These controls use
same-origin/trusted-origin checks as `/load`. `/sleep` checkpoints the current model through the same Linux driver
suspend path as idle sleep and stops its vision sidecar. `200 {"status": "asleep"}` confirms that both have released
their VRAM. Its process, RAM and conversations remain. Repeated sleep/wake calls are idempotent.

A refused control keeps its status and code (`409 busy`, `501 unsupported`, `503 no ram` or `503 not loaded`) and adds a `reason`. `no ram` also returns `ram_free_mib` (free host RAM), `state_mib` (the GPU state to hold) and `keep_mib` (the RAM to keep free). `/wake` gives a reason only when the router is busy; `not loaded` has none.

After explicit sleep, inference, automatic model swaps and `/load` return `503` until `/wake` succeeds. Idle sleep alone
continues to wake on the next request. An external GPU owner must wait for sleep's `200` before taking the cards and
release the cards before waking. `/wake` restores the model, its expert cache and its sidecar before replying
`200 {"status": "awake"}`. It can reload if the process ended; a failed wake retains the external ownership hold.
With several configured models the hold covers the router, and wake returns to the model that was explicitly slept.

`409 {"status": "busy"}` means a request or transition is in progress; retry after it finishes. `501` means suspend
is unsupported; `503` means insufficient RAM, an unloaded model, or an engine operation failure. Neither confirms
release. A lost HTTP response leaves ownership uncertain: retry the same control before using the cards. `/v1/status` reports `external_sleep` and disables `auto_load` while held. Unload, idle unload and
shutdown discard an externally suspended process without restoring its GPU state; after unload only an explicit
wake permits loading it again. These routes run no external commands.
