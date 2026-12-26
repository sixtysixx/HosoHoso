# Dual PLE BPW Accounting

Compression reports for models with a Per-Layer Embedding (PLE) n-gram table
(`per_layer_token_embd.weight`) emit **both** total stored precision and
non-PLE precision so no bits are hidden when reporting model bit-width.

## Fields

Every allocation JSON (`<out>.alloc.json` under `accounting`) and final
`auto_compress.py` JSON summary includes:

| Field | Formula / Meaning |
| --- | --- |
| `total_bytes` | Sum of encoded bytes across all stored tensors (including embeddings, LM head, and full PLE table). |
| `total_params` | Sum of element counts across all stored tensors. |
| `total_bpw` | `total_bytes * 8 / total_params` (all weights stored on disk). |
| `ple_params` | Element count of `ple` tensors (`per_layer_token_embd`). |
| `ple_bytes` | Encoded byte size of `ple` tensors. |
| `ple_total_bpw` | `ple_bytes * 8 / ple_params` (0 if no PLE table). |
| `non_ple_bpw` | `(total_bytes - ple_bytes) * 8 / (total_params - ple_params)`. |
| `accessed_ple_bpw` | Effective per-row precision of rows accessed per token (equals `ple_total_bpw` for uniform row quantization). |
| `ple_rows_accessed_per_tok` | Number of PLE rows accessed per decoded token (16 for Qwen4-35B-A3B; 0 if no PLE table). |

## CLI Output

`auto_compress.py` prints all four BPW figures on the allocation summary line:

```text
allocated size=XX.XXGB (total=X.XXX bpw, non_ple=X.XXX bpw, ple_total=X.XXX bpw, accessed_ple=X.XXX bpw)
```

For Qwen4-35B-A3B target allocations, pass `--target-bpw-range 3.5,4.5` to warn
when `total_bpw` falls outside `[3.5, 4.5]`. Suppress explicitly with
`--allow-bpw-outside-range`.
