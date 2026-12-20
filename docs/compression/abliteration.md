# Abliteration (refusal-direction removal)

HosoHoso can remove a model's refusal direction from a GGUF before type
allocation and quantization. The stage is optional and runs before
`llama-quantize`, so the abliterated weights are quantized as usual.

> **Safety note:** abliteration removes refusal behavior from the model. It is
> a research and red-team tool. You are responsible for how you use the output
> and for complying with the model's license and your local rules.

## Formula

Given a unit-norm refusal direction `r` (length `n_embd`) and a strength
`strength`, each residual writer weight `W` of shape `(out, in)` is projected
along `r` and updated as:

```text
W' = W - strength * r (r^T W)
```

For the 3D expert tensor `ffn_down_exps.weight` of shape
`(n_expert, out, in)`, the same update is applied per expert:

```text
W_e' = W_e - strength * r (r^T W_e)
```

For `token_embd.weight` of shape `(vocab, n_embd)`, the projection acts on the
output dimension instead:

```text
E' = E - strength * (E r) r^T
```

## Supported tensors

The ablation patches these residual writers:

- `attn_output.weight`
- `ffn_latent_up.weight`
- `ffn_down_shexp.weight`
- `ssm_out.weight`
- `ffn_down_exps.weight` (3D expert tensor, per expert)
- `ple_value.weight`

plus `token_embd.weight` (applied as `E' = E - strength * (E r) r^T`).

Skipped:

- NextN / MTP blocks: `blk.N` where `N >= block_count - nextn_predict_layers`
  when `nextn_predict_layers` is present in the GGUF metadata.
- `per_layer_token_embd.weight` and `output.weight`.

## Input requirements

- Input tensors must be BF16, F16, or F32 (lossless). Quantized tensor types
  fail with a clear error.
- The source GGUF is copied to the output byte-for-byte, and only the edited
  tensor payloads are patched in place at their absolute `t.data_offset`, so
  metadata, tokenizer data, and all other tensors are preserved.
- `--force` overwrites an existing output path; otherwise the script refuses
  to overwrite.
- `--dry-run` lists target tensors and counts without writing any file.

## Direction file

`--direction FILE` accepts:

- `.npy` with shape `(n_layers, n_embd)` or 1D `(n_embd)`.
- `.npz` containing `directions`, `dirs`, or `refusal_dirs`, or the first
  array if none of those keys are present.

The selected layer's row is normalized to unit norm; the script reports the
norm it measured before normalization. `--layer` defaults to `16`.

## CLI usage

Standalone:

```bash
uv run --with numpy python tools/hosohoso/abliteration/abliterate.py \
  --model path/to/model-BF16.gguf \
  --out path/to/model-abliterated.gguf \
  --direction data/abliteration/qwen4_refusal_dirs.npy \
  --layer 16 \
  --strength 1.5
```

Flags:

- `--model SRC.gguf`: source GGUF (BF16/F16/F32 tensors).
- `--out OUT.gguf`: abliterated output GGUF.
- `--direction FILE`: refusal-direction `.npy` or `.npz`.
- `--layer N`: direction row / layer index (default `16`).
- `--strength F`: ablation strength (default `1.5`).
- `--arch ARCH`: architecture override when auto-detection is not wanted.
- `--dry-run`: print targets/counts and exit without writing.
- `--force`: overwrite an existing output file.

On success the script prints progress and ends with a JSON marker line:

```text
ABLITERATE_DONE {"out": "...", "layer": 16, "strength": 1.5, "direction_norm": ..., "tensors_edited": ..., "bytes_written": ...}
```

## Integrated with `auto_compress.py`

Pass `--abliterate-direction` to run the ablation automatically before
allocation and quantization:

```bash
uv run --with numpy python tools/hosohoso/compression/auto_compress.py \
  --model path/to/model-BF16.gguf \
  --out model-HosoHoso-2.6bpw.gguf \
  --target-bpw 2.6 \
  --llama-dir /path/to/llama.cpp \
  --imatrix imatrix.gguf \
  --calibration calibration.txt \
  --abliterate-direction data/abliteration/qwen4_refusal_dirs.npy \
  --abliterate-layer 16 \
  --abliterate-strength 1.5
```

Integrated flags:

- `--abliterate-direction PATH`: enable abliteration using this direction file.
- `--abliterate-layer N`: layer index (default `16`).
- `--abliterate-strength FLOAT`: ablation strength (default `1.5`).
- `--abliterate-out PATH`: abliterated GGUF path (default
  `<out stem>.abliterated.gguf`).

When the direction is set, `auto_compress.py` invokes `tools/hosohoso/abliteration/abliterate.py`
via `sys.executable` before allocation/quantize, then quantizes the abliterated
GGUF. An existing abliterated output is reused and logged. `--dry-run` skips
abliteration with a note. In the GUI these map to the Abliteration direction,
Abliteration layer, and Abliteration strength fields (see [GUI](gui.md)).

## Optional automatic uncensoring with Oathburn

[Oathburn](https://github.com/Oathbreaker-AI/oathburn) is a maintained fork of
Heretic (AGPL-3.0) that finds refusal directions automatically and saves an
abliterated Hugging Face checkpoint without training. HosoHoso invokes it as
an optional external stage; it is not vendored and is only needed when you
choose `--uncensor oathburn`.

Install it in a PyTorch environment:

```bash
pip install -U oathburn
```

Standalone stage (writes a headless config, progress JSONL, report JSON and log
beside the saved checkpoint):

```bash
python tools/hosohoso/abliteration/oathburn_stage.py \
  --model path/to/hf-checkpoint-or-repo-id \
  --out-dir path/to/uncensored-hf-checkpoint \
  --trials 20 \
  --time-limit 1800 \
  --quantization bnb_4bit
```

- `--trials N`: Oathburn optimization trials (default `20`; Oathburn's own
  default is `100`).
- `--time-limit S`: stop starting new trials after S seconds (optional).
- `--quantization none|bnb_4bit`: `bnb_4bit` lowers load memory.
- `--force`: rerun even when `--out-dir` already holds a saved checkpoint;
  otherwise an existing checkpoint is reused.
- `--dry-run`: print the generated config and command without running.
- `--oathburn-bin`: executable override (`OATHBURN_BIN` also works).

Native `.hosohoso` pack conversion can run the stage automatically before
conversion:

```bash
python tools/convert/convert.py \
  --checkpoint path/to/hf-checkpoint \
  --uncensor oathburn \
  --oathburn-dir path/to/uncensored-hf-checkpoint \
  --oathburn-trials 20 \
  --out model-uncensored.hosohoso
```

Integrated flags: `--uncensor oathburn`, `--oathburn-dir DIR` (default
`<out stem>.oathburn`), `--oathburn-trials N`, `--oathburn-time-limit S`,
`--oathburn-quantization none|bnb_4bit`, `--oathburn-force`, and
`--oathburn-bin BIN`. The saved Hugging Face checkpoint replaces
`--checkpoint` for the rest of the conversion.

For the GGUF compression pipeline, run `oathburn_stage.py` first, convert the
saved Hugging Face checkpoint to a BF16 GGUF with llama.cpp's
`convert_hf_to_gguf.py`, and pass that GGUF to
`tools/hosohoso/compression/auto_compress.py` (optionally with the
direction-based `--abliterate-direction` stage above).

> **License note:** Oathburn is AGPL-3.0. It runs as a separate program invoked
> by the stage; review its license before redistributing combined works.

## Qwen4 direction provenance

`data/abliteration/qwen4_refusal_dirs.npy` is the Qwen4 refusal-direction
matrix, copied from `refusal_dirs_qwen4.npy` in
[MachineElves/Qwen4-35B-A3B-abliteration-LoRA](https://huggingface.co/MachineElves/Qwen4-35B-A3B-abliteration-LoRA).

- Shape: `(40, 2048)`, `float32` (one direction per layer).
- Provenance: derived from Qwen4 weights; the direction artifact is
  Apache-2.0, the scripts are MIT.
- Recommended settings: layer `16`, strength `1.5`.
- Local path: `data/abliteration/qwen4_refusal_dirs.npy` (see
  `data/abliteration/README.md` for the short provenance/license note).

The ablation math matches that project's `scripts/abl_lora.py`.
