# Abliteration direction data

`qwen4_refusal_dirs.npy` is the Qwen4 refusal-direction matrix copied from
`refusal_dirs_qwen4.npy` in
[MachineElves/Qwen4-35B-A3B-abliteration-LoRA](https://huggingface.co/MachineElves/Qwen4-35B-A3B-abliteration-LoRA).

- Shape: `(40, 2048)`, `float32`.
- Derived from Qwen4 weights. The direction artifact is Apache-2.0; the
  upstream scripts are MIT.
- Recommended use: layer `16`, strength `1.5`.
- Used by `tools/swaggifier/abliteration/abliterate.py` and
  `tools/swaggifier/compression/auto_compress.py --abliterate-direction`. See
  `docs/compression/abliteration.md`.

Abliteration removes refusals and is a research/red-team tool.
