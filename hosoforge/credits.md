# hosoforge credits

`hosoforge` is part of the HosoHoso repository and is distributed under the repository's MIT
license (see the repository `LICENSE` and `THIRD_PARTY_LICENSES`).

## Inspiration

- **[fmoe](https://github.com/rinderdragon0823/fmoe)** — credited for inspiration: contiguous/norm
  FFN partitioning, uniform/random router initialisation concepts, sensitivity × activation-frequency
  byte-budget allocation, exact reconstruction verification, and exhaustive oracle evaluation.
  `hosoforge` is an independent implementation for HosoHoso; it does not vendor fmoe code, copy its
  API, or name itself after fmoe.

## HosoHoso context

`hosoforge` targets the model layouts and tools of
[HosoHoso](https://github.com/sixtysixx/HosoHoso), including the existing builtin `qwen35moe` and
`muse_glimmer` model identities and the Meta Muse Glimmer 1.5 GGUF topology documented in
`docs/models/muse-glimmer.md`.

`fmoe` is an inspiration credit only. No third-party code from fmoe is included here.
