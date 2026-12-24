# Credits

HosoHoso is a rebranded and extended derivative of **Basalt Ada**, which is itself a fork of the upstream **Basalt** project. We thank the original authors and contributors for their work.

- **Basalt** — upstream local inference engine by Jesús Gulfo (`jesdga95`) and contributors:
  - Source: <https://github.com/jesdga95/basalt>
  - Project site: <https://basalt.jgulfo.com>
  - Contributors: <https://github.com/jesdga95/basalt/graphs/contributors>
- **Basalt Ada** — the NVIDIA Ada Lovelace (`sm_89`) fork by KurrynDev13 and contributors (MIT):
  - Source: <https://github.com/KurrynDev13/Basalt-Ada>
  - License: MIT; full notice in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)
- **HosoHoso** — the rebranded and extended compression/inference toolkit: <https://github.com/sixtysixx/HosoHoso>

## Third-party code

- **[Strata](https://github.com/Niko1221/Strata)** (MIT).
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Ian Ranson and contributors, Apache-2.0).
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT).
- **[NInfer](https://github.com/Neroued/ninfer)** (Neroued and contributors, Apache-2.0).
- **[Oathburn](https://github.com/Oathbreaker-AI/oathburn)** (AGPL-3.0, not vendored; optional external stage invoked only with `--uncensor oathburn`).

## Inspiration

- **[fmoe](https://github.com/rinderdragon0823/fmoe)** — inspiration for dense-to-MoE partitioning, analytical/uniform/random router initialization concepts, sensitivity × activation-frequency bit allocation, exact reconstruction checks, and exhaustive oracle evaluation in `hosoforge`. No fmoe code is vendored, and `hosoforge` does not couple its API to fmoe. See [tools/HosoForge/credits.md](tools/HosoForge/credits.md).
- **HosoHarness** (`tools/HosoHarness/`) follows conventions from [croft](https://github.com/vitali87/croft) (MIT), [Pi](https://docs.earendil.com/pi/latest), [opencode](https://opencode.ai/docs/), [omp](https://omp.sh/docs), and [pikachu.sh](https://www.pikachu.sh/#overview). Bitmap-frame compaction uses [`oxi-snapcompact`](https://docs.rs/oxi-snapcompact/latest/oxi_snapcompact/) (MIT). No croft code is vendored.

Licences for bundled third-party code are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## HosoHoso contributors

[KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), and [yusrmuttaqien](https://github.com/yusrmuttaqien).

## Models and datasets

- [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards.
- [Mistral AI](https://huggingface.co/mistralai) (NemoChonk, under the Mistral 5 Ecosystem Open-Weight License).
- [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints; [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- Benchmark data and reference datasets retain their upstream licences; the published quality datasets are [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) and [jesdga/basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases).

External model pack links on Hugging Face and upstream documentation links retain their original Basalt names because those artifacts and sites are published under those names.

Support upstream Basalt (`jesdga95`): [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [PayPal](https://paypal.me/jesdga).

## License

HosoHoso is MIT licensed; see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
