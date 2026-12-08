# P-Image-OSS Metal

![8MP BF16 from 37.69 GiB DiT weights at 3.26 GiB peak physical footprint; Q4 Low Memory 4MP at 1.71 GiB](assets/readme-hero.svg)

Native Rust / Metal image generation with model-specific GPU kernels and memory management.

[日本語](README.ja.md) · [Install](#install) · [Benchmarks](docs/benchmarks.md) · [Development](docs/DEVELOPMENT.md)

## Memory and speed

![Full 4MP and 8MP generation: physical footprint, RSS and request time](assets/native-performance.en.svg)

![Metal and MLX comparison: peak physical footprint, RSS and generation time at 4MP and 8MP](assets/readme-mlx.en.svg)

[Measurement conditions, output comparisons and reproduction](docs/benchmarks.md)

## Native engine

![Kernel fusion, tile-local weight packing, SIMD matrix multiplication and tiled decoding](assets/readme-engine.en.svg)

[Implementation](docs/DEVELOPMENT.md#source-layout) · [Kernel benchmarks](docs/research-history.md#current-wide-n-fc1-fusion-and-attention-staging)

## Install

Apple silicon · macOS 14+ (Metal Shading Language 3.1) · stable Rust (2024 edition) · macOS developer tools · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

Allow about 52 GiB for the original model components and another 11 GiB for local Q4 conversion, plus temporary download/build space. Read the [model licenses](#license) before setup.

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal setup --model q4 --verify-only
```

Setup downloads pinned BF16 weights and converts them to Q4 locally, retaining the original checkpoint. BF16-only: use `setup --model bf16 --accept-license`. To reuse compatible local weights, set `P_IMAGE_MODEL_DIR` or pass `--model-dir DIR`. Set `P_IMAGE_HF_CLI` if `hf` is not on PATH.

## CLI

```sh
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

Save a latent and refine it at a larger resolution:

```sh
p-image-oss-metal generate "A snowy forest" --preset bf16 --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset bf16 --scale 2 --steps 1
```

[Other options and runtime notes](docs/DEVELOPMENT.md#runtime-options)

## Development

[Developer guide](docs/DEVELOPMENT.md) · [Contributing](CONTRIBUTING.md) · [Benchmark evidence](docs/benchmarks.md)

## License

Code: [MIT](LICENSE) · [Third-party notices](third-party/NOTICE.md)

Models are downloaded separately. Model use, conversions and outputs are subject to the publisher's [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions.
