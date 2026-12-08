# P-Image-OSS Metal

Native Rust / Metal image generation on Apple silicon.

[日本語](README.ja.md) · [Install](#install)

M1 Max · 32 GiB · 8 steps

[![8MP BF16 at 3.26 GiB peak physical footprint](assets/readme-hero.svg)](docs/benchmarks.md#full-generation)

[![4MP Q4 memory comparison](assets/native-performance.en.svg)](docs/benchmarks.md#current-4mp-metal-vs-mlx)

[![8MP Q4 speed comparison](assets/readme-mlx.en.svg)](docs/benchmarks.md#8mp-metal-vs-mlx)

[* Separate run · full benchmarks](docs/benchmarks.md)

## Metal kernels

[![Kernel fusion and buffer reuse](assets/readme-engine.en.svg)](docs/research-history.md#current-wide-n-fc1-fusion-and-attention-staging)

- [Q4 tile-local packing](docs/research-history.md#tile-local-q4-fragment-weight-preparation)
- [Wide-N SIMD GEMM](docs/benchmarks.md#qualified-wide-n-production-fragment-kernel)
- [Tiled VAE decoding](docs/research-history.md#vae-tile-locality-and-774mp-batch-comparison)

## Install

macOS 14+ · stable Rust (2024 edition) · macOS developer tools · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) · ~63 GiB disk + working space

Review the [model licenses](#license) before setup.

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
```

[CLI and model options](docs/DEVELOPMENT.md#runtime-options) · [Contributing](CONTRIBUTING.md)

## License

Code: [MIT](LICENSE) · [Third-party notices](third-party/NOTICE.md)

Models are downloaded separately. Model use, conversions and outputs are subject to the publisher's [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions.
