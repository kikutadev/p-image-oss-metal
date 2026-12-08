# P-Image-OSS Metal

![8MP BF16 from 37.69 GiB DiT weights at 3.26 GiB peak physical footprint; Q4 Low Memory 4MP at 1.71 GiB](assets/readme-hero.svg)

Native Rust / Metal image generation with streamed model weights.

[日本語](README.ja.md) · [Install](#install) · [Benchmarks](docs/benchmarks.md) · [Development](docs/DEVELOPMENT.md)

## Memory and speed

![Full 4MP and 8MP generation: physical footprint, RSS and request time](assets/native-performance.en.svg)

![Metal and MLX comparison: peak physical footprint, RSS and generation time at 4MP and 8MP](assets/readme-mlx.en.svg)

4MP sessions were not load-matched. Low Memory shows request time; MLX and Metal Fast show elapsed wall time. Metal Fast under GPU contention took 352.52 s.

[Measurement conditions, output comparisons and reproduction](docs/benchmarks.md)

## Native engine

![Text encoder, diffusion transformer, tiled VAE decoder and weight streaming](assets/readme-engine.en.svg)

[Source layout and GPU kernel implementation](docs/DEVELOPMENT.md#source-layout)

## Local UI

[![Actual benchmark selection in the local UI](assets/native-gui-benchmarks-detail.png)](assets/native-gui-benchmarks.png)

Generate, cancel, manage a gallery, apply measured presets and refine saved latents from your browser. The UI binds to loopback only. The screenshot is from an earlier measured build.

## Install

Apple silicon · macOS 14+ (Metal Shading Language 3.1) · stable Rust (2024 edition) · macOS developer tools · [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

Allow about 52 GiB for the original model components and another 11 GiB for local Q4 conversion, plus temporary download/build space. Read the [model licenses](#license) before setup.

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal setup --model q4 --verify-only
p-image-oss-metal ui
```

Select Q4 Fast or Q4 Low Memory in the UI. Setup downloads pinned BF16 weights and converts them to Q4 locally, retaining the original checkpoint. BF16-only: use `setup --model bf16 --accept-license`. To reuse compatible local weights, set `P_IMAGE_MODEL_DIR` or pass `--model-dir DIR`. Set `P_IMAGE_HF_CLI` if `hf` is not on PATH.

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

BF16 Reuse is experimental and changes the output. Arbitrary-image editing and reference-image encoding are not supported. Avoid competing heavy GPU jobs; Metal may abort long commands under contention.

## Development

[Developer guide](docs/DEVELOPMENT.md) · [Contributing](CONTRIBUTING.md) · [Benchmark evidence](docs/benchmarks.md)

## License

Code: [MIT](LICENSE) · [Third-party notices](third-party/NOTICE.md)

Models are downloaded separately. Model use, conversions and outputs are subject to the publisher's [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions.
