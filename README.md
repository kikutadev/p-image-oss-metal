![P-Image-OSS Metal — 65% less peak physical memory and 32% less generation time versus Phosphene MLX Stream, same Q4 DiT weights](assets/showcase/hero.png)

# P-Image-OSS Metal

Native Rust / Metal image generation on Apple silicon.

[日本語](README.ja.md) · [Install](#install)

## Benchmarks

M1 Max · 32 GiB · 3456 × 2304 · 8 steps

[![External MLX peak footprint comparison](assets/readme-hero.svg)](docs/benchmarks.md#external-mlx-baseline)

[![External MLX generation time comparison](assets/readme-mlx.en.svg)](docs/benchmarks.md#external-mlx-baseline)

Q4 runs use identical DiT weights; INT8 uses different quantization. [Q4](docs/benchmarks.md#matched-q4-external-baseline) · [INT8](docs/benchmarks.md#anionex-int8-external-baseline). BF16 Speed preserves the original Metal BF16 image exactly. Q4 and experimental Reuse change the output. [Settings and measurements](docs/benchmarks.md#native-metal-speed-and-memory-profiles).

## Engine optimizations

No MLX or PyTorch runtime dependency. The 50-layer DiT can stream weights block by block and reuse GPU buffers rather than keeping the entire model resident.

![Five native optimizations and measured results](assets/readme-engine.en.svg)

- [Q4 weight preparation](docs/research-history.md#tile-local-q4-fragment-weight-preparation): unpack and transpose weights with NEON inside 64×64 tiles.
- [SIMD GEMM](docs/research-history.md#barrier-free-simd-fragment-projection): lane-major fragments eliminate threadgroup barriers between K8 steps.
- [QKV and RoPE](docs/research-history.md#grouped-qkv-normalization-and-rotary-reuse): four SIMD groups and lane shuffles parallelize normalization and rotary transforms.
- [FC1 and SwiGLU](docs/research-history.md#current-wide-n-fc1-fusion-and-attention-staging): fuse operations and share intermediate buffers with non-overlapping lifetimes.
- [VAE decoding](docs/research-history.md#vae-direct-positional-weight-reads): read weights straight from files into Metal buffers.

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

## ComfyUI

Build the native binary and symlink this repository's `comfyui_p_image_metal` directory into ComfyUI's `custom_nodes` directory. Restart ComfyUI and load [the example workflow](comfyui_p_image_metal/workflows/generate.json).

The P-Image-OSS Metal Generate node uses the native eight-step renderer with Q4 Fast, Q4 Low Memory or BF16 presets and returns a standard IMAGE batch. An experimental [standard KSampler workflow](comfyui_p_image_metal/workflows/ksampler.json) also supports joint image/audio latents, batches and ordinary LoRA loading. The [advanced workflow](comfyui_p_image_metal/workflows/ksampler-advanced.json) uses split Euler sampling and standard VAEDecode. See [installation and current limitations](docs/comfyui.md).

## Gallery

[Original illustration examples](gallery/README.md)

## License

Code: [MIT](LICENSE) · [Third-party notices](third-party/NOTICE.md)

Models are downloaded separately. Model use, conversions and outputs are subject to the publisher's [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions.
