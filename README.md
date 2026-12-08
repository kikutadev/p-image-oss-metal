# P-Image-OSS Metal

**Native Rust / Metal image generation on Apple silicon — no MLX runtime or metal-rs dependency.**

On M1 Max, a measured 4MP Q4 Fast render takes 199.47 seconds. Q4 Low Memory has reached a 1.71 GiB peak physical footprint on the same workload, with byte-identical Q4 output. These are historical runs, not minimum RAM requirements.

[日本語](README.ja.md)

Model weights are downloaded separately.

[Install](#install) · [Performance](#performance) · [Local UI and CLI](#local-ui-and-cli) · [Development](#development)

## Why Metal?

- Model-specific GPU kernels for the text encoder, diffusion transformer and VAE, with explicit buffer lifetimes and streamed checkpoints.
- Native BF16 and affine G64 Q4 inference, eight denoising steps, latent refinement and a local gallery UI.
- No MLX, PyTorch, Python, Node.js or CMake required by the inference build. The model downloader uses the Hugging Face CLI.
- Measured configuration comparisons are available in the CLI and UI. Experimental presets are labeled separately.

## Performance

![4 MP generation · measured](assets/native-performance.en.svg)

Apple M1 Max, 32 GiB unified memory. Full prompt-to-PNG measurements across recorded revisions, not kernel-only timings.

| Configuration | Resolution | Generation | Peak physical footprint | Peak RSS | DiT weights |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | 1664 × 2432 | 351.04 s | 2.33 GiB | 4.78 GiB | 37.69 GiB |
| Q4 Fast (SIMD fragments) | 1664 × 2432 | 199.47 s | 2.37 GiB | 2.08 GiB | 10.86 GiB |
| Q4 Low Memory (GPU prefetch) | 1664 × 2432 | 258.70 s | 1.71 GiB | 0.81 GiB | 10.86 GiB |
| Q4 Fast (8MP) | 3456 × 2304 | 471.57 s | 3.15 GiB | 2.17 GiB | 10.86 GiB |
| BF16 artwork | 3456 × 2304 | 920.32 s | 3.26 GiB | 5.04 GiB | 37.69 GiB |

4MP rows use the same input; Q4 Fast and Q4 Low Memory use direct decoder reads; BF16 was measured before that change. Runs have different system loads. Both Q4 configurations reproduce the reference PNG and latent. Q4 versus BF16 luminance SSIM is 0.703. Physical footprint is the macOS memory charge; RSS includes reclaimable file pages. DiT weights are storage capacity. [Methodology, reproduction and quality comparison](docs/benchmarks.md)

**Metal vs our Rust/MLX engine (same 4MP Q4):** MLX 237.70 s; Metal 191.24 s in a separate quiet-start session (1.24× observed throughput). Metal with competing GPU workload: 352.52 s. MLX-reference SSIM 0.975. Not a matched-load comparison. [Details](docs/benchmarks.md#current-4mp-metal-vs-mlx)

**8MP Q4:** MLX 516.82 s, Metal 478.27 s (7.5% shorter elapsed time). No other known renderer sampled; SSIM 0.859, with composition differences. [Details](docs/benchmarks.md#8mp-metal-vs-mlx)


The 4MP and 8MP Q4 Fast rows use the native SDK binding. See the [kernel benchmarks](docs/benchmarks.md#qualified-wide-n-production-fragment-kernel) for individual optimization results.

## Actual performance comparison

![Metal runtime benchmark UI](assets/native-gui-benchmarks.png)

Compare measured time, physical memory, RSS, reference-image SSIM and checkpoint capacity for each workload, then apply a configuration. Only measured conditions have numerical results.

## Install

Apple silicon Mac with macOS 14 or newer (Metal Shading Language 3.1), stable Rust (2024 edition), a working macOS developer toolchain and the Hugging Face CLI (`hf`) for downloading the models. Allow about 52 GiB for the original model components and another 11 GiB for Q4 conversion, plus temporary download/build space.

Read the [model licenses](#license) before setup. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) if needed, then:

```sh
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo install --path . --locked
p-image-oss-metal setup --model q4 --accept-license
p-image-oss-metal setup --model q4 --verify-only
p-image-oss-metal ui
```

Choose **Q4 Fast** or **Q4 Low Memory** in Inference Mode. Setup fetches pinned publisher BF16 weights; if needed, set `P_IMAGE_HF_CLI` to the installed executable. Models default to the Metal-specific Application Support directory. Set `P_IMAGE_MODEL_DIR` or use `--model-dir DIR` to reuse a compatible local model layout. `setup --verify-only` checks installed files and core projections.

Q4 setup converts publisher BF16 weights locally and retains the original checkpoint. For BF16-only installation, use `setup --model bf16 --accept-license`. Compatible existing G64 checkpoints can also be reused. No weights are bundled. [Conversion measurements](docs/benchmarks.md).

## Local UI and CLI

```sh
p-image-oss-metal generate "A snowy forest" --preset q4-fast --size 1664x2432 --seed 42 -o forest.png
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

The UI runs on loopback and provides prompt generation, progress, cancellation, gallery, measured configurations and latent refinement. Use `--save-latent` during generation to enable later refinement:

```sh
p-image-oss-metal generate "A snowy forest" --preset bf16 --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset bf16 --scale 2 --steps 1
```

BF16 preserves the original model weights; Q4 Fast uses barrier-free SIMD fragment GEMM with no resident cache (generation and saved-latent refinement), and Q4 Low Memory uses lower-footprint GPU-prefetched Q4. Both Q4 routes reproduce the same reference. Custom exposes the individual performance controls. BF16 Reuse is experimental and changes output. Arbitrary-image editing and reference-image encoding are not supported. Avoid simultaneous heavy GPU workloads; Metal may abort long commands under contention.

## Development

See the [developer guide](docs/DEVELOPMENT.md) for source layout, regression tests and benchmark reproduction, and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## License

Code: [MIT](LICENSE). See [third-party notices](third-party/NOTICE.md) for retained source attribution.

Model use, conversions and outputs are subject to the publisher's separate [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions.
