# P-Image-OSS Metal

Independent Rust / Metal text-to-image inference on Apple silicon.

[日本語](README.ja.md)

**Release candidate:** public distribution review pending. Generated samples are intentionally not bundled: the model license restricts display and distribution of outputs outside the applicable territory.

## Why Metal?

- Model-specific GPU kernels for the text encoder, diffusion transformer and VAE, with explicit buffer lifetimes and streamed checkpoints.
- Native BF16 and affine G64 Q4 inference, eight denoising steps, latent refinement and a local gallery UI.
- No MLX, PyTorch, Python, Node.js or CMake required by the inference build. The model downloader uses the Hugging Face CLI.
- Measured configuration comparisons are available in the CLI and UI. Experimental presets are labeled separately.

## Performance

Apple M1 Max, 32 GiB unified memory. Full prompt-to-PNG renders, not kernel-only timings.

| Configuration | Resolution | Generation | Peak physical footprint | Peak RSS | DiT weights |
| --- | --- | ---: | ---: | ---: | ---: |
| Quality (BF16) | 1664 × 2432 | 351.04 s | 2.33 GiB | 4.78 GiB | 37.69 GiB |
| Compact (Q4) | 1664 × 2432 | 311.15 s | 2.36 GiB | 4.77 GiB | 10.86 GiB |
| BF16 artwork | 3456 × 2304 | 920.32 s | 3.26 GiB | 5.04 GiB | 37.69 GiB |

The 4 MP runs reproduced their respective earlier PNG and latent exactly. Compact differs from BF16 (luminance SSIM 0.703); similarity is not aesthetic quality. The 8 MP image uses a different prompt and seed. Host load varied, and the 8 MP run had concurrent work. These are earlier measurements of the same native engine, not a controlled speed ranking or a fresh benchmark of this release snapshot. Process memory is not total system or GPU memory; weight size excludes other components.

[Detailed evidence and limitations](docs/benchmarks.md)

## Install

Apple silicon Mac, stable Rust (2024 edition), a working macOS developer toolchain and the Hugging Face CLI (`hf`) for downloading the models. Allow sufficient disk space for the original 37.69 GiB DiT plus text and VAE components.

From this source checkout:

```sh
cargo install --path . --locked
p-image-oss-metal --version
p-image-oss-metal setup --accept-license
p-image-oss-metal status
p-image-oss-metal generate "A snowy forest" --preset quality --size 1664x2432 --seed 42 -o forest.png
```

Read both model licenses before passing `--accept-license`. Setup fetches pinned publisher BF16 weights; if needed, set `P_IMAGE_HF_CLI` to the installed executable. Models default to the Metal-specific Application Support directory. Set `P_IMAGE_MODEL_DIR` or use `--model-dir DIR` to reuse a compatible local model layout. `setup --verify-only` checks installed files and core projections.

**Q4:** existing compatible G64 affine checkpoints can be reused via the same model directory. A standalone Q4 converter is not yet included; BF16 is the self-contained installation route. No weights are bundled or redistributed.

## Local UI and CLI

```sh
p-image-oss-metal ui
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

The UI runs on loopback and provides prompt generation, progress, cancellation, gallery, measured configurations and latent refinement. Use `--save-latent` during generation to enable later refinement:

```sh
p-image-oss-metal generate "A snowy forest" --preset quality --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset quality --scale 2 --steps 1
```

Quality and Compact have completed 4 MP runs. Speed (GPU Q4 prefetch) and Draft (approximate residual reuse) are experimental; Speed's latest full qualification is incomplete and Draft changes output. Arbitrary-image editing and reference-image encoding are not supported by this release candidate.

## License

Code: [MIT](LICENSE). See [third-party notices](third-party/NOTICE.md) for retained source attribution.

Model use, conversions and outputs are subject to the publisher's separate [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions. The pinned license excludes the US, EU, UK and Republic of Korea, and Section V.4 also restricts output display and distribution outside the applicable territory. Public distribution of this model-specific engine requires a separate assessment of whether it constitutes MiniMax H3 Works. This repository does not grant model rights. No claim is made that the MIT code license applies to weights.
