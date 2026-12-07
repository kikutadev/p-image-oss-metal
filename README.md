# P-Image-OSS Metal

Independent Rust / Metal text-to-image inference on Apple silicon.

[日本語](README.ja.md)

Independent source release candidate. Model weights and generated sample images are not distributed.

## Why Metal?

- Model-specific GPU kernels for the text encoder, diffusion transformer and VAE, with explicit buffer lifetimes and streamed checkpoints.
- Native BF16 and affine G64 Q4 inference, eight denoising steps, latent refinement and a local gallery UI.
- No MLX, PyTorch, Python, Node.js or CMake required by the inference build. The model downloader uses the Hugging Face CLI.
- Measured configuration comparisons are available in the CLI and UI. Experimental presets are labeled separately.

## Performance

![4 MP generation · measured](assets/native-performance.en.svg)

Apple M1 Max, 32 GiB unified memory. Full prompt-to-PNG renders, not kernel-only timings.

| Configuration | Resolution | Generation | Peak physical footprint | Peak RSS | DiT weights |
| --- | --- | ---: | ---: | ---: | ---: |
| Quality (BF16) | 1664 × 2432 | 351.04 s | 2.33 GiB | 4.78 GiB | 37.69 GiB |
| Speed (tiled Q4, shared FP32 Attention) | 1664 × 2432 | 256.29 s | 2.35 GiB | 4.95 GiB | 10.86 GiB |
| Compact (GPU-prefetched Q4) | 1664 × 2432 | 260.30 s | 1.71 GiB | 4.95 GiB | 10.86 GiB |
| BF16 artwork | 3456 × 2304 | 920.32 s | 3.26 GiB | 5.04 GiB | 37.69 GiB |

The previous tiled Speed writes Q4 weights directly into a GPU-friendly tile layout during CPU preparation, and packs activations into the same layout. Matched 4 MP 20-layer measurements are 3.36% shorter with identical output hashes. A full tiled render completed in 228.11 s at 2.37 GiB footprint with exact Q4 PNG and latent. Previous Speed (241.65 s, 8.10 GiB) and Compact are separate-session full measurements, not a controlled ranking. Q4 versus BF16 luminance SSIM is 0.703, not an aesthetic rating. Quality and the 8 MP image are historical pre-extraction measurements. Process memory is not total system memory; DiT weight size excludes other components.

[Detailed evidence and limitations](docs/benchmarks.md)

The standalone GUI also completed Quality at 4 MP / 8 steps, matching the previous BF16 PNG and latent exactly: 655.37 s, 2.34 GiB footprint, 4.78 GiB RSS under concurrent H3/Anima work. The 351.04 s row remains a historical reference. The 8 MP Speed attempt was cancelled due to memory contention; no completed timing is claimed.

For decoder-only 2304 × 3360 reconstruction (same latent, 36 layers, overlap64), Half8 batch4/8 took 98.70/47.02 s in sequential low-load observations (one each), with byte-identical PNGs and peak footprint 0.817/0.920 GiB. Compare in Custom and Benchmarks; curated presets retain batch4 for GPU interactivity. [Details](docs/benchmarks.md)

Speed now supports saved-latent refinement. Actual GUI 4MP→2304 × 3360, one step/50 layers: 480.13 s, 3.038 GiB footprint, 3.541 GiB RSS under competing generators. Final PNG and latent match row-major Q4 exactly. Separate low-load 8MP two-layer comparison: 2.913→2.716 s (6.78% shorter, exact intermediate output). Neither is a full eight-step 8MP render. [Details](docs/benchmarks.md)

Current Speed shares the exact FP32 K/V conversion across SIMD groups and skips identity rescaling on M1 Max high-resolution tiled Q4. Matched eight-layer tests: 4MP 4.480→4.308 s; 8MP 10.022→9.365 s, exact intermediate words. A fresh 4MP eight-step run completed in 256.29 s, footprint 2.35 GiB, RSS 4.95 GiB; PNG and latent match the old Q4 reference byte-for-byte. Steps slowed from 25.30 s to around 30 s in the second half; no controlled full-render improvement over the historical 228.11 s best. Custom Attention Standard selects the prior path. [Evidence](assets/independent-metal-attention-stage.json).

Experimental FC1/QKV register lookahead: actual 7995-row 8MP projections, FC1 462.52→438.31 ms and QKV 350.70→335.15 ms (six samples each, exact output). Targeted eight-layer comparisons: 4MP 5.358→5.322 s; 8MP 16.300→13.333 s, repeat 20.009→18.457 s. Variable GPU load prevents a full-render speed claim. Read-only comparisons are available in Benchmarks; presets remain unchanged. [Evidence](assets/independent-metal-projection-lookahead.json).

Separate-process 8MP 50-layer measurements: current 69.76 s / 3.062 GiB footprint / 2.231 GiB RSS; lookahead 100.30 s / 3.058 GiB / 1.991 GiB. Matching output hashes. H3 started at the end of the baseline and competed during the lookahead run; this is not a controlled ranking or full image generation time.

## Actual performance comparison

![Metal runtime benchmark UI](assets/native-gui-benchmarks.png)

Compare measured time, physical memory, RSS, reference-image SSIM and checkpoint capacity for each workload, then apply a configuration. Only measured conditions have numerical results. This screenshot is from a previous measurement in the independent Metal UI and contains no generated artwork.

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

**Q4:** convert the publisher BF16 weights locally with `p-image-oss-metal setup --model q4 --accept-license`. The original checkpoint is retained. Compatible existing G64 checkpoints can also be reused. No weights are bundled. A full native conversion from the local publisher BF16 took 167.98 s and reproduced all 947 reference tensors byte-for-byte (dtype, shape and payload). Peak physical footprint 0.82 GiB, RSS 10.38 GiB; file-backed pages account for much of RSS. [Evidence](assets/independent-metal-q4-conversion.json).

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

Quality uses BF16, Speed uses fused tiled CPU Q4 preparation with no resident cache (generation and saved-latent refinement), and Compact uses lower-footprint GPU-prefetched Q4. Both Q4 routes reproduce the same reference. The previous eight-resident route and cache sizes 0/4/8/16 remain available in Custom and Benchmarks. Draft is experimental and changes output. Arbitrary-image editing and reference-image encoding are not supported by this release candidate.

## License

Code: [MIT](LICENSE). See [third-party notices](third-party/NOTICE.md) for retained source attribution.

Model use, conversions and outputs are subject to the publisher's separate [P-Image-OSS license](https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE) and [Comfy checkpoint license](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/blob/177745a635feb2f0adf3db3693297cb63fea3dda/LICENSE), including territorial and use restrictions.
