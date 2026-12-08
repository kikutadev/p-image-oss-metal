# Benchmarks

M1 Max, 32 GiB unified memory. All full-render results use eight denoising
steps unless noted. Timings are historical measurements at the recorded
revisions, not a guarantee for the current build. See the [raw QA data](../assets/independent-metal-v01-qa.json)
for exact settings, hashes and measurements; the [optimization history](research-history.md)
retains experimental routes, failures and component-level measurements.

## Full generation

| Configuration | Resolution | Request time | Peak physical footprint | RSS | DiT weights |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | 1664×2432 | 351.04 s | 2.33 GiB | 4.78 GiB | 37.69 GiB |
| Q4 Fast (tile-local packing) | 1664×2432 | 198.71 s | 2.203 GiB | 2.068 GiB | 10.86 GiB |
| Q4 Fast (native SDK binding) | 1664×2432 | 199.47 s | 2.372 GiB | 2.076 GiB | 10.86 GiB |
| Q4 Fast (earlier) | 1664×2432 | 190.81 s | 2.395 GiB | 2.065 GiB | 10.86 GiB |
| Q4 Fast (source refactor) | 1664×2432 | 217.23 s | 2.373 GiB | 2.076 GiB | 10.86 GiB |
| Q4 Low Memory (shader refactor) | 1664×2432 | 258.70 s | 1.709 GiB | 0.811 GiB | 10.86 GiB |
| Q4 Fast (native SDK binding) | 3456×2304 | 471.57 s | 3.153 GiB | 2.169 GiB | 10.86 GiB |
| BF16 | 3456×2304 | 920.32 s | 3.26 GiB | 5.04 GiB | 37.69 GiB |

The two 4MP Q4 modes reproduce the same reference PNG and latent. The 198.71 s streaming run uses tile-local packing at revision `772d009`; see [residency and batch measurements](../assets/independent-metal-residency-batch.json). BF16 and Q4
have different numerical outputs. Host load varied; do not treat the rows
as a controlled speed ranking. The native SDK binding passes full 4MP Q4 Fast generation, all 400
layers, byte-identical PNG and latent. Elapsed wall 199.83 s; DiT 172.22 s,
VAE 24.46 s. One run with no sampled memory-pressure event or swap growth;
not a controlled speed comparison.

Latest 8MP Q4 Fast: 471.88 s elapsed wall, 421.50 s DiT, 47.54 s VAE. PNG and latent match the previous Metal output byte-for-byte. No sampled memory-pressure event or swap growth. Code compilation and non-inference UI checks overlapped; this is a separate session, not a controlled speed comparison.

Current Q4 Low Memory (native SDK binding, staged output): 390.56 s request, 390.89 s wall, 1.711 GiB footprint, 0.815 GiB RSS. PNG and latent exactly match Q4 Fast. Other workload overlap and compilation mean the earlier 258.70 s result remains a separate historical observation, not a speed comparison.

## CPU latent resampling

Direct patch-native bilinear resampling preserves the horizontal FP32 rounding and vertical FP64 accumulation. Four observations per method, paired ABBA twice; synthetic inputs, concurrent GPU workload. Working tensor capacities exclude the input, allocator overhead and filter coefficients.

| Source → target pixels | Prior median (ms) | Direct median (ms) | Prior working MiB | Direct working MiB |
| --- | ---: | ---: | ---: | ---: |
| 1664x2432 → 3328x4864 | 5.94 | 4.58 | 13.03 | 5.91 |
| 3456x2304 → 6912x4608 | 12.43 | 9.81 | 25.63 | 11.63 |
| 4096x4096 → 8192x8192 | 36.22 | 23.41 | 54.00 | 24.50 |
| 8192x8192 → 4096x4096 | 59.10 | 28.59 | 36.00 | 6.50 |

Nine geometry cases match the previous planar implementation bit-for-bit. The real 4MP latent resized to 3328×4864 also matches an independent bilinear calculation in all 1,517,568 elements; CLI resize and output time 11.52 ms. This does not qualify generation at these larger resolutions. See [development guide](DEVELOPMENT.md#build-and-tests) for reproduction.

## Reproduce

Use `p-image-oss-metal benchmarks --json` for the included measured configurations. To run a new end-to-end test, set the model directory and invoke `generate` with a fixed prompt, seed, dimensions, preset, output path, `--save-latent --json`. Record complete wall time, reported footprint and RSS, system memory pressure, output hashes and the current commit. Compare equal-sized output files using `cargo run --release --example native_image_compare -- ...` (see the example's usage).

All memory values are per-process lifetime peaks, not total machine consumption or simultaneous samples. Physical footprint (`ri_lifetime_max_phys_footprint`) is the macOS memory charge, including compressed and GPU-owned memory; RSS (`ru_maxrss`) includes resident clean file mappings and shared pages. Neither is a minimum RAM requirement. See [Apple’s memory profiling explanation](https://developer.apple.com/videos/play/wwdc2022/10106/). Weight sizes refer only to the DiT.

## Independent Q4 conversion

[Full conversion evidence](../assets/independent-metal-q4-conversion.json). Local official BF16 → G64 in 167.98 s; 15 shards, 947 tensors all byte-identical to the earlier reference. Peak physical footprint 883,291,896 bytes; peak RSS 11,148,853,248 bytes. This is a one-time conversion, not an inference measurement. Host load was not controlled. Reproduce with the setup command and compare independently using `cargo run --release --example compare_checkpoints -- NEW_Q4 REFERENCE_Q4`.


## Current 4MP Metal vs MLX

Same 1664×2432 prompt, seed 42, G64 Q4 DiT weights, eight steps, complete
prompt-to-PNG. Sequential rerun on 2026-12-07 (MLX then Metal), plus the
previous Metal quiet-start measurement. A competing GPU workload started during Metal step 4;
no known competing renderer was sampled during MLX. Each backend produced
its previous PNG and latent byte-for-byte. Full-resolution SSIM
0.974609, PSNR 30.90 dB, latent cosine 0.997459 after
reordering the patch-major Metal latent into MLX layout.
[Raw measurements and load samples](../assets/independent-metal-v01-qa.json).

| Backend | Elapsed wall | Peak footprint | Peak RSS |
| --- | ---: | ---: | ---: |
| Rust/MLX Fast (rerun) | 237.70 s | 2.358 GiB | 1.138 GiB |
| Metal Q4 Fast (earlier quiet-start) | 191.24 s | 2.395 GiB | 2.065 GiB |
| Metal Q4 Fast (concurrent GPU workload) | 352.52 s | 2.355 GiB | 2.065 GiB |

The README comparison includes the earlier Q4 Low Memory request time (258.70 s), rather than external wall time; the Fast rows use external wall time.

The quiet-start sessions show 1.24× observed throughput, not a
matched-load speed ratio. Metal's overlapped run took longer than MLX;
steps 1–3 averaged 20.62 s, step 8 took 94.38 s. Footprint is similar and
Metal RSS is higher. The old 330.74 s MLX result remains historical and
is no longer used to advertise the performance ratio. Same-precision
reference similarity is not an artistic quality score.

Reproduce using the same local Q4 model directory and prompt. Build the
Metal binary and comparator (`cargo build --release --locked --example
native_image_compare --bin p-image-oss-metal`), then run:

```sh
scripts/compare-mlx.sh MLX_BIN METAL_BIN MODEL_DIR 1664 2432 42 \
  "PROMPT" q4-fast NEW_OUTPUT_DIRECTORY
```

The script uses MLX Fast settings, sequential full generation, external
wall time, peak footprint/RSS, full-resolution SSIM/PSNR, latent cosine
similarity / relative L2 after layout alignment, and output hashes.
Run on an otherwise quiet Mac and inspect the sampled load log before
comparing timings. Change dimensions and seed for an 8MP workload or use
`q4-low-memory` to measure the low-memory route. Only the existing Rust/MLX
engine is used as a comparison target.


## 8MP Metal vs MLX

Full 3456×2304 generation, seed 173, the observatory prompt in
`independent-metal-highres-benchmark.json`, same G64 Q4 checkpoint and
eight steps. M1 Max 32 GiB, sequential MLX then Metal; no competing
known renderer sampled at ten-second intervals. One run each.

| Backend | Wall | DiT | VAE | Peak footprint | RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLX Fast | 516.82 s | 470.70 s | 44.03 s | 2.996 GiB | 1.120 GiB |
| Metal Q4 Fast | 478.27 s | 428.24 s | 47.42 s | 3.175 GiB | 2.165 GiB |

Metal takes 7.46% less wall time, but has higher footprint and RSS.
Full-resolution SSIM 0.858590, PSNR 21.95 dB; latent cosine 0.968935,
relative L2 0.249255 (746,496 elements in aligned layouts). Both images
are coherent; Metal adds a central column and changes instrument and
floor ornament detail. The different 4MP prompt and seed preclude
attributing lower similarity solely to resolution.
[Raw evidence](../assets/independent-metal-v01-qa.json).

**Same-latent VAE isolation:** MLX's normalized latent is permuted into
Metal's 2×2 patch-major layout (746,496 identical float32 values,
relative L2 zero) and decoded independently. Metal half8/batch4/overlap64
completed in 43.49 s (0.798 GiB footprint,
0.277 GiB RSS). Against the original MLX PNG, SSIM
0.999924, PSNR 63.91 dB, 92.68% identical RGB pixels,
99.999937% within two levels per RGB channel.
This isolates the composition difference to upstream latent generation,
not the VAE. The precise source (conditioning, noise, or DiT arithmetic)
requires further stage-wise comparison.


## External MLX baseline

The two external MLX comparisons use the original publisher BF16 DiT. Anionex/h3-image-mlx is pinned at
`31d2ad6b62c1b1f791e635faac114c2416ecf7c4`
([source](https://github.com/Anionex/h3-image-mlx/tree/31d2ad6b62c1b1f791e635faac114c2416ecf7c4)).
Its experimental P-H3-Image support is documented for INT8; the
implementation also has a BF16 streaming path. BF16 generation for this exact model succeeded on the M1 Max. The publisher's pinned
Comfy-format P-H3-Image and P-Image-OSS BF16 DiT, encoder and VAE names
are aliases with identical SHA-256 values.

Use original publisher BF16 components, 3456×2304, seed 173, the
same expanded prompt and eight sigmas. The stock pipeline launches
separate text, DiT and VAE processes; measure each stage's peak
physical footprint and RSS with macOS time, and total elapsed time
across all stages. Do not substitute allocator peaks for footprint.
No custom kernels or model optimizations from this project are applied.
The CLI's default manifest checks unrelated MiniMax-H3 weights, so
the comparison invokes its unchanged stage entrypoints with explicit
P-Image-OSS component paths instead. Download the two additional BF16 components using the
pinned publisher revision, reusing the existing DiT:

```sh
hf download PrunaAI/P-Image-OSS-Comfy   text_encoders/p-image-oss_text_encoder_bf16.safetensors   vae/p-image-oss_vae_bf16.safetensors   --revision 177745a635feb2f0adf3db3693297cb63fea3dda   --local-dir MODEL_ROOT/source/comfy
UPSTREAM_PYTHON scripts/compare-external-mlx.py   UPSTREAM_ROOT MODEL_ROOT METAL_BIN NEW_OUTPUT_DIR
```

The script verifies publisher SHA-256 values before timing, measures
the unchanged upstream stages separately and renders the same case
with Metal. Both engines completed the full 3456×2304 render on December 8, 2026.

| Backend | Peak physical footprint | Peak RSS | End-to-end elapsed |
|---|---:|---:|---:|
| Phosphene / MLX | 8.18 GiB | 8.03 GiB | 591.22 s |
| Anionex / MLX | 5.14 GiB | 5.08 GiB | 676.58 s |
| Rust / Metal | 3.12 GiB | 1.96 GiB | 594.56 s |

[Measurement record](../assets/external-mlx-bf16-benchmark.json).
One run per backend, same Mac and BF16 DiT weights, prompt,
seed, dimensions and eight sigmas. Phosphene was measured in a separate
session later that day (85% free memory before its run vs 87% before Metal).
Metal used 61.8% less physical footprint and 75.5% less RSS than Phosphene,
with 0.6% longer elapsed time; versus Anionex the reductions were 39.3%,
61.3%, and 12.1%, respectively. Anionex MLX 0.32.5 uses the original BF16 VAE;
Metal's BF16 preset uses half8 VAE arithmetic. Text and VAE checkpoint
formats differ. These are engine-preset comparisons, not identical
arithmetic. Physical footprint and RSS use the maximum of the three
non-overlapping Anionex stage processes versus the single-process
Phosphene and Metal runs.
The Anionex VAE was the peak memory stage (5.14 GiB); its DiT peaked
at 3.30 GiB. The measured reduction
is a single-run result, not a stable throughput guarantee.

Both outputs show the requested observatory scene with coherent details.
Composition and pixels differ (luminance SSIM 0.513,
PSNR 12.80 dB). No pixel parity or equivalent-quality claim.
Original output images remain local. The historical Rust/MLX figures
below are internal engineering data, not this external baseline.

## Phosphene / mrbizarro external baseline

The original project used [mrbizarro/minimax-h3-mlx at 4df59c7](https://github.com/mrbizarro/minimax-h3-mlx/tree/4df59c71629d6c65a6473fee822ae498f66922d0). Its P-H3 runner loads the DiT fully resident and expects interleaved QKV and an unmerged adapter in the documented CLI. The original merged BF16 file is not directly compatible. The DiT alone is 37.69 GiB, larger than installed RAM; this is checkpoint capacity, not a measured peak or proven OOM.

For a matched BF16 comparison, use the same project's [low-memory revision 2601037](https://github.com/mrbizarro/minimax-h3-mlx/tree/26010372e81af2224da97e6ea27e6be3bcb6d957). Header preflight found all expected tensors and matching shapes (only recomputed rope.inv_freq is extra). The harness calls unmodified upstream stage functions and block streamer, with lossless QKV and upstream VAE layout conversion outside the measured render.

```sh
UPSTREAM_PYTHON scripts/compare-phosphene.py UPSTREAM_ROOT MODEL_ROOT PREPARED_DIR NEW_OUTPUT_DIR --prepare
/usr/bin/time -l UPSTREAM_PYTHON scripts/compare-phosphene.py UPSTREAM_ROOT MODEL_ROOT PREPARED_DIR NEW_OUTPUT_DIR
```

The full render completed on December 8, 2026: 591.22 s external wall,
8.18 GiB peak physical footprint, 8.03 GiB RSS, 538.44 s denoise and
47.53 s decode including VAE load and PNG save. The 50 blocks streamed
with three 0.718 GiB slots; no blocks were resident. The 52 QKV tensors
were verified bit-exact after row permutation, and the converted VAE
matches the upstream tensor SHA-256. No LoRA, quantization or upstream
source edits were applied. The harness selects the upstream streaming
policy and P-H3 functions; this is not the stock resident CLI.

The generated image is visually close to Metal, with luma SSIM 0.912,
PSNR 26.17 dB and mean absolute RGB error 5.59/255. Exact pixels are 2.87%;
this is not bitwise parity or proof of equal perceptual quality. See the
[raw benchmark data](../assets/external-mlx-bf16-benchmark.json) for all
three measurements and image hashes. Layout preparation is excluded.

## Native Metal speed and memory profiles

Same 3456×2304 prompt, seed 173 and eight steps as the external comparison.
The five Metal runs used the identical pinned executable as the earlier
BF16 benchmark, sequentially on December 8, 2026. External MLX timings
are from separate sessions. The README separates Q4 and BF16, with
independent bar scales for each precision. The matched external Q4 and documented Anionex INT8 comparisons are complete.
Do not attribute cross-precision differences to the runtime alone.

| Configuration | Wall time | Peak physical footprint | Peak RSS | SSIM vs Metal BF16 |
|---|---:|---:|---:|---:|
| BF16 | 615.18 s | 3.12 GiB | 1.94 GiB | 1.000 |
| BF16 Speed (custom) | 576.41 s | 5.99 GiB | 4.80 GiB | 1.000 |
| BF16 Reuse (experimental) | 528.57 s | 3.28 GiB | 2.08 GiB | 0.728 |
| Q4 Fast | 448.94 s | 2.85 GiB | 2.15 GiB | 0.592 |
| Q4 Low Memory | 611.17 s | 2.39 GiB | 0.91 GiB | 0.592 |

[Raw results and settings](../assets/metal-speed-8mp-benchmark.json).
BF16 Speed uses four resident blocks and VAE batch16; it produces a
byte-identical PNG but saves only 6.3% elapsed time at 1.92× footprint.
The two Q4 presets produce byte-identical PNGs; Fast saves 26.5% time
relative to Low Memory, at higher RSS. Reuse skips 42 blocks and changes
image details. Q4 changes composition relative to BF16. All outputs
depict coherent scenes, but SSIM is fidelity, not aesthetic quality.
Each setting has one observation; boundary memory availability was
84–85%, with no swap growth. Six-step generation remains research-only.

Reproduce with the original Metal BF16 reference image:

```sh
python3 scripts/compare-metal-presets.py METAL_BIN MODEL_ROOT BF16_PNG IMAGE_COMPARE_BIN q4-fast NEW_OUTPUT_DIR
```

## Matched Q4 external baseline

Both Phosphene modes use the exact same affine Q4 G64 DiT checkpoint pack
as Metal Q4, with the published model's non-quantized AdaLN. Tensor keys
and shapes match upstream; sampled interleaved QKV rows match the BF16
source. No upstream source or kernels are modified. The text encoder and
VAE implementations and arithmetic differ.

| Backend | Wall time | Peak physical footprint | Peak RSS |
|---|---:|---:|---:|
| Phosphene Q4 resident | 675.45 s | 14.36 GiB | 9.31 GiB |
| Phosphene Q4 stream | 662.98 s | 8.18 GiB | 6.95 GiB |
| Metal Q4 Fast | 448.94 s | 2.85 GiB | 2.15 GiB |
| Metal Q4 Low Memory | 611.17 s | 2.39 GiB | 0.91 GiB |

[Raw results and exact checkpoint hashes](../assets/external-q4-benchmark.json).
Same Mac, 3456×2304, seed 173, eight steps and prompt. One observation per
configuration, measured in separate sessions. Physical footprint and RSS
are macOS process peaks. Metal Fast versus Phosphene stream: 32.3% shorter
elapsed time and 65.2% lower physical footprint. Phosphene stream and
resident images are pixel-identical; Metal Fast and Low Memory PNGs
are byte-identical. Phosphene and Metal images look close with differences
in details (SSIM 0.8923); this is not proof of equivalent aesthetic quality.
Anionex's documented INT8 DiT/text encoder run is reported separately below;
it is not an equal-precision Q4 comparison.

Reproduce using the prepared P-H3 text/VAE components from the BF16
comparison and the existing Metal Q4 checkpoint directory:

```sh
/usr/bin/time -l UPSTREAM_PYTHON scripts/compare-phosphene.py UPSTREAM_ROOT MODEL_ROOT PREPARED_DIR NEW_OUTPUT_DIR --checkpoint MODEL_ROOT/dit-q4 --dit-mode stream
```

## Anionex INT8 external baseline

Anionex uses the publisher's INT8 ConvRot DiT and INT8 text encoder,
with the BF16 VAE, at the same pinned upstream revision as above.
The documented streaming configuration enables prefetch and async
evaluation. No upstream source changes. Same Mac, prompt, seed 173,
3456×2304 and eight steps.

| Backend | Wall time | Peak physical footprint | Peak RSS |
|---|---:|---:|---:|
| Anionex INT8 | 655.82 s | 5.14 GiB | 5.07 GiB |
| Metal Q4 Fast (paired rerun) | 470.74 s | 2.85 GiB | 2.16 GiB |

[Raw results, weight hashes and settings](../assets/external-int8-benchmark.json).
The paired Metal run saves 28.2% elapsed time and 44.6% physical footprint
but uses a different quantization scheme, text encoder precision and VAE
arithmetic. These are full-pipeline trade-offs, not equal-precision
kernel speedups. Both images depict coherent scenes; composition differs
(SSIM 0.470). Metal's output is byte-identical to its earlier 448.94 s run.
The README shows that earlier run alongside the other Metal presets;
the paired rerun is retained here. One observation per external setting.

Reproduce using the verified publisher INT8 DiT/text weights and BF16 VAE:

```sh
UPSTREAM_PYTHON scripts/compare-external-mlx.py UPSTREAM_ROOT MODEL_ROOT METAL_BIN NEW_OUTPUT_DIR --precision int8
```

## BF16 8MP three-way comparison

Reproduce the historical 12 GiB partial-residency MLX profile, streamed
MLX Fast and Metal BF16 with the original checkpoint and the observatory
prompt. The historical 768×512 allocation results (14.686 GiB resident,
1.585 GiB streamed) are MLX allocator measurements, not physical footprint.
They must not be plotted against Metal process memory. This is a separate internal experiment, not the external baseline above.

```sh
scripts/compare-bf16.sh MLX_BIN METAL_BIN MODEL_DIR 3456 2304 173 NEW_OUTPUT_DIRECTORY
```

The script records external wall time, RSS, physical footprint, exit
status, load and output comparisons. Partial residency uses the historical
12 GiB budget; it is not an unoptimized upstream implementation.

## Qualified wide-N production fragment kernel

The saved exact 4MP wide-N latent from the interrupted render was
recovered with the normal VAE (half8/batch4/overlap64, 117 tiles,
36 layers). Decoder 22.999 s, external wall 23.06 s; peak footprint
0.606 GiB, RSS 0.281 GiB. PNG bytes and all 4,046,848 RGB pixels match
the reference; SSIM 1.0, zero channel error. No other known renderer
sampled. This is recovery, not a second full denoise measurement.

Actual 8MP 7995-token input, first-layer Q4 weights and activation,
CPU-packed fragment layout. Six alternating trials per variant, all
BF16 output words exact. GPU medians (ms), excluding activation packing:

| Projection | Stripe4 baseline | Wide-N | Stripe1 | Stripe8 | Stripe16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| attn.qkv_proj | 190.493 | 184.587 | 190.510 | 190.495 | 190.498 |
| attn.out_proj | 63.616 | 61.759 | 63.615 | 63.634 | 63.639 |
| mlp.fc1 | 253.868 | 246.029 | 253.875 | 253.868 | 253.870 |
| mlp.fc2 | 126.962 | 123.247 | 126.925 | 126.935 | 126.945 |

Sum of four GPU medians 634.939 -> 615.623 ms (3.04%
shorter). Not a full layer or full render speed ratio. The combined
comparison process peaks at 3.713 GiB footprint,
1.966 GiB RSS; not route-specific.
No other named renderer sampled. Stripe ordering gives no material
benefit. Wide-N now replaces the normal fragment kernel: two SIMD
groups, 32×64 ownership per group, same physical 64×64 tile, K8 order
and BF16 rounding. Old kernel remains research-only. No new preset,
weight conversion or runtime dependency. Full 4MP Wide-N reference generation was later verified; see the QA data above.
[Evidence](../assets/independent-metal-fragment-scheduling.json).


## Transactional VAE residual recovery

The promoted wide-N CLI completed fixed 4MP Q4 in 288.60 s
(request), 289.13 s wall, DiT 256.61 s,
VAE 29.22 s. PNG and latent byte-identical. System free
memory fluctuated 27–88%; no named competing renderer sampled.
Do not compare wall speed directly to the earlier quiet-start render.

The decoder now writes the first residual to one reusable tentative
FP32 buffer, runs the second residual on that buffer and swaps only
after success. On interactivity error it splits attention and MLP
submissions and restarts the complete layer from the committed input.
Fatal GPU errors are not retried. No normal-path extra command buffer;
additional capacity is about 8.16 MiB for batch4, plus at most 6.12 MiB
for its partial final batch. Embedding and pixel-head commands unchanged.
Reviewed ggml Metal command buffer chunking, no external dependency.

| Same-latent 4MP VAE | Decoder time | Peak footprint | RSS |
| --- | ---: | ---: | ---: |
| Previous (rebuilt) | 38.18 s | 0.613 GiB | 0.279 GiB |
| Transactional | 38.54 s | 0.626 GiB | 0.288 GiB |
| Transactional, injected twice | 34.53 s | 0.665 GiB | 0.307 GiB |

Both normal runs produce byte-identical PNG; injected test matches all
4,046,848 RGB pixels. Injected software errors after completed GPU
writes (full layer and split MLP) test replay even when tentative output
has been fully modified. They do not reproduce actual driver abort.
Timing is a sequential single sample, not a matched-load speed claim;
injected test also retains reference image. See [raw evidence](../assets/independent-metal-vae-recovery.json).
