# Historical optimization experiments

Preset names for v0.1.0: BF16 (`bf16`, formerly Quality), Q4 Fast
(`q4-fast`, Speed), Q4 Low Memory (`q4-low-memory`, Compact), and BF16
Reuse (`bf16-reuse`, Draft; experimental). Existing measurements retain
their historical names. Settings and numerical results are unchanged.

Measurements from the independent engine before extraction into this repository. Revisions refer to the source repository. The standalone Q4 follow-up below includes new full-render timing.

- [4 MP full Quality / Compact / historical Draft](../assets/independent-metal-presets-benchmark.json): same 1664×2432 prompt and seed 42, 8 steps, 400 layers. Exact PNG and latent compared to respective same-precision references; Q4 versus BF16 similarity is not aesthetic evaluation. Variable load and an interactivity retry prevent a controlled speed ranking.
- [8 MP artwork and kernel measurements](../assets/independent-metal-highres-benchmark.json): 3456×2304, seed 173, 8 steps, different prompt and concurrent workloads. No matched MLX render. Actual artwork hash is retained; the artwork itself is not bundled due to territorial license restrictions.
- [Speed qualification](../assets/independent-metal-speed-preset-benchmark.json): historical GPU Q4 route 271.45 s; earlier GPU-route attempts failed or were interrupted; now this route is named Compact and has completed (see below).
- [Configuration matrix](../assets/independent-metal-config-matrix-benchmark.json): distinguish decoder-only, projection-only and full-render results. CLI/UI data in [native-configurations.json](../assets/native-configurations.json).
- [Model similarity](../assets/independent-metal-model-similarity.json): matched reference comparisons, not aesthetic ratings.

Use `p-image-oss-metal benchmarks --json` for the included measured configurations. To run a new end-to-end test, set the model directory and invoke `generate` with a fixed prompt, seed, dimensions, preset, output path, `--save-latent --json`. Record complete wall time, reported footprint and RSS, system memory pressure, output hashes and the current commit. Compare equal-sized output files using `cargo run --release --example native_image_compare -- ...` (see the example's usage).

All memory values are per-process lifetime peaks, not total machine consumption or simultaneous samples. Physical footprint (`ri_lifetime_max_phys_footprint`) is the macOS memory charge, including compressed and GPU-owned memory; RSS (`ru_maxrss`) includes resident clean file mappings and shared pages. Neither is a minimum RAM requirement. See [Apple’s memory profiling explanation](https://developer.apple.com/videos/play/wwdc2022/10106/). Weight sizes refer only to the DiT.

## Independent Q4 conversion

[Full conversion evidence](../assets/independent-metal-q4-conversion.json). Local official BF16 → G64 in 167.98 s; 15 shards, 947 tensors all byte-identical to the earlier reference. Peak physical footprint 883,291,896 bytes; peak RSS 11,148,853,248 bytes. This is a one-time conversion, not an inference measurement. Host load was not controlled. Reproduce with the setup command and compare independently using `cargo run --release --example compare_checkpoints -- NEW_Q4 REFERENCE_Q4`.

## Standalone Q4 routes and fused preparation

[Fresh measurements](../assets/independent-metal-route-qualification.json).
Both 1664×2432 / 8-step / seed42 full renders match the earlier
Q4 PNG and latent exactly. No retry in either render. CPU route
now Speed, GPU route now Compact; identical Q4 checkpoint storage.

| Route | Request (s) | DiT (s) | Decode (s) | Footprint (GiB) | RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| Speed | 464.044 | 430.444 | 30.761 | 2.332 | 4.795 |
| Compact | 373.631 | 336.887 | 34.076 | 1.710 | 4.780 |

Variable host load, including concurrent Anima during the CPU run.
Past CPU route 311.152 s, past GPU route 271.452 s (older decoder);
do not claim a controlled ranking. Compact lowers physical footprint
by 26.7% in the fresh pair. Speed is throughput-oriented, not guaranteed
fastest. No approximation in either route.

New independent CPU Q4-to-FP16 fusion computes the exact BF16 maximum
from actual packed nibble extrema, skipping scans when the affine
endpoints cannot increase it. Uses the same BF16 rounding and 64-row
scale, then emits FP16 from a 16-entry lookup. All 385,351,680
first-block prepared weight words and scales match by hash; median
preparation 43.928→27.558 ms (-37.3%), three measurements each.
Combined pack benchmark footprint 0.764 GiB, RSS 0.977 GiB.

Real 4039-token 8-layer diagnostic, four passes per variant:
baseline median 8.495 s (5.595–10.837), fused 6.549 s
(5.589–9.141), fused + four resident blocks 5.664 s
(5.645–5.698). Entire 43,427,328 output words per trial match
exactly. Combined diagnostic peak 5.998 GiB, RSS 5.324 GiB;
resident adds approximately 2.871 GiB of immutable weights.
Load varied; timing ranges overlap. Fusion remains tuning-only
(mode 3) and residency is not promoted. Full fusion render not
yet qualified. Existing MLX quantized.h reference inspected,
no new runtime dependency. New native diagnostic builds its own
4MP input, without MLX fixtures.

## Fused CPU and resident Speed qualification

[Raw metrics](../assets/independent-metal-fused-qualification.json).
Full 1664×2432, seed42, eight steps, all 400 DiT layers; same
production renderer cc1c676, Q4 checkpoint, prompt, half8 VAE,
64px overlap and batch4. Sequential pair, one run per route.

| Route | Request (s) | DiT (s) | VAE (s) | Footprint (GiB) | RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| Speed, fused CPU / 8 resident | 241.651 | 214.869 | 24.354 | 8.097 | 7.801 |
| Compact, GPU prefetch | 260.296 | 234.708 | 23.224 | 1.711 | 4.947 |

Speed is 7.16% shorter, with 6.386 GiB
more peak physical footprint. Both PNG and latent byte-identical
to Q4 reference. No retries. Swap 1434.75→1426.75 MiB and
unchanged over Compact. Memory-pressure indicator 88% at all
start/end boundaries. No named competing generator at sampled
boundaries; not guaranteed isolated or generalizable. No
separate full fusion-only/cache-only measurement; do not
attribute the entire gain to either alone.
Speed is now the fastest observed full-generation preset.
Custom --q4-preparation direct|fused (fused requires Q4 fast
profile; active at >=2048 tokens) and --resident-blocks 0..16.
The historical eight-resident Speed was generation-only. The current
streamed tiled Speed supports refinement (milestone 39).

## Release acceptance: actual GUI, 4MP and high-resolution diagnostic

[Evidence](../assets/independent-metal-release-acceptance.json).
Named Quality from actual browser, 1664×2432, seed42, eight steps:
655.366 s request, 621.469 s DiT, 30.514 s VAE, peak physical
footprint 2.337 GiB, RSS 4.776 GiB. PNG and latent byte-identical
to prior BF16 reference; no nonfinite values. Original-resolution
face and hand crops visually inspected, no new major artifacts.
Concurrent H3/Anima load; do not rank against earlier Q4 timings.
The later bounded half-projection recovery was not in this render binary.

Speed 3456×2304 was cancelled through the browser after one
118.389 s step because of concurrent memory pressure. No full image,
full time or peak memory claim. Own child exited, no partial gallery
entry. Installed BF16 and Q4 verified through the UI; new network
download and GUI latent refine are not yet exercised.

Real 3456×2304 observatory input, 7995 tokens, four DiT layers,
Q4 fused CPU preparation, no resident weights, normal production
block layout, two samples per route:

| Route | Samples (s) | Median (s) |
|---|---:|---:|
| Baseline | 21.567 / 16.638 | 19.102 |
| Wide attention | 31.742 / 17.906 | 24.824 |
| Wide GEMM | 20.568 / 23.051 | 21.809 |
| Both | 21.498 / 23.894 | 22.696 |

All 42,981,120 output words per trial match exactly. Combined
diagnostic peak footprint 3.477 GiB, RSS 1.816 GiB, wall 184.35 s;
not per-route peaks. Concurrent generators varied load. No
demonstrated speed gain; keep existing kernels. Half projection
512/64-row recovery arithmetic exact at 7995 tokens (synthetic
128×128 narrow projection regression, not throughput or full recovery).
Existing Metal Flash Attention clone reviewed; no new runtime dependency.

## Direct tiled Q4 preparation

[Measurements](../assets/independent-metal-tiled-layout.json).
A 64-row, 8-element reduction-tile layout places each GPU
workgroup's 128-bit reads consecutively. CPU affine Q4 expansion
writes FP16 directly into that layout; GPU activation packing uses
the same order. Original per-64-row scale, K accumulation order
and BF16 epilogue are unchanged. No additional full weight
buffer. Partial activation groups are padded in scratch only.
Existing metal-benchmarks source reviewed; no new dependency.

Actual 4MP, 20 layers, same initial input, two timestep tables,
separate-process tiled/base/base/tiled. No competing named
generators at sampled boundaries; stable step timings.

| Route | Median (s) | Peak footprint (GiB) | RSS (GiB) |
|---|---:|---:|---:|
| Row-major, no resident | 10.531 | 2.256 | 1.858 |
| Tiled, no resident | 10.177 | 2.258 | 1.860 |
| Row-major, 8 resident | 10.677 | 8.002 | 7.601 |
| Tiled, 8 resident | 10.317 | 8.003 | 7.601 |

Same output hashes for every 21,713,664-word pass; 3.36% and
3.38% shorter respectively. Resident comparison sequential pair.
Separate 0/4/8/16 sweep under concurrent Anima: footprint
2.257/5.137/8.010/13.780 GiB; no demonstrated advantage from
increasing cache. Original 20-layer diagnostic is not full generation.
First-block projection timings and repack costs are in JSON;
both8 FC2 90.414→80.408 ms, including separate repack 86.259 ms.

Full standalone CLI, mode4, no resident cache, 1664×2432,
seed42, 8 steps, all 400 layers: 228.108 s request (203.134 s
DiT, 23.208 s VAE), 2.372 GiB peak footprint, 4.958 GiB RSS.
PNG and latent byte-identical to prior Q4 reference. Earlier
Speed 241.651 s / 8.097 GiB is a separate-session observation;
not a controlled full-render speedup. Use tiled/no-resident
as Speed; old fused route remains Custom. 8MP and full latent
refine qualification remain.

## VAE tile locality and 7.74MP batch comparison

[Evidence](../assets/independent-metal-vae-tile-layout.json).
Same retained 2304×3360 latent, 216 tiles, 64px overlap, 36
layers. Every PNG from all five runs is byte-identical. No
change to the denoiser or model. CPU tile conversion uses
one bounded 64-row stripe (1 MiB maximum), exact scale and
FP16 conversion; GPU dense kernel preserves bias and BF16
epilogue. CPU real-weight preparation hashes match, but extra
layout work increases preparation time. Synthetic biased GEMM
regression at 1044 rows (four tiles), n128/k192, exact.

| Decoder | Batch | Decode (s) | Load |
|---|---:|---:|---|
| Half8, old renderer | 4 | 235.712 | H3/Anima |
| Tiled8 | 4 | 110.499 | Anima at start |
| Half8 | 4 | 98.705 | No named competitor at boundaries |
| Half8 | 8 | 47.015 | No named competitor at boundaries |
| Tiled8 | 8 | 61.906 | H3 started during run |

Half8 batch4/8 observed peak footprint 0.817/0.920 GiB,
RSS 4.778/4.779 GiB. Batch8 took 52.4% less time in these
sequential low-load measurements, one sample each. Retain
batch4 preset default for prior high-resolution interactivity
failures; batch8 is already available in Custom and its measured
tradeoff is in the UI. Tiled8 remains low-level opt-in
(P_IMAGE_VAE_HALF=tiled8 for decode diagnostics); no
demonstrated speed benefit, no additional curated preset.
All five memory peaks and load context are recorded in JSON.
Actual anonymous pinned VAE config and license download
succeeded; config byte-identical. Fresh full model setup remains
unqualified. Existing MLX steel loader clone inspected;
no runtime dependency added.

### VAE final RGB unpack (CPU-only)

The decoder emits three planar 16×16 channels per spatial token.
Walk patch-local contiguous rows, interleave RGB, and check finite
values in the same pass. Exclude the five register tokens as before.
ABBA on synthetic 216 × 256×256 tiles, release Rust, M1 Max:
old 39.465/35.883 ms; patch-major 8.234/8.359 ms (median
37.674→8.297 ms). Every test float matches bitwise; nonfinite input
is rejected. This saves only about 29 ms in this microbenchmark;
no end-to-end speed or new peak-memory claim. Real PNG requalification
is pending. Reproduce with `cargo test --release --locked --lib
patch_major_unpack_benchmark -- --ignored --nocapture`.

### External GEMM comparison

Reviewed a sparse clone of [llama.cpp](https://github.com/ggml-org/llama.cpp)
revision `8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b`, specifically
`ggml/src/ggml-metal/kernels/mul_mm.metal` and `dequantize.h`.
Its pre-tensor path stages 64×32 output tiles with K=32, decodes
quantized weights into threadgroup memory, and uses four SIMD groups
with FP32 accumulators. Our G64 affine BF16 rounding, per-64-row
FP16 scaling and BF16 epilogue differ, so its kernel cannot be used
as an exact substitute. The current engine already has direct Q4
staging diagnostics; prioritize profiling prepared FP16 tile GEMM
and VAE batch8 rather than blindly porting GGUF kernels. No third-party
code imported into the renderer; reference clone stays outside this
repository in ignored research storage.

## High-resolution refinement and tiled staging

[Evidence](../assets/independent-metal-highres-refine.json).
Actual GUI refinement of the retained 1664×2432 Q4 reference
PNG/latent, seeded in an isolated test gallery, to 2304×3360.
Seed42, same prompt, one final step, all 50 DiT/36 VAE layers,
mode4 tiled, zero resident, Half8 batch4 overlap64.
480.133 s request, 260.625 s denoise, 215.384 s decode,
3.038 GiB peak footprint, 3.541 GiB RSS. Saved gallery recipe
and finite 725,760 FP32 values verified. Overview visually
coherent, no new major defects observed; not an aesthetic
quality score. Concurrent H3/Anima; not a speed ranking.

Real 3456×2304 observatory input, 7995 tokens, two layers,
same production compact activations and prefetched weights.
Initial five-route sweep (two samples each) exact but competing
H3 varied load. Focused low-load six-run symmetric order:

| Route | Samples (s) | Median (s) |
|---|---:|---:|
| Row-major fused | 2.896453 / 2.930458 | 2.913456 |
| Existing tiled8 | 2.715876 / 2.715875 | 2.715876 |
| Tiled8 with 16-element reduction staging | 2.921093 / 2.922984 | 2.922039 |

All 42,981,120 intermediate BF16 words match exactly.
Existing tiled8 is 6.78% shorter than row-major in this test.
Combined focused process peak footprint 3.398 GiB, RSS 2.671
GiB; not individual route peaks. Do not extrapolate to full render.
Larger stages and ping-pong variants did not demonstrate a gain
over existing tiled8 at low load; no new preset. CPU tile write
ordering test on all 385,351,680 layer-0 weights exact, warm
serial median sums 88.95→99.97 ms (cold first row sample excluded),
so no adoption. Existing metal-benchmarks and MLX Steel fragment
source inspected; no new runtime dependency. Standard DiT now
reports every five completed layers through existing progress UI.

The same 7.74MP refinement was then completed through the public
CLI with row-major fused Q4, identical seed, input, schedule and
decoder: 367.524 s request, 115.609 s denoise, 250.029 s decode,
3.070 GiB peak footprint, 2.146 GiB RSS. Final PNG and latent
byte-identical to the tiled GUI run. Different competing load;
no whole-request ranking. Speed now supports refine and its
selection/measurement display was verified in the actual browser.

## DiT output workgroup, operand access and shared-memory stride

[Raw measurements](../assets/independent-metal-dit-workgroup.json).
Actual 3456×2304 Q4 input (7995 tokens), two layers, same 64-row
physical packing, FP16 operands, FP32 accumulation and BF16 output.
All 42,981,120 output words match per route. Larger 128×64/64×128
output workgroups with four/eight SIMD groups took 3.057–3.411 s
(medians), versus 2.796 s baseline. Direct register loads from
packed device memory (A, B or both), native SIMD loads, and changed
stripe ordering were also evaluated. Initial stripe16 advantage
vanished in focused comparisons (8MP 2.730→2.734 s; 4MP
1.365→1.555 s, with varying competing load). Padding sweep:
8/0/16/24 elements 2.388/2.380/2.509/2.398 s. No material
reproducible improvement; retain the qualified Speed kernel.
Memory is combined per sweep, not per route; all samples are in JSON.
Reproduce with the existing ignored `q4_tiled_staging_real` test
and `P_IMAGE_TEST_TILED_RECT`, `P_IMAGE_TEST_TILED_ACCESS`,
`P_IMAGE_TEST_TILED_STRIPE`, or `P_IMAGE_TEST_TILED_PAD` set to 1;
optional `P_IMAGE_TEST_TILED_4MP=1`. No new runtime preset.

## DiT phase profile and exact shared FP32 Attention

[Raw measurements](../assets/independent-metal-attention-stage.json).
8MP actual 7995-token Q4 input, median GPU command buffer duration
per phase: attention 342.93 ms, FC1 313.99 ms, QKV 236.13 ms,
FC2 160.67 ms, output projection 80.39 ms, other 13.55 ms.
Profiling uses separate submissions; profiled and normal output exact.
Attention is the largest single phase; four projections sum to 69%.
Share exact BF16-to-FP32 K/V conversion in threadgroup memory,
retain FP32 MMA/softmax and original 16-key order, skip rescaling
only if all lanes have factor one. No new device buffers. 8-layer
symmetric comparison, actual inputs, 2 samples per route:

| Resolution | Previous | FP32 staging + skip | Reduction |
|---|---:|---:|---:|
| 3456x2304 | 10.022 s | 9.365 s | 6.56% |
| 1664x2432 | 4.480 s | 4.308 s | 3.85% |

All output words exact (42,981,120 / 22,423,296). Sweep memory
combined 4.243/3.406 GiB footprint, not per route. Native SIMD loads
and 8x8 fragment-major staging also exact; no clear additional win.
Current Speed auto uses FP32 staging+skip on M1 Max tiled Q4, >=2048
sequence tokens, if 256-thread pipeline available. Explicit Standard
retains old path; BF16, checked and wide routes unchanged.
Full named Speed CLI 1664x2432, seed42, all 400 layers: 256.288 s
(221.202 s DiT, 33.249 s VAE), 2.354 GiB footprint, 4.955 GiB RSS.
PNG and latent SHA-256 match previous Q4 reference. First four steps
25.30-25.33 s, later 28.88-30.47 s; no full-render speed improvement
over historical 228.108 s is established. New kernel chosen for
matched layer evidence, not cross-session speed ranking.
Existing metal-flash-attention source (8671cdd) inspected, no imported
implementation. Reproduce with ignored q4_tiled_staging_real and
P_IMAGE_TEST_PHASE_PROFILE=1, or P_IMAGE_TEST_ATTENTION_STAGE=1 with
P_IMAGE_TEST_ATTENTION_FOCUS=1 (8 layers) / P_IMAGE_TEST_ATTENTION_TILE=1
(2 layers); optional P_IMAGE_TEST_TILED_4MP=1. All raw data retained.

## QKV / FC1 paired fragments and fused tiled gate

[Raw measurements](../assets/independent-metal-projection-fragments.json).
Actual first-block normalized activations and G64 Q4 weights from
1664x2432 observatory input. Time is GPU command-buffer duration;
input packing, other block phases, and image decode excluded.
The initial standalone paired kernel triggered Metal interactivity
errors and was removed. The revised trials use the qualified GEMM
schedule, changing only 32-bit paired fragment accesses/output stores.
All revised outputs match the baseline exactly. In the focused 2048-row
comparison (six samples per route), QKV baseline/A-pair/store/all-pad0
medians are 149.128/146.894/173.877/215.231 ms; FC1 respectively
207.454/203.213/192.720/176.454 ms. Concurrent H3/Anima caused large
within-route timing variation; 1024-row results do not corroborate
FC1 all-pad0. Do not promote any pair candidate.

The tiled FC1 gate/value fusion preserves BF16 rounding and the
existing SiLU lookup, then emits only the hidden output. At 2048 rows
all 29,360,128 BF16 hidden words match; separate/fused medians
168.302/169.155 ms (four samples each). Avoidable gate/value buffer
capacity is 112 MiB, or 437.23 MiB for 7995 rows; not a measured
renderer peak-memory reduction. Combined sweep footprints 1.998,
2.094, 2.107 GiB respectively; no per-route memory ranking. Keep
fusion tuning-only. No new full-render speed or quality result.

Reproduce with ignored q4_tiled_staging_real, P_IMAGE_TEST_TILED_4MP=1,
P_IMAGE_TEST_PAIR_PROJECTIONS=1, P_IMAGE_TEST_PAIR_ROWS=2048 and
P_IMAGE_TEST_PAIR_FOCUS=1 (paired variants) or P_IMAGE_TEST_GATE_TILED=1
(fused gate). Input prompt/checkpoint env as above. Existing llama.cpp
Metal source reviewed (8e821c7); no external code imported.

## Q4 checked Q/K and projection SIMD distribution

[Raw measurements](../assets/independent-metal-q4-checked-groups.json).
Actual 3456x2304 / 7995-token tiled Q4 input. The existing scaled
FP16 Q/K round-trip check was tested against current shared FP32
Attention. Eight-layer symmetric comparison: FP32 8.807/11.288 s,
checked 9.999/9.236 s; exact 42,981,120 output words. In the two-layer
phase profile all 56 heads passed every measured check. Median
Attention GPU phase (including check/pack) 355.814 ms baseline,
343.590 ms checked, 555.207 ms checked with shared FP32 V.
Separate accepted/rejected dispatches were slower (603.895 ms
half, 626.972 ms half + float V, versus 447.024 ms baseline in
that sweep). Exact outputs, but no reproducible whole-stack win.
Keep all new paths diagnostic-only; rejection path not separately
qualified on actual Q4 heads that fail the check.

For FC1/QKV, retain the physical packed tile and K accumulation order,
change SIMD group distribution within each 64x64 output tile. Six
samples per route, actual normalized first-block activations:

| Rows | Projection | 2x2 baseline | 4x1 | 1x4 |
|---:|---|---:|---:|---:|
| 2048 | QKV | 60.157 ms | 59.538 ms | 58.745 ms |
| 2048 | FC1 | 98.754 ms | 100.527 ms | 98.541 ms |
| 7995 | QKV | 394.960 ms | 424.109 ms | 401.425 ms |
| 7995 | FC1 | 979.969 ms | 985.776 ms | 935.430 ms |

8/16 SIMD group variants also exact but slower at 2048 rows. On
7995 rows, exact 171,924,480 QKV and 229,232,640 FC1 words. Timing
variation is large, especially at 7995 rows; no reproducible gain.
Combined process footprint 2.107/3.720 GiB, RSS 1.251/1.755 GiB
for projection sweeps. Attention sweeps footprint 3.272-3.651 GiB.
Not per-route memory measurements. Existing Metal Flash Attention
clone (8671cdd) reviewed for staging/caching; no imported code.

The 50-layer Attention comparison was invalidated: the tool call
was replayed after a connection failure, two processes shared the
log and GPU. Both own processes stopped; no speed claim. For a
bounded rerun, use ignored `q4_tiled_staging_real`,
`P_IMAGE_TEST_ATTENTION_STAGE=1 P_IMAGE_TEST_ATTENTION_FULL=1` and
`P_IMAGE_TEST_ATTENTION_ROUTE=standard` or `float_stage` in separate
processes with separate logs. Single-route output has a fixed FNV-1a
hash, not a claim of direct word equality. For direct word comparison
omit the route selector. For checked trials use
`P_IMAGE_TEST_Q4_CHECKED=1` with optional `P_IMAGE_TEST_Q4_CHECKED_PROFILE=1`,
`P_IMAGE_TEST_Q4_CHECKED_VARIANT=1` or `P_IMAGE_TEST_Q4_CHECKED_SPLIT=1`.
For group tests use `P_IMAGE_TEST_PAIR_PROJECTIONS=1 P_IMAGE_TEST_TILED_GROUPS=1`,
`P_IMAGE_TEST_PAIR_ROWS=7995 P_IMAGE_TEST_PAIR_FOCUS=1` for full 8MP rows.

## Packed K8 projection register lookahead

[Raw measurements](../assets/independent-metal-projection-lookahead.json).
Existing tiled GEMM loads each packed operand into shared memory before
MMA. New tuning variants retain one 128-bit next operand per lane,
advance a vector pointer by 64 per K8 step, and alternate shared banks.
A barrier protects each bank before its use; each accumulator retains
the original K order. Four placements/stride variants were measured,
including existing ping-pong (without register lookahead) as a control.
Actual Q4 FC1/QKV, six samples per route:

| Rows | Projection | Current | Register lookahead (after fragment loads) |
|---:|---|---:|---:|
| 2048 | FC1 | 132.005 ms | 108.484 ms |
| 2048 | QKV | 82.949 ms | 80.643 ms |
| 7995 | FC1 | 462.524 ms | 438.307 ms |
| 7995 | QKV | 350.695 ms | 335.149 ms |

Exact output on all variants; at 7995 rows, 401,157,120 BF16 words
across both projections. The all-projection route improves one 8MP
8-layer comparison but regresses at 4MP. Restrict lookahead to FC1
and QKV and keep the other two projections unchanged:

| Resolution | Current | Targeted lookahead | Reduction |
|---|---:|---:|---:|
| 1664x2432 | 5.358 s | 5.322 s | 0.67% |
| 3456x2304 | 16.300 s | 13.333 s | 18.20% |
| 3456x2304 repeat | 20.009 s | 18.457 s | 7.76% |

All eight-layer outputs word-for-word exact. Two observations per
route per sweep, changing H3/Anima/system GPU load. Peak memory in
these sweeps is process-wide, not per route; no extra device operand
buffer needed. Existing MLX Steel loader and metal-benchmarks clones
reviewed; no source copied or new dependency. Keep tuning-only until
longer matched workloads establish a reliable improvement.
Reproduce with ignored `q4_tiled_staging_real`,
`P_IMAGE_TEST_PAIR_PROJECTIONS=1 P_IMAGE_TEST_LOOKAHEAD=1` and
`P_IMAGE_TEST_PAIR_ROWS=7995 P_IMAGE_TEST_PAIR_FOCUS=1` for full rows;
`P_IMAGE_TEST_LOOKAHEAD_STACK=1 P_IMAGE_TEST_LOOKAHEAD_TARGETED=1`
for eight-layer symmetric comparison. Optional `P_IMAGE_TEST_TILED_4MP=1`.
For separate 50-layer runs, additionally set
`P_IMAGE_TEST_LOOKAHEAD_LAYERS=50` and `P_IMAGE_TEST_LOOKAHEAD_ROUTE=standard`
or `lookahead`. Compare fixed little-endian FNV-1a output hashes.

Full 50-layer first-timestep 8MP test completed with separate process
logs and lifetime memory peaks (one observation per route):

| Route | DiT time | Physical footprint | RSS |
|---|---:|---:|---:|
| Current | 69.758 s | 3.062 GiB | 2.231 GiB |
| FC1/QKV lookahead | 100.296 s | 3.058 GiB | 1.991 GiB |

Fixed output hash 66bd6a78b441b3da in both cases (not direct byte
comparison). H3 started at the end of the baseline and continued
through the candidate run. No controlled speed improvement or memory
saving claim. No VAE or eight-step generation. Read-only comparison
in CLI benchmarks and GUI, no selectable experimental preset. The
candidate allocates no additional device buffer, but doubles shared
operand staging from 4 to 8 KiB per workgroup and retains one 16-byte
operand per lane. Keep production unchanged.

## Barrier-free SIMD fragment projection

[Raw evidence](../assets/independent-metal-simd-fragments.json).
Both A and B use a lane-major physical layout: each K8 step is two
128-bit loads per SIMD lane (four half2 fragments per operand).
GEMM does not stage operands in threadgroup memory or synchronize
between K8 steps. FP32 accumulation order and BF16 stores are unchanged.
The CPU mode transposes a bounded 64-row stripe with NEON immediately
after G64 expansion, and the activation pack writes the new layout
directly. No extra full-size GPU weight or activation buffer; four CPU
workers need only a stripe each. The diagnostic GPU repack path uses
a reusable 308,281,344-byte weight buffer instead.

| Rows | Projection | Shared tiles | SIMD fragments | Reduction |
|---:|---|---:|---:|---:|
| 2048 | QKV | 62.189 ms | 49.783 ms | 19.95% |
| 2048 | FC1 | 82.600 ms | 66.317 ms | 19.71% |
| 7995 | QKV | 234.570 ms | 190.191 ms | 18.92% |
| 7995 | FC1 | 313.015 ms | 253.457 ms | 19.03% |

Six samples each; all output words exact. These are projection-only
timings after packing. At 7995 rows the additional diagnostic GPU
layout conversion was measured separately (warm activation ~0.7 ms,
weight ~1.5/1.9 ms; first-use allocation/page costs higher).
Actual 8MP eight-layer stack with all four projections and CPU prefetch:
shared tiles 8.762 s vs CPU fragments 7.521 s, 14.2% shorter, exact
42,981,120 output words, symmetric two observations each. GPU repack
comparison 8.789→7.590 s. Combined process peak footprint 3.297 GiB
(CPU route sweep), 4.623 GiB (GPU repack sweep); not a per-route peak
comparison. Existing MLX Steel `mma.h` reviewed, no new source imported.

Public CLI `--model q4 --profile fast --q4-preparation fragment` full
1664×2432 seed42 / 8 steps / all 400 DiT layers: 189.903 s, DiT 164.895 s,
VAE 23.192 s, physical footprint 2.381 GiB, RSS 4.966 GiB. All steps
20.57–20.72 s. SHA-256 matches earlier Q4 PNG and latent exactly.
Historical tiled best 228.108 s and recent 256.288 s used the same
input but separate sessions; 16.75% and 25.90% shorter observations,
not a controlled full-render ranking. No named competing generator
sampled at start. No 8MP full eight-step image timing claimed.

Actual 8MP / 50-layer first-timestep sequential comparison: shared
82.222 s, CPU fragment 71.118 s (13.5% shorter); all 42,981,120
BF16 words directly equal. Combined footprint 3.143 GiB, RSS 2.093
GiB. H3 started 11 s into baseline and ran throughout the candidate;
no fixed-load full-render claim. Promote CPU fragment preparation
(mode 5) to Speed based on reproducible isolated and 8-layer timing,
50-layer equality and full 4MP PNG/latent equality. The prior tiled
route remains Custom. Separate fragment refine end-to-end and full
8MP eight-step generation are not qualified in this milestone.
Reproduce projection sweeps with ignored `q4_tiled_staging_real`,
`P_IMAGE_TEST_PAIR_PROJECTIONS=1 P_IMAGE_TEST_FRAGMENT_PACK=1`,
`P_IMAGE_TEST_PAIR_ROWS=7995`. Stack comparison with
`P_IMAGE_TEST_FRAGMENT_STACK=1 P_IMAGE_TEST_FRAGMENT_CPU=1`, and
`P_IMAGE_TEST_FRAGMENT_LAYERS=50` for the two-run full-layer pair.

## Wider SIMD ownership for the fragment layout

[Raw evidence](../assets/independent-metal-fragment-reuse.json).
The current lane-major Speed kernel uses four 32x32 SIMD tiles in
one 64x64 output workgroup. Two new variants use two 64x32 or 32x64
SIMD tiles, reusing the other operand across twice as many MMA
fragments. No checkpoint or device buffer changes. Pointer-walk and
paired output-store controls were also measured. All output words
match the tiled reference exactly. Six GPU timings per projection:

| Rows | Projection | Current fragments | 64x32 | 32x64 |
|---:|---|---:|---:|---:|
| 2048 | QKV | 48.808 ms | 47.569 ms | 47.388 ms |
| 2048 | FC1 | 65.047 ms | 63.367 ms | 63.111 ms |
| 7995 | QKV | 385.496 ms | 370.184 ms | 369.720 ms |
| 7995 | FC1 | 360.994 ms | 381.110 ms | 367.461 ms |

The 2048-row timings are stable; the 7995-row sweep competes with
H3 and FC1 timing varies substantially. Real 4MP 8-layer comparison
with identical CPU fragment preparation, 3.453→3.369 s (2.4%),
22,423,296 output words exact. At 8MP, symmetric trial timings
31.367/18.315 s current, 19.938/20.368 s wider (42,981,120 words exact),
with H3 competing; do not claim a reliable improvement. Combined
stack footprints 3.438/3.463 GiB at 4MP/8MP; not route-specific.
Keep the qualified Speed kernel and README unchanged. Reproduce via
ignored `q4_tiled_staging_real`: projection sweep uses
`P_IMAGE_TEST_PAIR_PROJECTIONS=1 P_IMAGE_TEST_FRAGMENT_PACK=1 P_IMAGE_TEST_FRAGMENT_REUSE=1`
with `P_IMAGE_TEST_PAIR_ROWS=7995` (2048 and `P_IMAGE_TEST_TILED_4MP=1`
for shorter test); stack uses `P_IMAGE_TEST_FRAGMENT_REUSE_STACK=1`
with optional `P_IMAGE_TEST_TILED_4MP=1`. Existing Metal Benchmarks
reference inspected for SIMD matrix throughput and register pressure.

## VAE direct positional weight reads

[Raw evidence](../assets/independent-metal-vae-direct-read.json).
The decoder previously copied the entire VAE checkpoint from mmap
pages into per-layer Metal buffers. Read the same validated tensor
ranges directly into those buffers instead: Q/K/V interleave by
head and reverse gate/up halves without temporary weight buffers.
The exact same latent, 1664×2432, half8, batch4, overlap64, all 36
layers and 117 tiles, separate process per route:

| Weight loading | Decode | Peak footprint | Peak RSS |
|---|---:|---:|---:|
| Previous mapped | 50.139 s | 0.600 GiB | 4.663 GiB |
| Direct | 42.331 s | 0.598 GiB | 0.274 GiB |

PNG byte equality verified; SHA-256 identical. One observation each,
H3 concurrent at both starts, no controlled speed ranking. RSS drops
94.1%, but footprint is essentially unchanged: clean file pages
are no longer resident in the process, not 4.39 GiB of guaranteed
system RAM savings. Keep direct loading; no extra user option.
The CLI now reports cumulative lifetime memory peaks after condition,
denoise and decode under `memory_high_water_by_stage`, in addition
to the existing final counters. These are not independent phase peaks.

Full Compact 4MP, seed42, all 400 DiT layers, direct VAE:
300.739 s (DiT 272.422 s, decode 25.559 s), 1.708 GiB footprint,
0.808 GiB RSS. Previous 4.947 GiB RSS: 83.7% lower. Both reference
PNG and latent SHA-256 exact. Cumulative peaks after conditioning
0.953 GiB footprint / 0.637 GiB RSS, after DiT 1.708 / 0.808,
after VAE unchanged. H3 competed during part of the DiT run,
so the slower full time is not attributable to the direct loader.
Speed and Quality full runs were not repeated after this change;
keep their previous measured numbers with explicit provenance.

## Attention lane-major staging on current Speed

[Raw evidence](../assets/independent-metal-speed-attention-lanes.json).
Profile the actual 7995-token Q4 fragment route with phase-separated
command buffers. Current Speed median GPU time per phase (ms):
Attention 347.062, FC1 316.658, QKV 238.028, FC2 156.456,
out projection 78.633, other phases 19.312. Attention is the
largest single phase (~30%); projections collectively remain dominant.

Keep the original FP32 MMA, online softmax and 16-key reduction order.
Compare three lane-major staging strategies: pack each threadgroup
key tile; prepack once per block into dead QKV storage; read prepacked
K/V directly into SIMD registers without shared barriers. The last two
reuse QKV storage without a new device buffer. All outputs match
word-for-word; additional synthetic coverage exercises partial key
tiles and multiple batches/heads.

| Workload | Current Attention | Local lane8 | Global lane8 | Direct lane8 / lane4 |
|---|---:|---:|---:|---:|
| 8MP, local sweep | 1224.155 ms | 1367.378 ms | — | — |
| 8MP, global sweep | 1494.362 ms | — | 1282.069 ms | — |
| 4MP, direct sweep | 187.351 ms | — | 231.981 ms | 1804.261 / 1070.236 ms |

Timing includes packing where applicable; four phase observations per
route. H3 and/or Anima compete during the comparison sweeps, so the
8MP global improvement is not controlled. At 4MP the shared-global
route regresses, and direct loads substantially regress, consistent
with redundant K/V reads across query groups. Two-layer 4MP medians:
2.267 s current, 2.400 s global lane8, 5.443 s direct lane8,
4.005 s direct lane4. 22,423,296 BF16 words exact; 42,981,120
at 8MP. Process-wide footprint/RSS: 3.464/2.412 GiB profile,
3.142/2.153 local, 3.141/2.134 global, 2.572/2.156 direct4.
These are not independent per-route memory measurements. No full
image render or production change. Existing Metal Flash Attention
reference inspected, no source imported.

Reproduce with ignored `q4_tiled_staging_real` using
`P_IMAGE_TEST_LANE_ATTENTION=1 P_IMAGE_TEST_FRAGMENT_PHASE=1 P_IMAGE_TEST_FRAGMENT_LAYERS=2`;
add `P_IMAGE_TEST_GLOBAL_LANE=1` for global staging, or
`P_IMAGE_TEST_DIRECT_LANE=1 P_IMAGE_TEST_TILED_4MP=1` for direct loads.
The current Speed profile uses `P_IMAGE_TEST_FRAGMENT_REUSE_STACK=1`
instead of the lane flag. Keep existing presets and README unchanged.

## v0.1.0 release candidate QA

[Actual browser and onboarding checks](../assets/independent-metal-v01-qa.json):
Q4 Low Memory 256×256, eight steps, 53.624 s, 0.937 GiB footprint /
0.635 GiB RSS; GUI 2× refinement to 512×512, one step, 26.457 s,
0.968 GiB footprint / 0.635 GiB RSS. Generation, saved latent, gallery,
preset/custom settings, both model verification actions and cancellation
were exercised in the real browser. These are functional smoke tests, not
4MP/8MP performance comparisons. Both pinned publisher revisions resolved;
license/config file downloads succeeded; full fresh weight download was
not run. The 4MP Q4 Fast retry aborted with a Metal GPU hang while H3 and
Anima were active; no image or performance claim for this retry.

### Current 4MP Metal vs MLX

Same 1664×2432 prompt, seed 42, G64 Q4 DiT weights, eight steps, complete
prompt-to-PNG. Sequential rerun on 2026-12-07 (MLX then Metal), plus the
previous Metal quiet-start measurement. H3 started during Metal step 4;
no known competing renderer was sampled during MLX. Each backend produced
its previous PNG and latent byte-for-byte. Full-resolution SSIM
0.974609, PSNR 30.90 dB, latent cosine 0.997459 after
reordering the patch-major Metal latent into MLX layout.
[Raw measurements and load samples](../assets/independent-metal-v01-qa.json).

| Backend | Elapsed wall | Peak footprint | Peak RSS |
| --- | ---: | ---: | ---: |
| Rust/MLX Fast (rerun) | 237.70 s | 2.358 GiB | 1.138 GiB |
| Metal Q4 Fast (earlier quiet-start) | 191.24 s | 2.395 GiB | 2.065 GiB |
| Metal Q4 Fast (H3 overlap) | 352.52 s | 2.355 GiB | 2.065 GiB |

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

### 8MP Metal vs MLX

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

### Exact query-tile reuse and wider-N recheck

The existing [Metal FlashAttention clone](https://github.com/philipturner/metal-flash-attention/tree/8671cddc38f19a6eadb804dee6a3ca2954b8bf32)
was reviewed for register pressure and operand caching. The new research
kernel independently holds two 8-row query fragments per SIMD, reusing
K and V operands while retaining the original FP32 accumulation and
16-key softmax ordering. No extra device scratch. Both new variants
match all BF16 output words and padded-key/query, multi-head/batch tests.

| Workload | Baseline Attention / layer | Pair, 4 SIMD groups | Pair, 8 SIMD groups |
| --- | ---: | ---: | ---: |
| 4MP, 4171 tokens | 105.753 ms | 267.578 ms | 322.244 ms |
| 8MP, 7995 tokens | 300.577 ms | 929.309 ms | 926.154 ms |

Symmetric two-layer trials; medians of each trial's layer mean. Memory
varied between runs. Register pressure is a plausible explanation, not
a measured spill count. Do not select either pair variant.

Existing wider-N fragment GEMM was retested with 8MP eight-layer ABBA
trials and no known competing renderer sampled. Wall medians
7.51786 -> 7.36336 s (2.06% shorter); all 42,981,120 words exact.
Combined process peak footprint 3.851 GiB, RSS 2.757 GiB; not
route-specific. Full-timestep/render qualification remains open.
[Raw paired measurements](../assets/independent-metal-query-reuse.json).

### Fragment FC1/SwiGLU fusion and activation reuse

The existing MLX Steel MMA reference clone (`69b7d54`, `mma.h`) was
reviewed for register blocking. The independent fused fragment kernel
reads one activation tile and two distinct packed FC1 weight tiles,
accumulates gate/value separately in FP32 and retains both BF16 rounding
boundaries before the SiLU table and BF16 multiply. No new runtime
dependency. The fused output allows QKV and hidden to share one buffer
without allocating the full gate/value intermediate.

| Actual FC1 workload | Separate GPU median | Fused GPU median | Exact BF16 hidden words |
| --- | ---: | ---: | ---: |
| 2048-row subset | 127.989 ms | 122.251 ms | 29,360,128 |
| 7995 rows (8MP) | 331.207 ms | 342.670 ms | 114,616,320 |

Four samples each, symmetric order; H3 overlapped both sweeps. The
458,465,280-byte intermediate at 7995 rows is never written by the
fused kernel. This is not the same as the net allocation reduction:
QKV still needs its buffer. Sharing QKV with hidden removes 327.920 MiB
of allocated capacity. Independent two-layer processes measured
3.041 -> 2.723 GiB peak physical footprint (325.94 MiB less),
1.914 -> 1.914 GiB RSS, with H3 active. The forced split-row route
retains the baseline output hash.

A separate 8MP two-layer ABBA trial without other known renderers at
boundary samples compares 1.960174 -> 1.964597 s wall medians. Every
one of 42,981,120 BF16 output words matched. Combined process memory
is not route-specific. This is a memory-saving candidate rather than
a verified speed improvement; no production preset change.
[Raw evidence](../assets/independent-metal-fragment-gate.json).

The 4MP first timestep (all 50 layers) also matches all 22,423,296
BF16 words across baseline, wider-N and fused routes. Observed wall
seconds: fragment_gate_baseline: 27.454, fragment_wide_n: 59.174, fragment_gate_fused: 26.413.
H3 started during the baseline, so these timings do not rank speed.
Full PNG generation remains unqualified.

### Full 4MP fused fragment qualification

Same 1664×2432, seed42, Q4 Fast, 8 steps and 400 layers as the prior
CLI reference; test-only kernel selection. Both PNG and latent match
byte-for-byte. The initial test incorrectly applied fusion to the text
refiner; now guard on compact G64 Q4 fragment weights and high-resolution
DiT only. This does not change public runtime behavior.

| Route | External wall | DiT | VAE | Footprint | RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous CLI | 191.24 s | 165.04 s | 23.04 s | 2.395 GiB | 2.065 GiB |
| Fused test | 209.78 s | 169.11 s | 38.74 s | 2.202 GiB | 2.069 GiB |

Physical footprint fell 8.07%, but wall time rose
9.69%. Different sessions; test additionally compiles research
shaders, VAE timings varied, no known competing render sampled. Do not
attribute all wall change to fusion.

8MP FC1 projection recheck: separate vs original fused 255.678 vs
244.751 ms median (four trials, exact 114,616,320 words). A new row-split
variant halves the accumulators per SIMD lane by using eight groups,
but separate vs split-M was 362.200 vs 543.759 ms. The extra repeated
weight loads may explain the regression; no spill counter measured.
Both preserve the rounding boundaries. Existing metal-benchmarks and
ggml clones inspected. Split-M rejected; original fusion remains a
research candidate, full 8MP and wide-N qualification open.
[Evidence](../assets/independent-metal-fragment-gate.json).

### Wide-N full denoise and fragment tile scheduling

Fixed 4MP Q4 reference, 1664×2432, seed42, eight steps. Wide-N
completed all 400 DiT layers and produced the exact reference latent
SHA-256, even after interactivity retries. Anima workloads started
during step 2; VAE layer14/batch24 subsequently failed with Metal code1
(Impacting Interactivity). No PNG was produced. The elapsed-to-failure
value is not full-render throughput. Do not rank against the historical
191.24 s render. First step 20.231 s; later steps 28.454–56.686 s.
Recover the saved latent using the existing `decode` command with the
same VAE checkpoint and half8/batch4/overlap64 once GPU load permits.

Reviewed MLX Steel `gemm.h` and `transforms.h` tile mapping. New
fragment-layout stripe1/8/16 kernels retain 64×64 tiles and original
K8 FP32 accumulation; only workgroup traversal differs. Synthetic
1025×192, K128 GPU test matches every one of 196,800 BF16 words,
including final partial tiles/stripes, for all variants and wide-N.
For real 8MP throughput use the existing ignored
`q4_tiled_staging_real` with `P_IMAGE_TEST_PAIR_PROJECTIONS=1`,
`P_IMAGE_TEST_FRAGMENT_TARGETS=1`, `P_IMAGE_TEST_PAIR_ROWS=7995`.
This now compares all four actual projections against the direct
fragment baseline, six alternating trials per route. That sweep
was not performed because other renderers remained active.
[Evidence](../assets/independent-metal-fragment-scheduling.json).

### Qualified wide-N production fragment kernel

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
weight conversion or runtime dependency. Prior full-render timings
remain historical; new CLI full-render timing is not yet measured.
[Evidence](../assets/independent-metal-fragment-scheduling.json).

### Transactional VAE residual recovery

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

### Wide-N register pipeline

Actual Q4 8MP first-layer matrices, 7995 rows. Extend production
32x64 SIMD ownership with paired BF16 stores, sequential operand
pointers and explicit next-K8 register prefetch. MLX Steel `mma.h`
was reviewed; this is an independent scheduling experiment. All
196,800 words of the synthetic tail fixture match production.
Unsplit sweep interrupted by Metal code1 during QKV; all completed
comparisons matched. A test-only 2048-row slice size (64-row aligned,
last slice 1851 rows) allows full matrices to be measured in smaller
submissions, retaining existing packed operands and scales.

| Projection | Wide-N | Pair | Walk + pair | Prefetch + walk + pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| attn.qkv_proj | 356.095 | 360.977 | 368.783 | 386.104 |
| attn.out_proj | 100.190 | 80.424 | 86.925 | 87.730 |
| mlp.fc1 | 351.812 | 358.049 | 333.484 | 354.539 |
| mlp.fc2 | 364.913 | 355.778 | 356.775 | 398.976 |
| Sum of medians | 1173.010 | 1155.228 | 1145.967 | 1227.349 |

GPU milliseconds summed over four row slices, six samples per route.
All 96 measured full projection outputs are exact. Anima and another
P-Image process overlap at different times, so timings are not a
controlled speed ranking. Prefetch has no evidence of benefit; pair
and walk have possible targeted gains but are not promoted. No full
image timing or route-specific memory claim.
[Raw measurements](../assets/independent-metal-wide-pipeline.json).

### Public-source refactor regression (2026-12-08)

Build `afa2c2e`: block state, CPU packing, weight management, projection
dispatch, execution, research and regression tests are separated; shaders
unchanged. Production wide-N and transactional decoder. Fixed 4MP Q4
Fast, 1664×2432, seed42, 8 steps, all 400 layers. Request
217.23 s, external wall 217.42 s,
DiT 188.29 s, VAE 26.59 s,
peak footprint 2.373 GiB,
RSS 2.076 GiB. Exact reference PNG and latent
SHA-256. One run, memory free 73–81%, no other named renderer
sampled; not a matched-load performance comparison. Both normal and
tuning test suites, isolated source archive installation (cached
dependencies), Q4/BF16 model verification passed.
[QA evidence](../assets/independent-metal-v01-qa.json).

### Shader modularization and specialized Wide-N

At `a337446`, the projection and block shader source was split into
17 units; reconstructed source bytes match the previous build. Default
and tuning Clippy checks pass with warnings denied (dependency warning
remains). Fixed Q4 Low Memory 4MP full render: 258.70 s request, 259.03 s
wall, 233.20 s DiT, 23.05 s VAE; 1.709 GiB footprint, 0.811 GiB RSS.
All 400 layers and final PNG exact to the Q4 reference. Single run, not
a controlled speedup claim. [QA evidence](../assets/independent-metal-v01-qa.json).

The specialized Wide-N research kernel retains physical tile geometry,
K8 accumulation, scale and BF16 boundaries while removing generic GEMM
configuration from the kernel body. Actual 8MP, 7995 rows, 6 alternating
trials per route and projection, two sweeps. GPU milliseconds, medians:

| Projection | Sweep 1 current | Sweep 1 specialized | Sweep 2 current | Sweep 2 specialized |
| --- | ---: | ---: | ---: | ---: |
| attn.qkv_proj | 210.934 | 220.751 | 184.615 | 183.251 |
| attn.out_proj | 68.673 | 67.349 | 61.762 | 61.318 |
| mlp.fc1 | 261.041 | 265.599 | 280.541 | 312.048 |
| mlp.fc2 | 123.217 | 122.445 | 123.225 | 122.440 |
| Sum of medians | 663.865 | 676.144 | 650.143 | 679.057 |

All 96 projection results and the synthetic tail fixture match exactly.
The candidate was slower in both aggregate measurements, so production
is unchanged. No full candidate render; load was not fully controlled.
[Raw evidence](../assets/independent-metal-wide-specialized.json).

## Current Wide-N FC1 fusion and Attention staging

[Raw evidence](../assets/independent-metal-attention-gate.json). Actual
8MP, 7995 tokens. Six alternating GPU samples per Attention route,
all 57,308,160 BF16 output words exact. Reuse one FP32 K/V tile:
302.533 → 315.916 ms (8 groups) / 368.526 ms (4 groups). Halves
K/V shared storage from 17,408 to 8,704 bytes but adds two barriers
per 16-key tile. More query groups: 302.268 ms (8), 387.038 ms (12),
300.631 ms (16). No reproducible gain; retain current Attention.

FC1/SwiGLU against current Wide-N: 265.461 → 262.803 ms, four
paired samples each, all 114,616,320 hidden words exact. Eight
actual layers: 7.936 → 7.944 s paired medians, exact output. Full
4MP fused + Wide-N test: 256.065 s request, 400 layers, exact PNG
and latent; variable host load. Native production automatic selection
8MP/8-layer separate processes: 7.947 → 7.909 s, footprint
2.972 → 2.657 GiB, output hash equal. Nominal activation capacity
reduction 327.92 MiB. Promote exact memory reduction only; no
material throughput gain claimed. Full 8MP candidate render remains
untested. Other configurations unchanged.

## Guarded Q4 middle reuse and solver-target screening

[Evidence](../assets/independent-metal-q4-reuse.json). Actual 1664×2432
G64 Q4 seed42, native fused Wide-N path, same half8 batch4 VAE.
At step2, preserve ten leading and ten trailing blocks. Head sampled
relative L2 0.154925; threshold 0.15 rejects, reference PNG/latent
exact. Threshold 0.20 accepts; 370 rather than 400 layers. The
accepted step takes 9.227 s vs 22.630 s median of other full steps
in that render. Omitting sigma 0.984753 merges the first two Euler
intervals, evaluating 350 layers, no extra snapshots.

| Route | Request s | DiT s | Footprint GiB | RSS GiB | Full SSIM | Face SSIM | Bouquet/hands SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Guard rejected | 239.34 | 211.68 | 2.280 | 2.154 | 1.000 | 1.000 | 1.000 |
| Guard accepted | 196.37 | 167.64 | 2.281 | 2.156 | 0.867 | 0.915 | 0.776 |
| Omit step2 | 201.82 | 170.18 | 2.187 | 1.904 | 0.834 | 0.834 | 0.645 |

Variable host load and compilation; not a controlled speed ranking.
Both candidates preserve a coherent subject and composition in preview
but change details and hands. Reference fidelity is not aesthetic
quality. Keep approximations test-only. Guard is not an error bound.

Inspect Cache-DiT ba3576d and clone AutoTarget e91a428
([paper](https://arxiv.org/abs/2610.03577)); no code imported. The
exact 8-step real solver probe reconstructs effective velocity from
FP32 latent differences, confirms byte-identical final latent, then
scores local error of three reuse representations without extra DiT
evaluations. Velocity hold relative next-video-latent error:

| Reused step | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Error % | 2.008 | 1.084 | 0.888 | 1.198 | 1.652 | 7.860 |

At step2, update hold is slightly lower (1.849%); at step4 velocity
hold is the lowest of all measured image candidates. Audio has its
own errors in raw evidence. Local errors are screening metrics, not
rollout or decoded-image measurements. Next: validate step4 omission
and held-out prompts, not repeat blind parameter sweeps.

## Tile-local Q4 fragment weight preparation

[Evidence](../assets/independent-metal-tile-pack.json). CPU-only first-block
paired conversion; eight samples per route, first pair excluded for cold
reads. Sum of warm medians 84.028 → 67.782 ms (-19.3%). The largest
per-projection temporary stripe shrinks from 1,835,008 to 8,192 bytes.
The new mode5 loop emits each complete 64×64 tile into cache-local scratch
and transposes into the same lane layout. Positional reads of all 50
blocks confirm 19,267,584,000 exact half words and 47,600 exact scales.
No GPU timing or full-render speedup claim; production render retest pending.

Schedule probe ranks the single step4 and non-adjacent pair 3+5 from
prior local velocity-hold errors. TORS reference d0b4fc9 inspected; its
dense-trajectory geometry estimator is not directly reused. A queued
step4 render was cancelled before execution due occupied GPU.

## Speed-first residency and VAE batching

[Evidence](../assets/independent-metal-residency-batch.json). Current Q4
fragment + tile-local packing, 1664×2432 seed42, eight steps, 400 layers.
Sequential 16-block resident then streamed: request 244.930 / 198.713 s,
DiT 217.754 / 171.622 s, footprint 13.660 / 2.203 GiB. Both exact PNG
and latent; resident run had pressure event, no exclusive GPU guarantee.
Do not promote residency on M1 Max. New explicit 0..50 budget check
uses current and recommended Metal allocations. Actual all-cached
8-layer two-pass output (43,427,328 BF16 words) exact; full 50 rejected
before cache allocation on this device. Larger-device full 50 untested.

Same-latent 4MP VAE batch 8/16/32/4 sweep: 23.367/22.983/22.596/24.720 s,
footprint 0.727/0.958/1.414/0.619 GiB; every PNG exact. One sample per
setting; larger batches stay explicit due interactivity tradeoffs.

Calibrated step3+5 omission: 6 model calls, 300 layers, 161.048 s
request / 132.631 s DiT / 26.808 s VAE; 2.208 GiB footprint. Full
SSIM 0.923896, face 0.847527, bouquet/hands 0.853490, latent relative
L2 0.158545. Visually coherent subject and lighting; changed blossoms,
fingers, ribbons and lace. Different run/harness from exact CLI, no
controlled repeat. Better candidate than the prior step2 omission
for this input, not yet a public preset.

## Online sparse PV screening

[Evidence](../assets/independent-metal-sparse-pv.json). Real 7995-token
8MP first-layer input, four alternating samples per threshold. Independently
implemented online softmax block omission after reviewing SpargeAttn
AE5B629 ([paper](https://proceedings.mlr.press/v267/zhang25ch.html)).
All eight rows in a SIMD group must pass the log2 maximum-gap threshold.
The omitted contribution is not included in the running denominator.
This is approximate; no QK computation is removed.

| Threshold | Dropped tiles | Relative L2 | Median GPU ms |
|---|---:|---:|---:|
| Baseline | 0% | 0 | 454.744 |
| 8 | 7.517% | 0.046189 | 445.463 |
| 12 | 1.517% | 0.000289 | 462.625 |
| 16 | 0.242% | 0.000026 | 461.192 |

Variable load; no controlled speed improvement. Too few skipped tiles
at useful fidelity. Counts include padded query groups. Rejected code
can be reproduced at commit `dcfe607`, using
`P_IMAGE_TEST_ATTENTION_DROP=1` with the real Q4 attention diagnostic.
Remove the experimental template parameter and dispatch from current
source; existing production arithmetic stays unchanged.

## Held-out 8MP six-step schedule

[Evidence](../assets/independent-metal-sparse-pv.json), section
`heldout_six_step`. Same original 3456×2304 Q4 observatory prompt
and seed173; 300 layers, 344.532 s request, 299.351 s DiT, 42.772 s
VAE, 2.813 GiB footprint, 1.936 GiB RSS. Historical reference
478.224 s differs in revision, VAE batch and load. SSIM 0.795340,
latent cosine 0.941956 / relative L2 0.340278. Face 0.732689,
armillary 0.481349, foreground 0.626685, mountains 0.899013.
Coherent scene with center column absent and changes to instrument
and floor. Retain test-only; calibrate independently by input.
First run ended during step4, no final output or underlying cause
confirmed; retry finished.

## Grouped QKV normalization and rotary reuse

[Evidence](../assets/independent-metal-qkv-rope.json). Real Q4 first
block, 7995 tokens. Four independent SIMD groups per threadgroup,
aligned ushort4 loads/stores and a lane shuffle of the already-rounded
rotary partner. Same FP32 RMS accumulation and BF16 boundaries.
Six alternating trials per route, actual GPU median 9.648 -> 2.531 ms,
command wall median 10.327 -> 3.296 ms. All 171,924,480 Q/K/V words
exact in each comparison. Q4 interleaved and publisher BF16 contiguous
layouts also match the scalar kernel on 1/3/4/9/17-token fixtures.
No extra GPU buffer. The initial sweep measured command wall time
(not GPU timestamps); the final sweep separates both. Group-only and
eight-group variants are not retained. Production uses four groups;
scalar and half-QK research entry points remain feature gated.
Reviewed MLX RoPE at 69b7d54 and Apple's threadgroup guidance.
No full-render speedup is inferred from kernel timings.

The promoted normal Q4 Fast CLI completed 1664×2432 seed42 at
209.849 s request / 210.02 s wall, 181.640 s DiT, 26.069 s VAE,
2.209 GiB footprint / 2.069 GiB RSS. All 400 layers, byte-identical
PNG and latent to the retained reference. One run, separate load
from prior 198.71 s run; no end-to-end speed improvement established.
57 default / 58 tuning / 3 comparator tests passed.
