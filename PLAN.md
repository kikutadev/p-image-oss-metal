# P-Image-OSS Metal roadmap

## Goal and constraints

A native Rust/Metal engine for high-resolution P-Image-OSS inference,
with practical speed, explicit memory ownership, reproducible numerical
quality and a source tree that outside contributors can maintain.
The Metal repository is authoritative; the Rust/MLX engine is a
read-only comparison/reference. Reuse compatible installed weights.
Compare only MLX, not Python. Preserve the small CLI/UI preset catalog
and all supported custom controls. Distinguish exact optimizations from
quality-changing experiments. Do not claim speedups from unmatched loads.

First release: source-only MIT code, separate publisher model terms,
no bundled weights or generated artwork. Stay on main, keep visibility
private until explicit publication approval. Further performance work
continues after release; arbitrary speed targets do not block it.

## Release gates

1. **Source quality and architecture.** Separate production execution,
   weight preparation and research; keep shader and runtime contracts
   understandable. No unpublished environment data in distributable
   source. Build/test normal and tuning configurations, document how to
   reproduce numerical and actual-weight tests. See
   [developer guide](docs/DEVELOPMENT.md).
2. **Current-build qualification.** Fresh source install, status/verify,
   fixed 4MP BF16/Q4 Fast/Q4 Low Memory and 8MP BF16/Q4 Fast full renders,
   saved-latent refinement. Compare reference PNG/latent and inspect
   images, record time, footprint, RSS and resolution. Historical results
   must be labeled, not presented as current timings. Run sequentially
   under comparable load where possible.
3. **Onboarding and GUI.** Pinned downloads, Q4 conversion, recovery and
   error messages; real loopback UI setup/verify, generation, cancellation,
   gallery and refine. Shared settings and measured configuration data.
   Refresh README assets when actual results change. Do not duplicate
   large existing weights solely to repeat an already completed check.
4. **Release audit.** Check reachable history and tracked source for
   credentials, personal paths, unwanted local artifacts and model
   payloads. Keep retained source notices. Clean disposable outputs,
   preserve reproducible evidence. Prepare v0.1.0 tag/release notes;
   publish only on approval.

## Release review (2026-12-08)

- Private source repository confirmed. At `af4152b`, scanned 120 reachable
  commits and 591 unique blobs: no common credential/key patterns, personal
  Mac paths, model payload extensions, or blobs exceeding 1 MiB.
  This is a pattern scan, not a comprehensive secret audit.
- Existing Git author/committer metadata uses a Gmail address. Decide
  whether to retain it publicly or replace it before changing visibility;
  do not rewrite active shared history without agreement.
- Source-only v0.1.0: Rust/Metal CLI and loopback UI, BF16 and G64 Q4,
  model setup/verification, gallery and saved-latent refinement.
  README benchmark figures refer to recorded revisions, not the current
  experimental cache implementation. Retain model/source notices.
- Final release: finish active residency work, select a stable commit,
  install from its Git archive, run both test/Clippy configurations,
  verify the remaining full renders and real UI workflow on that commit,
  repeat history/payload audit, then tag and publish only on approval.

## Current qualification and pending work

- Earlier fresh source install, both model checks, local UI generation,
  cancellation, gallery and 2x refinement passed. Pinned download
  manifests and small files verified; fresh full network download not
  performed. [Evidence](assets/independent-metal-v01-qa.json).
- Independent Q4 conversion: all 947 tensors exact to the prior reference,
  167.98 seconds. [Evidence](assets/independent-metal-q4-conversion.json).
- Historical Q4 4MP full run 190.81 s / 2.395 GiB footprint / 2.065 GiB RSS;
  sequential comparison varies with system load. Historical 8MP same-Q4
  pair MLX 516.82 s, Metal 478.27 s, SSIM 0.858590; both coherent but
  composition differs. Same-latent VAE SSIM 0.999924. Do not attribute
  fidelity differences to resolution alone. [Evidence](assets/independent-metal-v01-qa.json).
- Wide-N production: exact full 4MP PNG and latent, about 3% less GPU
  projection time in isolated 8MP matrix tests. Full CLI run with
  fluctuating load 288.60 s, not a speedup claim.
  [Evidence](assets/independent-metal-fragment-scheduling.json).
- Transactional VAE: out-of-place tentative residual, commit on success;
  bounded split retry. Real 4MP software fault injection exact; actual
  driver interruption recovery remains unverified.
  [Evidence](assets/independent-metal-vae-recovery.json).
- Latest register-pipeline experiments (pair/write, walk, prefetch):
  exact, but no controlled speed improvement. Retain Wide-N.
  [Evidence](assets/independent-metal-wide-pipeline.json).
- Current refactor: separate CPU packing, weight/cache management,
  projection dispatch, block execution, research and regression tests.
  Named phases and common retry classification. No shader arithmetic
  or public option changes. Fresh source archive install with cached
  dependencies and both 200-projection model checks passed. Latest
  4MP Q4 Fast full render: 217.23 s request, 2.373 GiB footprint,
  2.076 GiB RSS; byte-identical PNG and latent. Default 46 and tuning
  49 tests, image comparator 3 tests passed. No matched-load speed claim.
  See [QA evidence](assets/independent-metal-v01-qa.json).
- Remaining: latest full BF16/Q4 Low Memory and 8MP Q4/BF16 checks,
  current GUI/refinement QA, release audit. No Python or new model copy.

## Current source qualification

Metal shader sources separated into focused modules with byte-identical
assembly at `a337446`. First-party Clippy checks pass with warnings denied
in default and tuning builds. Fresh source archive install and Q4 model
verification passed. Latest Q4 Low Memory 4MP: 258.70 s request,
1.709 GiB footprint, 0.811 GiB RSS, exact PNG and latent. Prior full Q4
Fast remains qualified at the preceding source refactor. See
[QA evidence](assets/independent-metal-v01-qa.json).
Specialized Wide-N kernel is research-only: all 96 actual 8MP projection
trials exact, but total GPU medians were 1.85% and 4.45% longer in two
sweeps. Retain production route. [Evidence](assets/independent-metal-wide-specialized.json).
Next prioritize architectural memory-traffic reduction and latest full
8MP/BF16 qualification, not more minor register variants. The legacy `block` dependency and its future-compatibility warning have been removed.

## Metal binding qualification

The renderer now uses a narrow SDK binding (`native_metal/api.rs`)
through the existing `objc` runtime crate. Removed `metal` and `block`
plus seven other now-unused packages; no new dependencies. No shader
changes. Both strict Clippy configurations and default/tuning tests pass
(48/51 tests); 3 image comparator tests passed. Actual 4MP 50-layer
DiT output hash matches the previous reference; VAE fault-injection
recovery also matches all 4,046,848 reference pixels. Full eight-step
4MP Q4 Fast on this binding also passes (see below). See the
[binding decision](docs/adr/0001-native-metal-bindings.md).

## Public repository qualification

CLI dispatch, render commands and diagnostics are separated. Removed unused
reference capture without changing gallery import or latent refinement.
Public benchmark guide summarizes current and prior measured configurations;
research history and raw evidence remain available. Contributor guide added.
Latest Q4 Fast 4MP on the native SDK binding: 199.47 s request, 199.83 s wall,
2.372 GiB footprint, 2.076 GiB RSS, exact PNG and latent. Default 47 and
tuning 50 tests plus 3 comparator tests passed. Fresh source archive install
and both 200-projection checks passed. No current personal path or common
credential pattern found in reachable history; scan is not exhaustive.
Remaining at that revision: current 8MP/BF16 and Q4 Low Memory generation, GUI/refinement,
and final release approval. [QA](assets/independent-metal-v01-qa.json).

## Metal-only UI and 8MP qualification

Removed unreachable alternate-engine UI paths and unsupported G128 model
variant; retained explicit invalid-request rejection and native custom settings.
HTTP integration test runs the actual loopback server without model weights.
Default 48 / tuning 51 tests, 3 image-comparator tests, strict Clippy pass.
Actual browser: benchmark table, presets, custom options, import, and one-step
refinement of a saved 8MP latent to matching-aspect 384×256 passed.
Latest full 8MP Q4 Fast on native SDK binding: 471.57 s request, 471.88 s wall,
3.153 GiB footprint, 2.169 GiB RSS, exact earlier Metal PNG and latent.
Separate session; no new speedup claim. Remaining full current BF16 / Q4 Low
Memory, current GUI generation/cancellation, and final release approval.
[Evidence](assets/independent-metal-v01-qa.json).

## Latent I/O and low-memory qualification

Bounded finite FP32 reads, complete-file no-clobber publication and direct
patch-native bilinear resize implemented. Nine synthetic geometry cases
bit-exact to prior arithmetic; actual 4MP → 16MP latent matches all
1,517,568 independent reference values. 4MP → 16MP work buffers 13.03 →
5.91 MiB, CPU paired medians 5.94 → 4.58 ms. Current Q4 Low Memory full
4MP: 390.56 s request, 390.89 s wall, 1.711 GiB footprint, 0.815 GiB
RSS, exact reference PNG/latent, concurrent workloads; no speedup claim.
51 default / 54 tuning / 3 comparator tests pass, strict Clippy clean.
Remaining: current full BF16, GUI generation/cancellation, release approval.
[QA evidence](assets/independent-metal-v01-qa.json).

## Exact FC1 fusion and Attention experiments

M1 Max G64 Q4 Fast compact fragment execution now fuses FC1/SwiGLU.
Actual 8MP FC1 GPU medians 265.461 → 262.803 ms; paired 8-layer
times neutral (7.936 → 7.944 s). Full 4MP candidate all 400 layers,
PNG and latent exact. Automatic production selection on actual 8MP
8-layer test matched reference hash; separate-process footprint
2.972 → 2.657 GiB, nominal activation reduction 327.92 MiB.
Single runs, no material speedup established. Serial K/V shared
storage reuse and 12/16-group Attention are exact but not faster.
Keep Attention experiments diagnostic-only. Full 8MP prompt-to-PNG
qualification remains. [Evidence](assets/independent-metal-attention-gate.json).

## Early-step Q4 reduction and solver calibration

Real 4MP, seed42: guarded middle-30-block reuse at step2, threshold
0.15 rejects (head L2 0.154925), all 400 layers and reference PNG/latent
exact. Threshold 0.20 accepts, 370 layers, step2 9.227 s vs median
22.630 s other full steps, final SSIM 0.8673. Omitting step2 by merging
the first two Euler intervals: 350 layers, SSIM 0.8336. Both previews
coherent, but material same-seed detail changes; no multi-prompt
aesthetic qualification or matched-load full speedup. Keep test-only.
Exact 8-step solver trace: final latent byte-identical. Local video
next-latent error for velocity hold at steps 2/3/4/5/6/7:
2.008/1.084/0.888/1.198/1.652/7.860%. Prior velocity extrapolation
worse in this case. Step4 is the next screening candidate; local
error is not final-image fidelity. [Evidence](assets/independent-metal-q4-reuse.json).

## Tile-local Q4 weight preparation

Mode5 now expands/transposes one 64×64 tile at a time instead of
allocating a full 64-row scratch. Same scale and every prepared word.
Real first-block single-worker paired warm median sum 84.03 → 67.78 ms,
19.3% less conversion time; largest scratch 1.75 MiB → 8 KiB.
All 50 layers / 200 matrices / 19,267,584,000 words / 47,600 scales
exact using positional checkpoint reads. No full-render speed claim.
[Evidence](assets/independent-metal-tile-pack.json).

## Calibrated Q4 schedules

Test-only shortened schedules support at most two sorted non-adjacent
interior omissions. Existing real trace ranks step4 first (0.888% local
error) and step3+5 first among pairs (2.282% summed local error).
The step4 4MP render was queued but cancelled before execution because
other inference occupied the GPU; no fresh image result. Normal presets
unchanged. [Evidence](assets/independent-metal-q4-reuse.json).

## Residency, VAE batching and calibrated six-step render

Current native Q4 4MP full CLI with tile-local packing: resident 16
244.93 s / 13.66 GiB footprint versus resident 0 198.71 s / 2.20 GiB.
Both exact PNG and latent, one sequential observation per route; resident
16 had memory pressure. Keep streaming default. Custom 0..50 is now
device-budget checked, with real 8-layer all-cached exact execution
and oversized 50-block request rejected on M1 Max. Full 50-layer
execution on a larger device remains unqualified.

Same-latent VAE batch 4/8/16/32: 24.72/23.37/22.98/22.60 s,
0.62/0.73/0.96/1.41 GiB footprint; all PNG exact. Keep batch4 default
for interactivity; larger batches remain explicit.

Calibrated omit3+5 six-step real 4MP: 300 layers, 161.05 s request,
2.21 GiB footprint, SSIM 0.923896, latent relative L2 0.158545.
Coherent preview with local detail changes. Single prompt; preserve
exact presets and qualify independent inputs before exposing approximation.
57 default / 58 tuning / 3 comparator tests; Clippy clean.
[Evidence](assets/independent-metal-residency-batch.json).

## Held-out six-step and sparse-PV screening

Real 8MP independent seed173, omit3+5: 300 layers, 344.532 s
request / 299.351 s DiT / 42.772 s VAE (batch8), 2.813 GiB footprint.
Historical 8-step reference 478.224 s; different revision, VAE
batch and host load, not a matched speed comparison. SSIM 0.79534,
latent relative L2 0.34028; coherent subject but composition and
instrument details change. Fixed omissions remain test-only.
Initial attempt interrupted during step4 without a final image;
retry completed. Runtime failed status, underlying cause unknown.

Real 8MP first-layer sparse PV thresholds: 0.24–7.52% skipped
tiles; 0.0026–4.62% relative output error; no established GPU gain.
Rejected code retained at dcfe607 and removed from active source.
DiT diagnostics separated into render/attention/projection/residency
modules. No production shader or preset changes. 57 default / 58
tuning / 3 comparator tests passed.
[Evidence](assets/independent-metal-sparse-pv.json).

## Current experiment: QKV normalization / RoPE scheduling

Retain all precision and solver steps. Compare the current one-SIMD
workgroup with grouped independent token rows and register reuse of
rotary partners on the real 7995-token Q4 activation. Compare all
Q/K/V words, GPU time, and both model layout conventions before
promotion. Avoid changing the exact schedule or other kernels.

## Next performance work

Prioritize major DiT work reduction over further minor tile/store sweeps.
Use the exact trajectory probe to screen Q4 skip schedules; fixed
3+5 was materially less faithful at 8MP. Validate
step4 omission and per-input calibrated schedules on independent prompts/resolutions
with final PNG/latent and face/detail metrics, then compare matched-load
full timings before considering an experimental user setting. Do not
silently approximate the exact presets. Retain
experimental fusion only when exact and measure full render before
promoting. Improve upstream MLX fidelity via conditioning/noise/DiT
stage comparisons. Larger images, refinement and model-specific
customization follow the proven high-resolution throughput work.

The history of individual experiments is retained in Git and
[benchmark evidence](docs/benchmarks.md), with raw data under `assets/`.
The README, preset JSON and actual implementation describe current
behavior. Update only the relevant current gate and next action here.
