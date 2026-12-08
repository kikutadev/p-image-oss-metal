# P-Image-OSS Metal roadmap

## Goal and constraints

A native Rust/Metal engine for high-resolution P-Image-OSS inference,
with practical speed, explicit memory ownership, reproducible numerical
quality and a source tree that outside contributors can maintain.
The Metal repository is authoritative; the Rust/MLX engine is a
read-only comparison/reference. Reuse compatible installed weights.
Use an unmodified external P-Image-OSS implementation as the primary release baseline, including official Diffusers or ComfyUI if no equivalent external MLX implementation is available. Retain our optimized Rust/MLX as a secondary comparison. Preserve the small CLI/UI preset catalog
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
- Final release: select a stable commit,
  install from its Git archive, run both test/Clippy configurations,
  verify the remaining full renders and real UI workflow on that commit,
  repeat history/payload audit, then tag and publish only on approval.

## Comparative release benchmark

- Primary baseline: the original external implementation before any of
  our optimizations. Verify exact model variant/checkpoint, prompt handling,
  precision, resolution and step count before measuring. Prefer an independent
  upstream MLX port if compatible; otherwise test the official publisher
  Diffusers/MPS or ComfyUI path. Record an inability to run on the same
  Mac as such, not a measured memory value or speed ratio. Publisher CUDA
  figures are separate external reference data, not comparable Mac results.
- Our Rust/MLX Fast and the historical 12 GiB resident profile are both
  internally optimized implementations; neither is an original baseline.
  The existing three-way run is supplemental, not release-baseline evidence.
  Do not present MLX Fast simply as stock MLX in public charts.

- Compare three original-BF16 3456×2304, eight-step, seed 173 renders
  using the existing observatory prompt and checkpoint: Rust/MLX with
  historical 12 GiB partial residency, Rust/MLX Fast streamed, and Rust/Metal BF16.
  The resident configuration is a historical memory-heavy profile, not
  an unoptimized upstream implementation.
- Record external wall time, peak physical footprint and peak RSS from
  the same macOS time tool, process exit, input/checkpoint identity,
  pressure/load samples, image and latent similarity. Repeat under
  comparable load before claiming a stable speed ratio. Do not compare
  MLX allocator peaks with physical footprint. Keep failures as failures.
- Reproduction: `scripts/compare-bf16.sh`. Until all three full renders
  finish, use the existing paired Q4 benchmarks in the README and keep
  the standalone BF16 result in the benchmark document.

## Current qualification and pending work

- Native SDK binding, modular shader/runtime/CLI/UI, and independent Q4
  conversion qualified. The legacy `metal` and `block` dependencies
  are gone. Fresh source archive installation and both 200-projection
  model checks passed at earlier revisions. See [QA evidence](assets/independent-metal-v01-qa.json)
  and [binding decision](docs/adr/0001-native-metal-bindings.md).
- Prior full Metal Q4 Fast / Q4 Low Memory 4MP and Q4 Fast 8MP
  PNG/latent match their reference. Current exact QKV/RoPE change
  also passes full 4MP CLI: 209.85 s, 2.209 GiB footprint, 2.069 GiB RSS,
  all 400 layers, byte-identical PNG and latent. No controlled speedup. Historical MLX/Metal
  comparisons and revision-specific timings are in [benchmarks](docs/benchmarks.md).
- Earlier GUI model verification, generation, cancellation, gallery,
  benchmark selection and saved-latent refinement passed. Repeat final
  release checks on the selected stable commit; no fresh full model
  download performed. Remaining full BF16 and final release audit
  are not waived.
- Transactional VAE and latent I/O preserve committed outputs;
  injected VAE replay matches all pixels. Actual driver-abort recovery
  remains unverified. See [VAE evidence](assets/independent-metal-vae-recovery.json).
- Exact production DiT: Wide-N fragment projections, tile-local NEON
  weight preparation, FC1/SwiGLU fusion and now grouped QKV/RoPE.
  The latter gives 9.648 -> 2.531 ms GPU median on 7995-token real
  Q4 input; all 171,924,480 words exact. No extra GPU buffers.
  [QKV evidence](assets/independent-metal-qkv-rope.json).
- Keep zero-residency and VAE batch4 defaults on M1 Max.
  More prepared weights worsened measured time; explicit larger-device
  residency and larger VAE batches remain available.
  [Tradeoff evidence](assets/independent-metal-residency-batch.json).
- Approximate six-step schedule remains test-only: 4MP SSIM 0.924,
  held-out 8MP SSIM 0.795. Fixed skip locations do not generalize.
  Sparse PV gave no established throughput gain and was removed.
  [Held-out evidence](assets/independent-metal-sparse-pv.json).

## Current experiment: split gate/value SIMD ownership

Research-only FC1 kernels separate gate and value accumulation across
four or eight SIMD groups with an 8 KiB shared rounded gate tile.
The eight-group geometry halves nominal FP32 accumulator elements
per lane (64 to 32); it duplicates activation reads and adds one
threadgroup barrier. Metal syntax, coordinate coverage (4096 positions
exactly once per branch), and both Clippy configurations pass.
Real 7995-token paired qualification could not start: GPU lease busy
during the independent BF16 release comparison (exit 75).
No GPU timing or bitwise output claim. Next run
`q4_gate_exchange_real` under comparable load, including partial
row cases; reject if not faster or exact. Production is unchanged.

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
