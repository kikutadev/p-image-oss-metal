# P-Image-OSS Metal roadmap

## Goal and constraints

A native Rust/Metal engine for high-resolution P-Image-OSS inference,
with practical speed, explicit memory ownership, reproducible numerical
quality and a source tree that outside contributors can maintain.
The Metal repository is authoritative; the Rust/MLX engine is a
read-only comparison/reference. Reuse compatible installed weights.
Compare MLX only: an unmodified external MLX implementation is the primary baseline; our optimized Rust/MLX is secondary. Preserve the small CLI/UI preset catalog
and all supported custom controls. Distinguish exact optimizations from
quality-changing experiments. Do not claim speedups from unmatched loads.

First release: source-only MIT code, separate publisher model terms,
no bundled weights or generated artwork. Stay on main, keep visibility
private until explicit publication approval (received 2026-12-09). Further performance work
continues after release; arbitrary speed targets do not block it.

## ComfyUI integration and model recovery

Reuse the existing G64 Q4 checkpoint, restore only missing pinned shared components, and make setup avoid downloading BF16 if the Q4 checkpoint already exists. Add an independent ComfyUI generator using the native eight-step pipeline, standard IMAGE output, bounded batch, explicit cancellation and model validation. Reuse the existing rendering path without inventing a second sampler; native MODEL/KSampler and LoRA require separate model-specific implementation and qualification. Evaluate actual output privately with the prompt library and Stock.

Completed: restored pinned shared components and repaired the local Q4 links without downloading the BF16 DiT; 200 projections verify. Split setup decisions and corrected HF CLI glob arguments. Added public preset-validated generate-batch, native ComfyUI IMAGE node, workflow examples, cancellation/progress, and real server test (768×1024, two Q4 Fast images, eight steps, 175.85 s graph time). Added CPU LoRA preflight: Seedreamstyle H3 6K mapped 200 targets; publisher adapter mapped 208, rank 128/384. Q4 QKV row permutation and refiner weights must be handled before runtime application. No new performance claim. Standard MODEL/KSampler and actual LoRA application remain pending. New generated artwork stays private.

Next acceptance: active native LoRA in the shared renderer, validated against actual rank-16 community and rank-128/384 publisher files. Fold into the streamed BF16 projection buffers with FP32 accumulation, preserve the original Q4 row permutation and avoid a second quantization or full checkpoint copy. Keep zero strength on the original path, support ordered stacks and reject unsupported targets. Use a bounded ComfyUI adapter input and CLI batch flags, then compare zero/active output at identical seed and inspect private artwork. No standard MODEL/KSampler claim until its separate contract is implemented.

Implemented streamed LoRA folding with shared alias validation, generic mapped tensor files, ordered FP32 GEMM and Q4 QKV row mapping; CLI generate/refine/batch and custom ComfyUI stack input use the same adapter list. Actual CPU checks on G64 base rows and real adapters: 600 + 624 independent FP64 scalar comparisons, all BF16 exact. ComfyUI 0.37.0 registered the new loader, compatible socket and adapter choices. Rank-16 fold stripe probe (4096×5376 slice, synthetic constant base and actual factors, one timing each): 64/256/512/1024 rows = 31.653/26.783/34.984/33.872 ms, all BF16 exact; retain 64-row bounded scratch until repeatable end-to-end evidence. Real active Seedreamstyle 0.65 ComfyUI graph succeeded (Q4 Fast, 768×1024, seed 73428, eight steps, 361.50 s, pre-NEON). Private same-seed comparison inspected and recorded; no artwork publication. Exact NEON fold conversion: three paired CPU repeats with actual factors and synthetic base, rank 16 median 28.868 → 11.084 ms, rank 128 33.116 → 15.651 ms; each 22,020,096 BF16 words exact. All 1,224 independent scalar samples still exact. 66 regular Rust tests and four explicit real-adapter tests passed; both Clippy configurations clean. Next: matched end-to-end optimized, zero-strength, multi-adapter and publisher image checks; standard MODEL/KSampler remains separate. Do not publish unliked output.

## Native MODEL sampling

Expose the same joint image/audio single-step x0 prediction through a bounded persistent subprocess. Use standard ComfyUI KSampler (Euler/simple, native eight sigma levels), native prompt conditioning, a joint single-frame latent, and native VAE decode. Preserve both streams; do not silently discard or regenerate audio on every call. Compare native one-step output against the worker with identical inputs, qualify real KSampler graph, zero/active LoRA, and keep original Generate intact. Other samplers, masking, arbitrary weight patches and video remain outside this qualification.

Implemented the experimental joint x0 predictor, native conditioning/decode, standard MODEL/KSampler and ordinary LoRA patch conversion. Real ComfyUI CPU integration with a fake predictor checks both-stream Euler trajectory, shape, output, cleanup and unsupported sampler rejection. Actual Seedreamstyle rank-16 standard loader exports all 600 tensors exactly, maps 200 native targets, and preserves zero-strength and clone isolation. Real Q4 Fast KSampler graph at 128×128, two Euler/simple steps, CFG 1, seed 42 completed SaveImage (20.90 s graph time). Active/zero standard LoRA and full-resolution KSampler remain separate acceptance gates; no speed or visual parity claim.

## Current pass: native LoRA folding and validation

Zero effective alpha pairs are validated in the original dtype then removed before selecting the native weight layout; all-zero adapters no longer force dense LoRA storage. Active up factors remain mapped and expand in 64-row stripes, with QKV reordering shared with quantization. Real Seedreamstyle and publisher factors passed 1,224 scalar-reference BF16 checks with zero error. Largest QKV and MLP up factors from both adapters (12,730,368 FP32 values) matched eager conversion bit-for-bit; the rank-384 QKV up allocation falls from 33,030,144 to 98,304 bytes. This is a buffer-specific result, not process peak memory or inference timing. 74 regular Rust tests, six Python client tests and actual Comfy CPU integration passed. Strict Clippy passed after exact binary-fraction test literals were expressed without excessive decimal precision. The isolated Comfy test harness no longer passes direct-child report paths into multiple grandchildren; no process-level allocation claim. Real publisher full-resolution regression queued. Stock is read-only; all new images remain local.

## Current pass: full-resolution publisher adapter and export cleanup

Remove duplicate export_tensors definition and retain upstream safetensors. Six client tests and real Comfy CPU adapter export checks passed, including 1,224 exact tensors. Publisher BF16 LoRA 0.5, Q4 Fast, 768x1024, eight Euler/simple steps, CFG 1, standard CLIPTextEncode/LoraLoader/KSampler/VAEDecode completed in 179.85 s. The earlier same-prompt, same-seed comparisons used dedicated text/decode nodes, so do not claim isolated LoRA causality. Local inspection: the publisher preserves the base composition; the community adapter changes shading and pose more. Allocation report collision means no reliable peak memory claim. Stock read-only; generated validation images remain private.

## Current pass: real direct-checkout graph qualification

Use the repository root entrypoint in the isolated Comfy server and qualify ordinary MODEL/CLIP/VAE/LoRA graph execution. Completed: real server registration from repository root and a real standard paired LoraLoader/CLIPTextEncode/KSampler/VAEDecode graph with the publisher's rank-128/384 BF16 adapter (208 targets, including 8 refiner targets), Q4 Fast, strength 0.5, 128×128, two Euler steps. SaveImage completed, but the tiny short-step output was not suitable for judging artistic quality; no speed claim. Allocation-report publication reported a file-exists error, so this run is not a valid memory benchmark. Keep Stock read-only and artwork local.

## Current pass: native source identity and shared factor export

Check actual checkpoint/shard, executable, text and explicit adapter file identities before sampling or text conditioning. Avoid stale model and text combinations. Borrow independent CPU LoRA factors during export and copy aliased storage only, as in sibling engines. Actual Comfy integration tests passed with stale MODEL rejection, aliased-factor export, independent storage borrowing and exact real Seedreamstyle/publisher adapter factors (600 + 624 tensors); six client tests passed. No new GPU graph timing claim.

## Current pass: compact joint context transport

Send already rounded BF16 context words directly rather than re-expanding the wire payload to FP32. Retain FP32 input for standalone diagnostic callers; test exact rounding, mixed wire formats, cache hits/eviction and real predictor equality. Keep all three repositories independent. Implemented compact BF16 context cache-miss frames with exact round-to-nearest-even and finite word validation. CPU framing and 73 regular Rust tests plus Clippy passed; real three-way full FP32 / cached FP32 / cached BF16 predictor comparison passed all seven joint predictions bit-exact in each mode. Nonblocking child pipe interruption passed with a real stalled 8 MiB request. VAE batch output is read directly into its final F32 IMAGE allocation, avoiding a second complete batch allocation; stale VAE file signature, truncated/oversized and nonfinite output rejection passed actual ComfyUI CPU integration.

## Current pass: direct ComfyUI checkout installation

Make a normal repository clone under custom_nodes discoverable without manual symlinks. Keep the standalone Rust build and existing package entrypoint. Verified direct root loading with actual ComfyUI 0.37.0: all 8 custom nodes registered and input/output schemas inspected. All three repositories loaded in the same process. Existing package symlink installation remains available.

## Current pass: full-precision native Comfy VAE output

Reuse the exact tiled stitcher for PNG and RGB F32 output, without allocating both images or passing through an 8-bit PNG in Comfy. Keep standalone PNG behavior, bounded batch groups and complete-file publication. Verify old PNG parity, raw batch/single parity and standard ComfyUI node execution. Implemented generic row stitcher shared by RGB8 and F32, bounded raw batch publication and standard IMAGE socket without PNG. Synthetic tile overlap and rounding regression, 72 regular Rust tests, Clippy and actual Comfy CPU integration (mock native child) passed. Real 768×1024 two-image float batch/single and rounded prior PNG parity passed; >99.97% of components retained fractional 8-bit levels. Actual Seedreamstyle standard Q4 graph passed. Comfy SaveImage may truncate fractional RGB levels instead of native PNG rounding; compare the float output separately from encoded pixels.

## Current pass: additional deterministic standard samplers

Qualify Heun and DPM++ 2M on the same joint x0 predictor. Preserve the native Euler/simple eight-step default; reject stochastic/custom sampler options and unsupported modifications. Verify both video and audio trajectories through real ComfyUI sampler code and exercise actual Q4 graphs separately before claiming model quality. Implemented explicit deterministic sampler whitelist and rejection of custom options. Actual ComfyUI sampler code with deterministic fake predictor matches independent analytic image/audio trajectories: three steps, Heun five evaluations and DPM++ 2M three. Real Seedreamstyle Q4 GPU graphs with ordinary CLIPTextEncode, paired LoRA Loader and VAEDecode passed for Heun and DPM++ 2M (128×128, three steps, strength 0.65). Euler remains the recommended distilled schedule.

## Current pass: standard CLIPTextEncode socket

Expose the same native text encoder through a narrowly supported CLIP socket and ordinary CLIPTextEncode. Match text model signatures across MODEL and CLIP, support standard paired LoraLoader with zero CLIP strength, and reject unrelated text encoders or unsupported layer changes. Verify ordinary CLIPTextEncode / LoraLoader / KSampler / VAEDecode against existing native conditioning and MODEL-only graphs. Completed: real standard CLIPTextEncode + paired LoraLoader (Seedreamstyle 0.65, CLIP 0) + KSampler + VAEDecode at 128×128/two steps matched the previous native-text graph RGB exactly. Text file signatures bind MODEL/CLIP; fixed CLIP layers and nonempty prompts only. Editor/API graph supplied.

## Current pass: alternating joint conditioning transport

Extend the two-entry refined text cache to explicit wire references for both contexts. Match the exact BF16 rounding of the native text input, including signed zero, to keep the two LRUs synchronized even when different F32 inputs round to the same BF16. Qualify alternating contexts and eviction against full frames on real Metal; reject invalid references before inference. Completed: seven real joint predictions with alternating contexts/eviction match full frames exactly; omitted 2,273,280 bytes. CPU client tests include BF16 rounding collisions, mutation and session reset. 71 Rust tests and Clippy passed.

## Current pass: layer-major native VAE batch

Decode independent same-geometry images in one native process, sharing layer preparation across each bounded image group instead of repeating all 36 layer loads. Preserve per-image tile batch shapes and stitching, use at most two megapixels per group (or one larger image), and compare real batch RGB against independent old decodes. Make the ordinary VAE socket use this path; no claim of arbitrary VAE encode support. Completed: real two-image 768×1024 old separate/new batch/new batch/old separate 8.855/8.335/7.979/8.134 s, all RGB outputs identical. Mean 8.494→8.157 s, not a robust speed claim. Actual two-image 128×128 standard VAEDecode graph matches previous outputs exactly. Duplicate destination, invalid geometry and truncated input fail before any decode; batch grouping bounded. Q4 QKV factor conversion now directly fills final 128-row segments, avoiding a second F32 up-factor matrix; real Seedreamstyle/publisher independent checks 600+624, maximum BF16 error zero. 71 regular Rust tests and Clippy passed; six Python client tests and actual MODEL socket CPU integration passed.

## Current pass: standard VAE socket and ready-to-use workflows

Expose the existing native single-frame decoder through the standard VAE socket without implementing a second decoder or claiming encode support. Qualify standard VAEDecode against the existing native decode path using identical sampler inputs. Ship a standard advanced split graph and batch settings. Completed: real 128×128 standard VAEDecode matched dedicated decode RGB exactly; CPU socket test confirms decode-only contract. Editor/API split examples added.

## Current pass: advanced sampling and joint batch

Qualify standard KSamplerAdvanced split/resume and nested image/audio batches with the existing native Euler predictor. Keep the flow normalization contract explicit; validate both streams against full-schedule inputs, and retain one sampler session per graph. Recover current-revision high-resolution outputs and record measured results. Do not claim support for other samplers or masks. Completed: full/split/batch real graphs (128×128, four Euler steps); split MAE 0.162/255; joint CPU trajectories close on both streams; six real predictions with wire-context omission byte-exact (2,273,280 bytes omitted). 69 Rust tests, Clippy and CPU transport pass.

## Current pass: adapter interoperability and bounded export

Normalize all supported ordinary factor spellings before standard Comfy loading, check exact accepted target coverage, and remove unnecessary copies when exporting independent contiguous tensors. Preserve clone isolation and reject malformed adapters before inference. Run current-build real zero/active KSampler and a full portrait using the existing private shared design. Keep other native node packages independent and verify coexistence.

Completed standard factor normalization and exact accepted target coverage, selective export copies, direct aligned F32 read and bounded 64 KiB scratch for streaming F32-to-BF16 context conversion. Two-entry refined context cache now evicts least-recently-used entries. 69 regular Rust tests, six Python client tests, Clippy and real community/publisher adapter exports (1,224 tensors) passed; six co-installed hook orders passed. Current-build 128×128 zero/active RGB matches prior build exactly. Both 768×1024 portraits completed (158.52/204.53 s; uncontrolled load), inspected privately.

## Reuse external sampler workspace

Previously the resident Comfy predictor rebuilt the core scratch, rotary tables and projection heads at every evaluation. Share preparation and execution with the standalone denoiser, retain one geometry-scoped workspace across evaluations for a fixed checkpoint and adapter stack, and discard it on shape change or error. Preserve exact native x0 values and the existing full-schedule/residual behavior. Compare fresh versus reused real predictions on both streams and standard Comfy graphs; measure preparation separately from GPU forward time. Use a single native schedule source and check file-cache invalidation. Keep the other engines independent.

Completed: one geometry-scoped workspace shared with the standalone denoiser; real Q4 five-frame fresh-process versus resident test matched all image and audio bytes, including geometry and context changes. 67 Rust tests, six Python client tests and normal/tuning Clippy passed. Schedule metadata comes from Rust; shard and component signatures include replacement identity. Standard LoRA zero/active graphs at 128×128 succeeded before this refactor: zero RGB exact, active strength 0.65 changes RGB (MAE 27.299/255). Actual publisher rank-128/384 and community rank-16 standard adapter exports matched all 1,224 factors. Full-resolution current-revision KSampler timing and BF16 qualification remain open. No speed claim from concurrent GPU measurements.

## Request-oriented inference

Implement a bounded explicit render batch using the same single-request rendering path, packed conditioning, one mapped checkpoint and one Metal runtime. Preserve independent prompts, seeds, geometry, sigma schedules, PNG/latent results and per-request completion. Validate all requests before GPU initialization, reject collisions, publish completed outputs independently, and report logical completed work only after success. No implicit argv fusion, idle worker or claim of denoiser weight sharing. Compare real refinement/full render artifacts and latency/footprint against separate invocations through the common runtime. The host scheduler retains the GPU lease until the batch exits. Implemented in 5a4ebe2. Same-build 416×608 one-step refinement, 2 requests × 3 repeats per mode: serial 18.391 s, independent parallel 12.995 s, shared 15.075 s (medians, external load uncontrolled). All 18 PNG/latent pairs matched; no swap increase. Shared first result 9.385 s vs parallel 12.972 s, maximum single-process footprint 1006 vs 1265 MiB. Full GPU production acceptance: two successful requests, then an intentional invalid second refinement retaining the first completed output. Keep both independent and shared modes; do not claim a throughput win over parallel. Next investigate layer-major core weight reuse without cross-request attention or duplicate workspaces. Full-size eight-step batch remains unverified. Implement a bounded sequential render-session with the same numerical path and one tokenizer/checkpoint/runtime; the broker controls mailbox acceptance, idle reclamation and process lifetime. Validated real 416×608 one-step refinement: same process for two independent requests, 10.219/8.569 s response including admission; subsequent competing conditioning request waited 143 ms. Separate one-request session returned on idle expiry. Three PNG/latent pairs match the prior reference exactly; normal pressure and no swap increase. No general speedup claimed. Layer-major denoiser weight reuse is still pending.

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
- Publication approval received 2026-12-09. The existing author identity
  is already used in public repositories; retain history unchanged.
  At 8e348db, scanned 790 reachable blobs: no common credential patterns,
  personal Mac paths, model payload extensions or blobs above 1 MiB.
  Pattern scan only; not a comprehensive secret audit.
- Source-only v0.1.0: Rust/Metal CLI and loopback UI, BF16 and G64 Q4,
  model setup/verification, gallery and saved-latent refinement.
  README benchmark figures refer to recorded revisions, not the current
  experimental cache implementation. Retain model/source notices.
- Public source: approved and published 2026-12-09. Normal and tuning
  Clippy passed, as did 57 normal tests, 58 tuning tests and three
  comparator tests on 8e348db; ignored model-specific tests excluded.
  The v0.1.0 source preview retains the earlier full-render and UI evidence.
  A fresh archive installation and final full-render/UI reruns on the
  selected revision remain pending before stable release.

## Comparative release benchmark

- Primary baseline: unmodified Anionex/h3-image-mlx
  (`31d2ad6`), using the publisher BF16 P-Image-OSS weights (P-H3-Image
  aliases share identical SHA-256 values). Its documented P-H3 path is
  INT8; BF16 8MP full generation now verified for both engines.
  Use the same Mac, dimensions, DiT precision, prompt, seed and schedule; record distinct VAE arithmetic.
  Install only the missing Comfy-format BF16 encoder and VAE, reuse the
  DiT, and invoke unchanged MLX stages with external timing. No PyTorch,
  Diffusers or ComfyUI engine comparisons.
- First paired result: 5.14 → 3.12 GiB physical footprint and 676.58 → 594.56 s elapsed; both outputs visually reviewed. Repeat under comparable load for stable speed estimates.
- Phosphene and Anionex benchmarks completed alongside Metal. Original pinned 4df59c7
  loads the full resident DiT and expects interleaved QKV plus an adapter;
  its historical Q8+LoRA run is not a matched BF16 measurement.
  Use upstream low-memory revision 2601037, lossless QKV layout conversion
  and the upstream VAE converter, unchanged stage functions and StreamPolicy.
  Phosphene 3456×2304, seed 173, eight forwards: 591.22 s / 8.18 GiB
  footprint / 8.03 GiB RSS; Metal 594.56 s / 3.12 GiB / 1.96 GiB.
  Luma SSIM 0.912, visually close. All three are in the README graphs.
  Distinguish separate sessions until repeated.
- Speed/memory extension completed: BF16 615.18 s / 3.12 GiB;
  BF16 Custom 576.41 s / 5.99 GiB (exact PNG); BF16 Reuse 528.57 s /
  3.28 GiB (approximate); Q4 Fast 448.94 s / 2.85 GiB; Q4 Low Memory
  611.17 s / 2.39 GiB (exact Q4 PNG). Same 8MP case and binary.
  README graphs include all five profiles and both external MLX engines.
  Six-step remains research-only. See the benchmark document for scope.
- Quantized comparison is the primary release benchmark: run stock Phosphene
  streaming with the identical G64 Q4 checkpoint used by Metal (matching
  all tensor keys/shapes, sampled interleaved QKV row correlations >0.99).
  Add Anionex official INT8 ConvRot DiT/text encoder and BF16 VAE using
  its documented stream/prefetch/async configuration. Distinguish INT8
  vs Q4 as a cross-precision comparison, never an equal-precision speedup.
  Matched Q4 completed: Phosphene stream 662.98 s / 8.18 GiB,
  resident 675.45 s / 14.36 GiB, Metal Fast 448.94 s / 2.85 GiB,
  Low Memory 611.17 s / 2.39 GiB. Same Q4 weights and 8MP workload.
  Phosphene modes pixel-identical; Metal Q4 presets byte-identical;
  cross-engine SSIM 0.8923. Anionex INT8 completed: 655.82 s / 5.14 GiB
  versus paired Metal Q4 Fast 470.74 s / 2.85 GiB; Metal PNG byte-identical
  to prior run, cross-precision SSIM 0.470. README quantized group updated.
  Preserve BF16-to-BF16 separately; record VAE differences and RSS.
- README: external MLX versus native Metal only. Never display our
  Rust/MLX comparisons there. Retain previous measurements in the
  benchmark document for engineering use.
- Record external elapsed time, stage peak physical footprint and RSS,
  exits, exact weights and settings, load and output similarity. Repeat
  under comparable load before claiming a speed ratio. Keep failures
  separate from successful timings. No allocator-to-footprint ratios.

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

- Final regression: real standard KSampler with active Seedreamstyle 0.65 and standard VAEDecode reproduced the previous RGB output exactly.
