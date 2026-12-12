# Development guide

## Native LoRA stack acceptance

Python unit suite: 9 passed. Actual Comfy model integration passed; community 600 and publisher 624 tensors exact, including 208 publisher targets. No new GPU rendering claim.

Validate scalar finite alpha and canonical alias identity before Comfy conversion. Require exactly one new attachment for each nonzero load and no new attachment at zero strength. Reject a missing second adapter even when its target set matches an existing adapter. Verify isolated regression tests and real adapters.

The inference engine is native Rust and Metal. The private Metal API binding uses the existing `objc` runtime crate; it requires no `metal` or Objective-C block crate. MLX is a numerical and
performance reference only, never an inference dependency. The default
build exposes the supported renderer; `native-gemm-tuning` enables
additional research routes, not recommended user presets.

## Source layout

| Area | Responsibility |
| --- | --- |
| `src/native_metal/mod.rs` | Device, command queue, shader loading, shared buffer and submission primitives |
| `src/native_metal/api.rs` | Model-specific Metal SDK calls, retained GPU objects, synchronous compute submission and error diagnostics |
| `src/native_metal/block.rs` | DiT model dimensions, pipeline catalog, block state and text refiner |
| `src/native_metal/block/packing.rs` | CPU/NEON affine expansion, FP16 conversion and SIMD fragment packing |
| `src/native_metal/block/weights.rs` | Block allocation, weight streaming, cache ownership, prefetch and layer advancement |
| `src/native_metal/block/projection.rs` | Projection dispatch, packed activation workspace, aligned row slices |
| `src/native_metal/block/execution.rs` | Ordered norm, QKV/RoPE, Attention, projections and residuals; safe replay |
| `src/native_metal/block/research.rs` | Feature/test-gated profiling and candidate pipeline overrides |
| `src/native_metal/denoise.rs` | Denoising schedule, noise mixing and layer orchestration |
| `src/native_metal/denoise/residual.rs` | Request-local residual reuse and guarded fallback |
| `src/native_metal/denoise/solver_probe.rs` | Test-only calibration from exact FP32 latent trajectories |
| `src/native_metal/{text,vae,noise}.rs` | Conditioning, decoder and reproducible random noise |
| `src/native_metal/shaders/` | Shared types, GEMM, packed operand preparation, Attention and feature-gated research kernels |
| `src/native_metal/{text,vae,noise,denoise}.metal` | Component-specific Metal kernels |
| `src/bin/p_image_oss_metal.rs`, `src/bin/native_options/` | CLI routing and validated settings |
| `src/bin/render/`, `src/bin/diagnostics/` | Rendering/latent commands, bounded file I/O and developer diagnostics |
| `src/resample.rs` | Patch-native, separable bilinear latent resampling; FP64 accumulation with FP32 rounding between axes |
| `src/gallery.rs`, `src/web_ui/`, `ui/` | Image index, local server and frontend |
| `assets/native-presets.json`, `assets/native-configurations.json` | Shared configuration catalog and measured results |

The shader assembly macros in `native_metal/mod.rs` are the single
source of truth for runtime and diagnostic compilation. Keep shared
arithmetic in `common.metal`, projection compute in `gemm.metal`, and
experimental entry points in `*_research.metal`. These fragments are
embedded in dependency order at compile time; no shader files are
required at runtime. Metal fast math remains disabled. Research
entry points are guarded by `NATIVE_GEMM_TUNING`.

Block and denoiser tests live beside their production modules. The
shader layout and dispatch dimensions are coupled: fragment weights
and activations must use the same 64-row scale groups, K8 order and
lane mapping. Do not switch layouts between stages without explicit
conversion. Compact M1 Max Q4 fragment blocks use `shaders/fragment_gate.metal`
to fuse FC1/SwiGLU and reuse dead QKV storage. Other routes retain
separate FC1 and activation kernels. Compact blocks reuse activation buffers; the ordered phase
list in `block/execution.rs` is also the split/retry and profiling order.
The decoder preserves committed input and only swaps tentative output
on successful layer completion. A failed GPU command may have written
part of its destination; only replay work with intact inputs.

## Runtime options

Requirements: Apple silicon, macOS 14+ (Metal Shading Language 3.1),
stable Rust supporting edition 2024, macOS developer tools and the Hugging
Face CLI. Allow about 52 GiB for the pinned BF16 model components, another
11 GiB for local Q4 conversion, and temporary download/build space.
Setup retains the original BF16 weights. Review the model licenses before
accepting them.

```sh
p-image-oss-metal setup --model q4 --verify-only
p-image-oss-metal setup --model bf16 --accept-license
p-image-oss-metal presets
p-image-oss-metal benchmarks
p-image-oss-metal gallery list
```

Use `P_IMAGE_MODEL_DIR` or `--model-dir DIR` for existing compatible
weights, and `P_IMAGE_HF_CLI` if `hf` is not on PATH.

To save a latent and refine it at a larger resolution:

```sh
p-image-oss-metal generate "A snowy forest" --preset bf16 --save-latent
p-image-oss-metal refine GALLERY_ID "A snowy forest" --preset bf16 --scale 2 --steps 1
```

Run `p-image-oss-metal presets` to list presets, or `p-image-oss-metal ui`
to open the loopback-only browser interface. It supports generation,
cancellation, gallery management, measured preset selection and refinement
from saved latents. BF16 Reuse is experimental and changes output.
Arbitrary-image editing and reference-image encoding are not supported.
Competing heavy GPU workloads can cause Metal to abort long commands.

## Build and tests

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --no-deps -- -D warnings
cargo clippy --locked --all-targets --no-deps --features native-gemm-tuning -- -D warnings
cargo test --release --locked -- --test-threads=1
cargo test --release --locked --features native-gemm-tuning -- --test-threads=1
cargo test --release --locked --example native_image_compare
cargo build --release --locked
```

The `ui_http` integration test starts the actual loopback server with an isolated empty model directory and gallery. It checks the model catalog, preset/benchmark responses, image import, unsupported operations and origin/Host enforcement; no model download or GPU is needed.

The `latent_cli` integration test exercises invalid dimensions, truncated and nonfinite inputs, and no-clobber output publication before model/GPU work. Latent files contain little-endian FP32 values in 2×2 patch order. Each completed file is staged in its destination directory before no-clobber publication; the optional latent is published before VAE decoding so it remains available if decoding fails; the PNG is published only after encoding. This is not a two-file transaction or a power-loss durability guarantee. If PNG publication fails after the latent is published, the complete latent can still be used. Forced process termination during file writing can leave a hidden `.p-image-*` temporary file.

To compare the previous planar resampling path and direct patch resampling (CPU only):

```sh
cargo test --release --locked --lib benchmark_patch_resize -- --ignored --nocapture --test-threads=1
```

These timings measure only the resize operation, not diffusion generation. The larger synthetic geometries are resampling tests, not supported generation presets.

Default tests use small synthetic fixtures; ignored actual-weight tests
require installed checkpoints. Run GPU tests sequentially. Set
`P_IMAGE_MODEL_DIR` to a compatible model root. See the README for model
setup and CLI usage; `setup --verify-only --model q4` verifies the files.

To reproduce the actual projection comparison, set
`P_IMAGE_TEST_COMPONENTS` to the Diffusers component directory,
`P_IMAGE_TEST_CHECKPOINT` to the G64 Q4 checkpoint directory, and
`P_IMAGE_TEST_PROMPT` to the fixed prompt from the benchmark evidence.
Then run:

```sh
P_IMAGE_TEST_PAIR_PROJECTIONS=1 P_IMAGE_TEST_FRAGMENT_TARGETS=1 \
P_IMAGE_TEST_PAIR_ROWS=7995 cargo test --release --locked --lib \
  q4_tiled_staging_real -- --ignored --nocapture --test-threads=1
```

Use `P_IMAGE_TEST_PROJECTION_SLICE=2048` only for the split diagnostic;
it is not a full-render timing. Compare actual complete renders with
`scripts/compare-mlx.sh` and `native_image_compare`. Report dimensions,
seed, precision, steps, timings, memory, output equality and host load.
Raw evidence and reproduction details are in [benchmarks.md](benchmarks.md). Historical experiments remain in [research-history.md](research-history.md).

Review upstream implementations for architectural ideas, with attribution
where applicable. MLX Steel separates load/MMA/epilogue responsibilities;
ggml Metal centralizes fusion legality. This engine keeps a model-specific
ordered execution path rather than importing a general graph runtime.
See [source notices](../third-party/NOTICE.md).

To reproduce the direct real Attention and native gate diagnostics with
the component/checkpoint/prompt environment above:

```sh
cargo test --release --locked --lib q4_attention_stage_real -- --ignored --nocapture --test-threads=1
P_IMAGE_TEST_ATTENTION_WIDER=1 cargo test --release --locked --lib q4_attention_stage_real -- --ignored --nocapture --test-threads=1
P_IMAGE_TEST_QKV_GROUP=1 cargo test --release --locked --lib q4_attention_stage_real -- --ignored --nocapture --test-threads=1
# Research-only FC1 gate/value ownership, paired against the current fused kernel.
cargo test --release --locked --lib q4_gate_exchange_real -- --ignored --nocapture --test-threads=1
P_IMAGE_TEST_PAIR_ROWS=2049 cargo test --release --locked --lib q4_gate_exchange_real -- --ignored --nocapture --test-threads=1
P_IMAGE_TEST_GATE_BASELINE=1 cargo test --release --locked --lib q4_native_gate_stack_real -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib q4_native_gate_stack_real -- --ignored --nocapture --test-threads=1
```

The last two commands compare separate processes and eight actual 8MP
layers; they do not measure full generation. Gate selection requires
M1 Max and compact activations.

### Solver and residual research

The normal presets keep their existing schedule. The diagnostic accepts one or two sorted non-adjacent interior omission indices, e.g. `P_IMAGE_TEST_OMIT_STEP=3,5`. The trajectory probe ranks one- and two-omission candidates by summed local velocity-hold error, not final-image fidelity. The Q4 residual
experiment and shortened schedule are test-only, not public settings.
With the reference 4MP prompt, set the three component/checkpoint/prompt
environment variables documented above, plus the same VAE half8/batch4
settings. Use a new output directory per run.

```sh
P_IMAGE_TEST_FULL_FRAGMENT=native P_IMAGE_TEST_OUTPUT=NEW_DIR \
P_IMAGE_RESIDUAL_REUSE_STEP=2 P_IMAGE_RESIDUAL_REUSE_MAX_REL_L2=0.20 \
cargo test --release --locked --lib q4_fragment_full_render -- --ignored --nocapture --test-threads=1

P_IMAGE_TEST_FULL_FRAGMENT=native P_IMAGE_TEST_OUTPUT=ANOTHER_NEW_DIR \
P_IMAGE_TEST_OMIT_STEP=2 \
cargo test --release --locked --lib q4_fragment_full_render -- --ignored --nocapture --test-threads=1

P_IMAGE_TEST_REFERENCE_LATENT=REFERENCE.f32 \
cargo test --release --locked --lib q4_solver_cache_probe_real -- --ignored --nocapture --test-threads=1

cargo run --release --locked --example native_image_compare -- \
  --raw-latent REFERENCE.f32 CANDIDATE.f32 1664 2432
```

Use an isolated environment without residual reuse variables for the
shortened schedule or exact probe. The probe records all exact post-step
latents in memory, reconstructs effective velocities from FP32 differences,
and evaluates local next-step errors without additional DiT evaluations.
Those errors do not predict final-image fidelity or aesthetic quality by
themselves. Compare complete renders before exposing any new schedule.

The Q4 fragment weight preparation comparison requires only the real
checkpoint, no Metal runtime. With `P_IMAGE_TEST_CHECKPOINT` set:

```sh
cargo test --release --locked --lib fragment_tile_local_pack_real -- --ignored --nocapture --test-threads=1
cargo test --release --locked --lib fragment_tile_local_pack_all_layers_real -- --ignored --nocapture --test-threads=1
```

The first measures single-worker conversion; the second compares every
prepared half word and scale of all 50 blocks using positional reads.

### Prepared-weight residency and VAE batch size

Custom `--resident-blocks 0..50` retains prepared immutable weights.
The runtime checks requested capacity against Metal's recommended working
set, after allocating activations, streaming spare and projection scratch,
with a 512 MiB margin. This is not a guarantee of available system RAM.
For a completely cached stack, the first block reuses the original allocation
and no streaming spare is needed. On M1 Max 32 GiB, 50 is rejected.
Keep 0 by default: the measured 16-block configuration was slower.
Larger-device full residency is not yet qualified.

The VAE batch control is independent; `--vae-batch 32` can reduce
submission overhead but increases scratch and command duration. Default 4
remains the interactivity-oriented choice. See the [actual measurements](../assets/independent-metal-residency-batch.json).

With the real Q4 component/checkpoint/prompt environment, the bounded
all-cached scheduler regression is:

```sh
cargo test --release --locked --lib q4_all_cached_prefix_real -- --ignored --nocapture --test-threads=1
```

The opt-in DiT diagnostics are organized in `src/native_metal/denoise/tests/`:
`render.rs` (full generation and schedules), `attention.rs`,
`projection.rs`, and `residency.rs` (weight caching and streaming).
Existing short test-name filters continue to work.

Phase memory diagnostics: render and decode JSON include `phase_memory` with current process physical footprint and Metal allocation at the start, completed steps/layers and end of each observed phase. Maxima are sampled lower bounds, not exact phase peaks. Do not add the two memory counters or infer a safe VAE budget from denoise completion alone. Existing lifetime high-water metrics remain separate.

The render/decode GPU scope now returns only an owned CPU image and diagnostics. The Metal runtime and its autorelease pool are destroyed before image encoding; encode_seconds and encode_start_memory distinguish CPU postprocessing from GPU decode. This is not an automatic scheduler reservation release.

For condition/render/refine/upscale/decode, an optional AI_RUNTIME_METAL_REPORT completion file reports process-local Metal allocation high-water samples after explicit buffer and pipeline creation. Without this environment variable no allocation sampling is enabled. This does not measure implicit driver memory, and is separate from physical footprint.

Experimental text pipeline: set P_IMAGE_TEXT_PIPELINE=1 to stream 36 text layers through two reusable weight slots and at most two committed command buffers on the same tracked Metal queue. A slot is overwritten only after its preceding command completes. The CPU never touches the shared GPU activations while commands remain pending. On an error the pending command drains before the buffers are released. P_IMAGE_TEXT_PREFETCH=1 is the existing threaded baseline; pipeline mode replaces that thread path. Default remains the synchronous/threaded path pending real-model comparison. P_IMAGE_COMMAND_TIMING=1 records completed Runtime submission intervals and host encode/commit/wait times in the condition JSON and optional allocation report (requires a timing-aware ai-runtime). These interval sums are not GPU occupancy or additive with host wait. Allocation counts for the 36 layer weight sets are 360 versus 20 by construction; runtime speed and output equality require the real-model benchmark.

Packed text conditioning: `condition-batch ROOT OUTPUT_F32 PROMPT [PROMPT ...]` accepts 1–8 independent sequences with a total of at most 1024 tokens. The shared transformer reads each weight layer once. Per-token sequence starts reset RoPE position and restrict causal attention; the connector emits its sink at each sequence start. The concatenated little-endian f32 output has 5120 elements per token; stdout token_lengths defines its partition. The ordinary single-prompt API delegates to the same packed path. A real-model comparison under ai-runtime verified exact byte equality for four prompts (18 tokens, mixed lengths and a duplicate), repeated three times per mode, with the original single-prompt output preserved. The shared tokenizer loads once per batch and validates total tokens before Metal initialization. Successful condition/condition-batch reports optionally include logical completed_requests and input_tokens; update the broker before deploying this reporting version. This conditioning command is an explicit batch, not automatic scheduling or whole-image generation. For complete independent image requests use `render-batch ROOT CHECKPOINT MANIFEST.json`. The manifest is a JSON array of 1–8 entries, at most 64 KiB, with `prompt`, `width`, `height`, `seed`, `output`, optional `latent_output` and optional `refinement: {"input":"latent.f32","steps":1}`. Paths are relative to the current working directory. All requests share one model and environment configuration; dimensions, prompts and seeds are independent, and total prompt tokens are limited to 1024. Outputs must be new, distinct paths. Geometry, input length, manifest fields and token bounds are validated before Metal initialization; refinement data is read and checked at each request to avoid retaining all input latents. The tokenizer, packed conditioning, mapped core checkpoint and Metal runtime are shared; per-request denoise and VAE buffers are released at their completion boundary, and outputs are published independently with one JSON metrics line per request. The standalone path still drops the checkpoint before VAE. No claim of cross-request denoiser weight sharing or persistent worker residency is made. If the optional AI_RUNTIME_REQUEST_REPORT environment is provided by a broker, publish a bounded atomic progress snapshot after each completed independent output; an absent report path has no effect on inference. A failure leaves already-published outputs intact. Single render and batch share the same numerical path. `render-session ROOT CHECKPOINT` is a bounded resident worker for an external broker that supplies AI_RUNTIME_SESSION_DIR, AI_RUNTIME_SESSION_CAPACITY, AI_RUNTIME_SESSION_IDLE_MS and AI_RUNTIME_REQUEST_REPORT. It accepts sequential atomic `session-request.json` messages with index and the same entry payload as render-batch, removes each consumed mailbox, and retains one tokenizer, mapped core checkpoint and Metal runtime. It publishes each completed output and progress before accepting another request, exits on capacity, session-close.json or idle deadline (+2 seconds broker-loss grace), and releases per-request buffers after completion. No asynchronous GPU commands survive the request boundary. The worker is not an HTTP server, does not automatically combine unrelated requests, and does not yet retain all GPU weights between requests. The extended GPU attention isolation unit test is compiled; separate execution of that test remains to be confirmed.
