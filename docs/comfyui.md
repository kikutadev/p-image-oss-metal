# ComfyUI integration

On Apple Silicon, clone directly into ComfyUI's custom_nodes directory and build:

```sh
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/kikutadev/p-image-oss-metal.git
cd p-image-oss-metal
cargo build --release --locked
```

Install the model files using the README. For an existing checkout outside ComfyUI, link its `comfyui_p_image_metal` subdirectory into custom_nodes instead. Use only one installation.

Restart ComfyUI. Import [generate.json](../comfyui_p_image_metal/workflows/generate.json), or submit [generate-api.json](../comfyui_p_image_metal/workflows/generate-api.json) through the API. The node returns an ordinary IMAGE tensor for downstream image nodes and SaveImage.

Choose an installed preset, enter a prompt, dimensions (multiples of 32), seed and batch count. The node supports 1–8 images with consecutive seeds; batch image size is bounded to 16 Mi pixels, individual image size to 2912² pixels, and the UTF-8 JSON manifest to 64 KiB. The optional model directory overrides P_IMAGE_MODEL_DIR and the default application-support model directory. The executable is found in the local release build, PATH, or P_IMAGE_METAL_BIN. The native engine handles sampling and decoding without loading weights in PyTorch; ComfyUI's regular image tensor handling still uses PyTorch.

The bridge launches one bounded native batch, reports step progress, handles interruption and cleans up temporary files. It does not register its intermediate images in the standalone gallery. It uses the existing renderer with its published fixed eight-step schedule, including the audio state, not a separate approximation of that schedule.

The public CLI also supports independent batch requests:

```sh
p-image-oss-metal generate-batch requests.json --preset q4-fast
```

Each manifest entry is an object with prompt, width, height, seed, output (new PNG path), and optional latent_output (new F32 path). The manifest is a JSON array.

## LoRA (experimental)

Copy a compatible H3/P-Image safetensors adapter into ComfyUI's `models/loras` folder. Load [generate-lora.json](../comfyui_p_image_metal/workflows/generate-lora.json), or add **P-Image-OSS Metal LoRA** and connect its output to Generate's `loras` input. Chain the optional `previous` input for up to eight adapters. Select an installed file and strength. [API workflow](../comfyui_p_image_metal/workflows/generate-lora-api.json).

The native CLI accepts the same ordered adapters:

```sh
p-image-oss-metal generate "A snowy forest" --preset q4-fast --lora style.safetensors 0.65 -o forest.png
p-image-oss-metal generate-batch requests.json --preset q4-fast --lora style.safetensors 0.65
```

The fold accumulates ordered low-rank products using Accelerate FP32 GEMM, then rounds once to BF16 before the existing projection packing. G64 weights are dequantized first, with the QKV up rows permuted into the stored order. No re-quantization, base file changes or merged checkpoint are needed. Zero strength validates the file and uses the untouched inference path. Active LoRA requires CPU weight preparation; the packed Q4 prefetch path is not used. The Q4 Low Memory preset does not allocate an extra dense prefetch set for active LoRA.

## LoRA preflight

```sh
p-image-oss-metal inspect-lora /path/to/dit-q4 /path/to/adapter.safetensors
```

This CPU-only check validates recognized matrix pairs, alpha, dtype, logical Q4 dimensions and target uniqueness. It reports whether Q4 QKV row remapping is needed. It does **not** apply LoRA. F32 scalar alpha or absent alpha is accepted; unknown/orphan tensors are rejected.

Actual G64 Q4 checkpoint preflight:

| Adapter (pinned revision) | Mapped targets | Ranks |
| --- | ---: | --- |
| [Seedreamstyle H3 6K](https://huggingface.co/Nebsh/Seedreamstyle-H3-6K/tree/9d94f273067f0c8d277de8eee88ad2d7a35ba217) | 200 core | 16 |
| [Publisher P-Image-OSS LoRA](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy/tree/177745a635feb2f0adf3db3693297cb63fea3dda) | 200 core + 8 refiner | 128, 384 |

The publisher adapter is a numerical test, not a recommendation to add its already merged changes again. Actual G64 base rows and adapter factors were checked at three columns per target against an independent FP64 dot product: 600 community and 624 publisher samples, all equal after BF16 rounding. The real ComfyUI server registered the new loader, socket types and installed adapter choices. A real Seedreamstyle rank-16 graph (strength 0.65, Q4 Fast, 768×1024, seed 73428, eight steps) completed SaveImage in 361.50 s on M1 Max, before the NEON optimization. The output differs from the prior same-seed no-adapter image. Zero-strength, publisher active and full-stack image qualification remain pending; the active LoRA route is experimental. See the separate experimental MODEL workflow below.

The bounded BF16 conversion path now uses exact NEON expansion and round-to-nearest-even with finite/overflow checks. Paired CPU measurements (4096×5376 synthetic base with actual adapter factors, three alternating pairs, 64-row stripes) gave scalar / NEON medians of 28.868 / 11.084 ms for rank 16 and 33.116 / 15.651 ms for rank 128. All 22,020,096 BF16 words matched in each repeat. These are fold-only timings, not full-render speedups. No full image re-run on the optimized revision yet.

## Standard KSampler (experimental)

For ordinary CLIPTextEncode, paired LoraLoader, KSampler and VAEDecode, import [ksampler-standard.json](../comfyui_p_image_metal/workflows/ksampler-standard.json) ([API](../comfyui_p_image_metal/workflows/ksampler-standard-api.json)). Set the three native loader model directories to the same installed model root. Choose CLIP strength 0: P-Image supports MODEL adapters only. Both Seedreamstyle H3 6K (rank 16) and the publisher BF16 adapter (ranks 128/384) have completed real Q4 graphs through the standard paired loader; use the actual adapter file from your model directory. The native CLIP loader uses fixed text layers and requires a nonempty prompt; the native VAE loader is decode-only.

Alternatively import [ksampler.json](../comfyui_p_image_metal/workflows/ksampler.json) or [ksampler-lora.json](../comfyui_p_image_metal/workflows/ksampler-lora.json). An [API graph](../comfyui_p_image_metal/workflows/ksampler-api.json) is also provided.

Connect P-Image Metal Model, P-Image Metal Text Encode and P-Image Metal Empty Latent to ordinary KSampler. Use Euler, simple, 1–8 steps and CFG 1 for the distilled model. Heun and DPM++ 2M are experimental alternatives: the real ComfyUI sampler code has passed joint image/audio analytic trajectory tests, and both completed real Q4 Fast 128×128 three-step Seedreamstyle 0.65 graphs. Full-resolution artistic qualification is pending. Custom sampler options are rejected. Connect P-Image Metal Decode to SaveImage. At CFG 1 the same text conditioning can serve both inputs. The joint LATENT retains the four audio tokens along with the single video frame throughout sampling. ComfyUI supplies its own noise, so a matching seed does not imply an identical image to the standalone generator.

Use the standard LoraLoaderModelOnly or the native LoRA stack. Adapter shape and alias metadata come from the mapped native checkpoint, without allocating a PyTorch DiT. Ordinary two-matrix adapters are exported per sampling session; unknown or orphan tensors are rejected rather than silently skipped. The worker returns joint x0 predictions and keeps one mapped checkpoint, runtime and a bounded two-entry refined context cache until the sampler exits.

Use the native text and VAE loaders, or their dedicated Encode/Decode nodes. Other samplers beyond Euler/experimental Heun/DPM++ 2M, arbitrary model patches, controls, masks, video and third-party text encoder/VAE weights are not qualified. The CPU integration test exercises real ComfyUI KSampler with a deterministic fake predictor, and actual Seedreamstyle factors (600 tensors, 200 targets), zero-strength and clone isolation through standard LoRA loading. A real Q4 Fast GPU KSampler graph at 128×128, seed 42, two Euler/simple steps and CFG 1 completed SaveImage in 20.90 s. This is a functional smoke test, not full-resolution artistic or speed qualification. Real standard LoraLoaderModelOnly graphs (Q4 Fast, 128×128, two Euler/simple steps, CFG 1, seed 42) passed at strength zero and 0.65: zero RGB exactly matches base and active RGB differs (MAE 27.299/255). The publisher adapter also passes exact factor export (624 tensors, 208 targets). The current worker reuses one geometry-scoped workspace; five real fresh/resident predictions matched both streams byte-for-byte. The current normalized loader/workspace also passed real 128×128 zero/active regression with exact RGB equality to the previous build. At 768×1024, eight steps, standard Seedreamstyle 0 and 0.65 both completed SaveImage (158.52 and 204.53 s respectively; concurrent load not controlled).

## Advanced Euler, batches and standard VAE

Set batch_size (1–8, subject to the total pixel limit) on Empty Latent. Both image and audio streams travel through KSampler. Comfy's joint noise generation consumes random numbers in stream/batch order; the first image of a larger batch need not equal a single-image result.

Import [ksampler-advanced.json](../comfyui_p_image_metal/workflows/ksampler-advanced.json) ([API](../comfyui_p_image_metal/workflows/ksampler-advanced-api.json)). The first KSamplerAdvanced returns leftover noise; the second continues the same Euler/simple schedule without adding noise. Use a shared MODEL and the same schedule/conditioning for both. A real 128×128 four-step split at step two had RGB MAE 0.162/255 versus the uninterrupted graph. Two-image batch also completed.

The P-Image-OSS Metal VAE Loader (Decode Only) connects to ordinary VAEDecode and uses the same Metal decoder as the dedicated Decode node. Real 128×128 standard VAEDecode output matched the dedicated node exactly. VAEEncode and VAEDecodeTiled are not implemented; the native decoder manages its own tiling. For image batches, the native decoder shares its 36-layer weight stream across groups of up to 2 Mi pixels (or one larger image). Two independent 768×1024 latent fixtures decoded to exactly the same RGB pixels as separate processes.

The native VAE socket now returns clamped float32 RGB directly from the shared tiled stitcher, avoiding an intermediate 8-bit PNG. The standalone PNG path retains the previous rounding. Real 768×1024 two-image decode matched independent float decodes exactly and rounded output matched the previous PNG pixels exactly; the standard Seedreamstyle Q4 graph passed. The batch bridge reads into a single final IMAGE allocation. ComfyUI SaveImage may use truncation instead of the native PNG's rounding.

The sampling worker references either of its two cached BF16-equivalent contexts without transferring full FP32 conditions. Seven real joint predictions with alternating and evicted contexts matched full-context frames exactly; three 757,760-byte transfers were omitted. The standard CLIPTextEncode + paired LoraLoader (Seedreamstyle 0.65, CLIP 0) + KSampler + VAEDecode graph matched the previous MODEL-only native text graph RGB exactly at 128×128, two Euler steps.

## Verification

ComfyUI 0.37.0 on Apple M1 Max: actual Q4 Fast batch, 768×1024, 8 steps, two consecutive seeds, both images saved successfully. Server reported 175.85 s for the whole graph; this is not a matched-load speed comparison. The scripts/check-comfyui.py smoke test exercises the real server. BF16 and Q4 Low Memory ComfyUI generation are not newly verified. The separate gallery contains only explicitly owner-approved original artwork.
