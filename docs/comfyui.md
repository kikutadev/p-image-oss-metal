# ComfyUI integration

On Apple silicon, install the Rust binary and models using the README, then link the custom node from a clone of this repository:

```sh
cargo build --release --locked
ln -s "$PWD/comfyui_p_image_metal" /path/to/ComfyUI/custom_nodes/p_image_metal
```

Restart ComfyUI. Import [generate.json](../comfyui_p_image_metal/workflows/generate.json), or submit [generate-api.json](../comfyui_p_image_metal/workflows/generate-api.json) through the API. The node returns an ordinary IMAGE tensor for downstream image nodes and SaveImage.

Choose an installed preset, enter a prompt, dimensions (multiples of 32), seed and batch count. The node supports 1–8 images with consecutive seeds; batch image size is bounded to 16 Mi pixels, individual image size to 2912² pixels, and the UTF-8 JSON manifest to 64 KiB. The optional model directory overrides P_IMAGE_MODEL_DIR and the default application-support model directory. The executable is found in the local release build, PATH, or P_IMAGE_METAL_BIN. The native engine handles sampling and decoding without loading weights in PyTorch; ComfyUI's regular image tensor handling still uses PyTorch.

The bridge launches one bounded native batch, reports step progress, handles interruption and cleans up temporary files. It does not register its intermediate images in the standalone gallery. It uses the existing renderer with its published fixed eight-step schedule, including the audio state, not a separate approximation of that schedule.

The public CLI also supports independent batch requests:

```sh
p-image-oss-metal generate-batch requests.json --preset q4-fast
```

Each manifest entry is an object with prompt, width, height, seed, output (new PNG path), and optional latent_output (new F32 path). The manifest is a JSON array.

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

The publisher adapter is a structural test, not a recommendation to add its already merged changes again. Q4 stores QKV rows interleaved per head; folding must preserve that order. Runtime folding, standard MODEL/KSampler/LoraLoader and standard LATENT integration remain unimplemented.

## Verification

ComfyUI 0.37.0 on Apple M1 Max: actual Q4 Fast batch, 768×1024, 8 steps, two consecutive seeds, both images saved successfully. Server reported 175.85 s for the whole graph; this is not a matched-load speed comparison. The scripts/check-comfyui.py smoke test exercises the real server. BF16 and Q4 Low Memory ComfyUI generation are not newly verified. No generated artwork is distributed with the workflow.
