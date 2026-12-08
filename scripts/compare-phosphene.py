#!/usr/bin/env python3
"""Benchmark the unmodified upstream mrbizarro MLX stage functions.

The original pinned 4df59c7 loader is resident-only; use upstream
2601037's block streamer for the matched BF16 comparison. Prepare
lossless checkpoint layout conversions outside timed inference.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

REV = "26010372e81af2224da97e6ea27e6be3bcb6d957"
DIT_SHA = "822f43d454a6139b16c976ad8854ece1914f38800f28fbd117759ca973739026"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(upstream, model, prepared):
    import numpy as np
    import mlx.core as mx
    source = model / "source/comfy/diffusion_models/p-image-oss_bf16.safetensors"
    diffusers = model / "source/diffusers"
    if sha(source) != DIT_SHA:
        raise SystemExit("Publisher BF16 DiT digest mismatch")
    with source.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        tensors = json.loads(f.read(size))
    base = 8 + size
    prepared.mkdir()
    dit = prepared / "dit-interleaved.safetensors"
    subprocess.run(["cp", "-c", str(source), str(dit)], check=True)
    count = 0
    # Original contiguous Q/K/V -> per-head interleaved Q/K/V.
    with dit.open("r+b", buffering=0) as dst:
        for name, tensor in tensors.items():
            if not name.endswith(".attn.qkv_proj.weight"):
                continue
            assert tensor["dtype"] == "BF16" and tensor["shape"] == [21504, 5376]
            start, _ = tensor["data_offsets"]
            src = np.memmap(source, mode="r", dtype="<u2", offset=base + start,
                            shape=(3, 56, 128, 5376))
            for head in range(56):
                dst.seek(base + start + head * 3 * 128 * 5376 * 2)
                dst.write(np.ascontiguousarray(src[:, head]).tobytes())
            del src
            count += 1
    assert count == 52
    for name, tensor in tensors.items():
        if not name.endswith(".attn.qkv_proj.weight"):
            continue
        start, _ = tensor["data_offsets"]
        src = np.memmap(source, mode="r", dtype="<u2", offset=base + start,
                        shape=(3, 56, 128, 5376))
        out = np.memmap(dit, mode="r", dtype="<u2", offset=base + start,
                        shape=(56, 3, 128, 5376))
        assert all(np.array_equal(src[:, h], out[h]) for h in range(56)), name
        del src, out
    for name in ("text_encoder", "text_connector", "tokenizer", "processor"):
        (prepared / name).symlink_to(diffusers / name, target_is_directory=True)
    (prepared / "vae").mkdir()
    (prepared / "vae/config.json").symlink_to(diffusers / "vae/config.json")
    sys.path.insert(0, str(upstream / "scripts"))
    from fetch_ph3_image import convert_decoder, tensors_sha256
    decoder = prepared / "vae/decoder.safetensors"
    with mx.stream(mx.cpu):
        convert_decoder(diffusers / "vae/diffusion_pytorch_model.safetensors",
                        diffusers / "vae/config.json", decoder)
    (prepared / "preparation.json").write_text(json.dumps({
        "upstream": REV, "source_dit_sha256": DIT_SHA,
        "interleaved_dit_sha256": sha(dit), "verified_qkv_tensors": count,
        "decoder_tensors_sha256": tensors_sha256(decoder),
        "decoder_source_sha256": sha(diffusers / "vae/diffusion_pytorch_model.safetensors")
    }, indent=2) + "\n")
    print("Prepared 52 exact QKV permutations and upstream decoder layout", flush=True)


def run(prepared, output, checkpoint=None, dit_mode="stream"):
    import mlx.core as mx
    from PIL import Image
    from minimax_h3_mlx.ph3_image import denoise_image, SAMPLE_SIGMAS
    from minimax_h3_mlx.ph3_image_text import PH3ImageTextEncoder
    from minimax_h3_mlx.ph3_image_vae import load_image_vae, decode_to_uint8
    from minimax_h3_mlx.load import load_dit
    from minimax_h3_mlx.dit_stream import StreamPolicy
    assert (prepared / "preparation.json").is_file()
    case = json.loads((Path(__file__).resolve().parents[1] / "assets/independent-metal-highres-benchmark.json").read_text())["artwork_case"]
    w, h, seed, prompt = (case[k] for k in ("width", "height", "seed", "prompt"))
    assert tuple(SAMPLE_SIGMAS) == (1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0)
    output.mkdir()
    metrics = {"width": w, "height": h, "seed": seed, "steps": 8, "mlx": mx.__version__}
    start = phase = time.perf_counter()
    encoder = PH3ImageTextEncoder(prepared, load_vision=False, verbose=False)
    cond, tags = encoder.encode(prompt)
    mx.eval(cond)
    metrics["text_seconds"] = time.perf_counter() - phase
    del encoder
    gc.collect()
    mx.clear_cache()
    print("Text stage finished", flush=True)
    phase = time.perf_counter()
    policy = StreamPolicy(pipeline=True) if dit_mode == "stream" else None
    dit = load_dit(checkpoint or prepared / "dit-interleaved.safetensors", verbose=True, stream=policy)
    metrics["dit_load_seconds"] = time.perf_counter() - phase
    metrics["stream_policy"] = policy.describe() if policy else None
    metrics["dit_mode"] = dit_mode
    metrics["quantization"] = json.loads((checkpoint / "quant_config.json").read_text()) if checkpoint and (checkpoint / "quant_config.json").is_file() else None
    phase = time.perf_counter()
    try:
        latents = denoise_image(dit, cond, tags, h, w, seed=seed, verbose=True)
        mx.eval(latents)
    finally:
        if policy:
            dit.streamer.close()
    metrics["denoise_seconds"] = time.perf_counter() - phase
    metrics["step_seconds"] = list(denoise_image.last_step_seconds)
    assert len(metrics["step_seconds"]) == 8
    del dit, cond, tags
    gc.collect()
    mx.clear_cache()
    phase = time.perf_counter()
    vae = load_image_vae(prepared / "vae/decoder.safetensors",
                         json.loads((prepared / "vae/config.json").read_text()))
    im = Image.fromarray(decode_to_uint8(vae, latents))
    assert im.size == (w, h)
    im.save(output / "image.png")
    metrics["decode_seconds"] = time.perf_counter() - phase
    metrics["elapsed_seconds"] = time.perf_counter() - start
    metrics["peak_mlx_allocation_bytes"] = mx.get_peak_memory()
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("model_root", type=Path)
    p.add_argument("prepared", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--dit-mode", choices=("stream", "resident"), default="stream")
    p.add_argument("--checkpoint", type=Path, help="compatible prequantized MLX checkpoint directory")
    args = p.parse_args()
    up, model, prepared, out = (x.resolve() for x in (args.upstream, args.model_root, args.prepared, args.output))
    def git(*a):
        return subprocess.check_output(["git", "-C", str(up), *a], text=True).strip()
    assert git("rev-parse", "HEAD") == REV and not git("status", "--porcelain", "--untracked-files=no")
    sys.path.insert(0, str(up))
    if args.prepare:
        prepare(up, model, prepared)
    else:
        run(prepared, out, args.checkpoint.resolve() if args.checkpoint else None, args.dit_mode)


if __name__ == "__main__":
    main()
