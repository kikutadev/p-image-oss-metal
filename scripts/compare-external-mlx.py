#!/usr/bin/env python3
"""Measure the unchanged Anionex MLX stages and native Metal under one workload.

Run with the external checkout's Python environment. No upstream code edits,
custom kernels, or internal MLX runner. The stage entrypoints avoid downloading
the unrelated H3 model manifest solely to pass the upstream CLI's file checks.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REV = "31d2ad6b62c1b1f791e635faac114c2416ecf7c4"
FILES = {
    "diffusion_models/p-image-oss_bf16.safetensors": (40468411160, "822f43d454a6139b16c976ad8854ece1914f38800f28fbd117759ca973739026"),
    "text_encoders/p-image-oss_text_encoder_bf16.safetensors": (9138027824, "ae0c83cb35207dcc0a81361768094a5d1e3f92d1a95b8ff75a0328dfefbbc3d8"),
    "vae/p-image-oss_vae_bf16.safetensors": (5559036680, "a1f2a7a98d0f2d1e761656fc5701dd43d7cf46d1bbdaa5d866a3e961e97487d7"),
}
INT8_FILES = {
    "diffusion_models/p-image-oss_int8_convrot.safetensors": (21213068840, "b156fd4fe9d169e58cb2b07f9594ec740ff8f0e052d62b009e6dd034de5865e7"),
    "text_encoders/p-image-oss_text_encoder_int8_convrot.safetensors": (5120870504, "fb42c9ff0597e61729475d0b48b69b591ffe06d0b442a79dde22b14fadbe1c0f"),
    "vae/p-image-oss_vae_bf16.safetensors": FILES["vae/p-image-oss_vae_bf16.safetensors"],
}
SIGMAS = "1.0,0.984753,0.967905,0.951688,0.925372,0.881923,0.810083,0.528718,0.0"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("upstream", type=Path)
    ap.add_argument("model_root", type=Path, help="directory containing source/comfy and source/diffusers")
    ap.add_argument("metal", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--precision", choices=("bf16", "int8"), default="bf16")
    ap.add_argument("--external-only", action="store_true", help="measure upstream without rerunning Metal")
    ap.add_argument("--check", action="store_true", help="validate inputs without inference")
    args = ap.parse_args()
    upstream, model, metal, output = (x.resolve() for x in (args.upstream, args.model_root, args.metal, args.output))
    def git(*a):
        return subprocess.check_output(["git", "-C", str(upstream), *a], text=True).strip()
    if git("rev-parse", "HEAD") != REV or git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Expected pinned, unmodified upstream source")
    import h3_image_mlx
    if not Path(h3_image_mlx.__file__).resolve().is_relative_to(upstream):
        raise SystemExit("Run with the pinned upstream Python environment")
    comfy, diffusers = model / "source/comfy", model / "source/diffusers"
    files = INT8_FILES if args.precision == "int8" else FILES
    for name, (size, _) in files.items():
        path = comfy / name
        if not path.is_file() or path.stat().st_size != size:
            raise SystemExit(f"Missing or incomplete publisher weight: {name}")
    if not (diffusers / "vae/config.json").is_file() or not (diffusers / "tokenizer/tokenizer.json").is_file():
        raise SystemExit("Missing publisher VAE config or tokenizer")
    if not metal.is_file() or not os.access(metal, os.X_OK):
        raise SystemExit("Missing Metal executable")
    if args.check:
        print("Pinned upstream, interpreter, component sizes and executable verified.")
        return
    output.mkdir()
    # Verify original publisher bytes once, outside timed inference.
    for name, (_, expected) in files.items():
        with (comfy / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise SystemExit(f"Publisher SHA-256 mismatch: {name}")
    repo = Path(__file__).resolve().parents[1]
    case = json.loads((repo / "assets/independent-metal-highres-benchmark.json").read_text())["artwork_case"]
    width, height, seed, prompt = (case[k] for k in ("width", "height", "seed", "prompt"))
    request = dict(prompt=prompt, models=str(diffusers), width=width, height=height,
                   seed=seed, references=[], backend="auto",
                   dit_mode="stream" if args.precision == "int8" else "auto", precision=args.precision)
    (output / "request.json").write_text(json.dumps(request))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("H3_", "P_IMAGE_"))}
    suffix = "int8_convrot" if args.precision == "int8" else "bf16"
    env.update(H3_TEXT=str(comfy / f"text_encoders/p-image-oss_text_encoder_{suffix}.safetensors"),
               H3_DIT=str(comfy / f"diffusion_models/p-image-oss_{suffix}.safetensors"),
               H3_VAE=str(comfy / "vae/p-image-oss_vae_bf16.safetensors"),
               H3_TOKENIZER=str(diffusers / "tokenizer/tokenizer.json"), H3_SIGMAS=SIGMAS)
    if args.precision == "int8":
        env.update(H3_ASYNC="1", H3_PREFETCH="1")
    records = {"precision": args.precision, "weight_sha256": {name: sha for name, (_, sha) in files.items()}}
    def run(label, cmd, environment, artifact):
        with (output / "context.txt").open("a") as context:
            context.write(label + "\n")
            for probe in (["memory_pressure", "-Q"], ["sysctl", "vm.swapusage"]):
                subprocess.run(probe, stdout=context, stderr=subprocess.STDOUT)
        before = time.monotonic()
        with (output / (label + ".stdout")).open("wb") as out, (output / (label + ".log")).open("wb") as err:
            code = subprocess.run(["/usr/bin/time", "-l", *cmd], stdout=out, stderr=err, env=environment).returncode
        elapsed = time.monotonic() - before
        log = (output / (label + ".log")).read_text(errors="replace")
        result = {"exit_code": code, "elapsed_seconds": elapsed, "artifact_present": artifact.is_file() and artifact.stat().st_size > 0}
        for key, pattern in (("peak_rss_bytes", r"(\d+)\s+maximum resident set size"),
                             ("peak_footprint_bytes", r"(\d+)\s+peak memory footprint")):
            matches = re.findall(pattern, log)
            if matches:
                result[key] = int(matches[-1])
        records[label] = result
        (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
        print(label, result, flush=True)
        return code == 0 and result["artifact_present"]
    with (output / "context.txt").open("w") as f:
        for cmd in (["sw_vers"], ["sysctl", "-n", "hw.model", "hw.memsize"],
                    ["memory_pressure", "-Q"], ["sysctl", "vm.swapusage"]):
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"Upstream {REV}\n")
        with metal.open("rb") as binary:
            f.write("Metal executable SHA-256 " + hashlib.file_digest(binary, "sha256").hexdigest() + "\n")
    began = time.monotonic()
    completed = all(run("mlx-" + stage, [sys.executable, "-m", "h3_image_mlx._stage", stage, str(output)], env, output / artifact)
                    for stage, artifact in (("text", "embedding.safetensors"), ("dit", "latent.safetensors"), ("vae", "image.png")))
    records["external_mlx"] = {"completed": completed, "elapsed_seconds": time.monotonic() - began}
    if completed:
        from PIL import Image
        with Image.open(output / "image.png") as im:
            if im.size != (width, height):
                raise SystemExit("Unexpected MLX output dimensions")
        for key in ("peak_rss_bytes", "peak_footprint_bytes"):
            if all(key in records["mlx-" + stage] for stage in ("text", "dit", "vae")):
                records["external_mlx"][key] = max(records["mlx-" + stage][key] for stage in ("text", "dit", "vae"))
    (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    if not completed:
        raise SystemExit("External MLX render failed; see stage log")
    if args.external_only:
        return
    metal_env = {k: v for k, v in env.items() if not k.startswith("H3_")}
    metal_env.update(P_IMAGE_MODEL_DIR=str(model), P_IMAGE_GALLERY_DIR=str(output / "gallery"))
    if not run("metal", [str(metal), "generate", prompt, "--preset", "q4-fast" if args.precision == "int8" else "bf16", "--size", f"{width}x{height}",
                         "--seed", str(seed), "-o", str(output / "metal.png"), "--json"], metal_env, output / "metal.png"):
        raise SystemExit("Metal render failed")
    with Image.open(output / "metal.png") as im:
        if im.size != (width, height):
            raise SystemExit("Unexpected Metal output dimensions")
    compare = repo / "target/release/examples/native_image_compare"
    if compare.is_file():
        with (output / "quality.json").open("wb") as f:
            subprocess.run([str(compare), str(output / "image.png"), str(output / "metal.png")], stdout=f, check=True)

if __name__ == "__main__":
    main()
