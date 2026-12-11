"""Native render-batch bridge. No model weights are loaded into PyTorch."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
PRESETS = ("q4-fast", "q4-low-memory", "bf16")

def binary():
    configured = os.environ.get("P_IMAGE_METAL_BIN")
    candidate = Path(configured).expanduser() if configured else ROOT / "target/release/p-image-oss-metal"
    if not configured and not candidate.is_file():
        installed = shutil.which("p-image-oss-metal")
        if installed:
            candidate = Path(installed)
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise RuntimeError("Build/install p-image-oss-metal or set P_IMAGE_METAL_BIN")
    return candidate.resolve()

def model_dir(value):
    return Path(value.strip() or os.environ.get("P_IMAGE_MODEL_DIR") or
                Path.home() / "Library/Application Support/P-Image-OSS-Metal/models").expanduser().resolve()

def file_signature(path):
    path=Path(path).resolve(strict=True)
    stat=path.stat()
    return str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


def checkpoint_path(root,preset):
    root=Path(root)
    if preset not in PRESETS:raise ValueError("Unsupported P-Image preset")
    return root/"source/comfy/diffusion_models/p-image-oss_bf16.safetensors" if preset=="bf16" else root/"dit-q4"


def model_signatures(models,preset=None,*,text=False,vae=False):
    """Stat exactly the files each graph consumes, including indexed shards."""
    root=model_dir(models)
    paths=[binary()]
    if preset is not None:
        checkpoint=checkpoint_path(root,preset)
        if preset=="bf16":
            paths.append(checkpoint)
        else:
            index=checkpoint/"model.safetensors.index.json"
            shards=set(json.loads(index.read_text())["weight_map"].values())
            if not shards or any(Path(name).name!=name or not name.endswith(".safetensors") for name in shards):
                raise ValueError("Invalid P-Image Q4 shard index")
            paths.extend((checkpoint/"config.json",checkpoint/"quant_config.json",index))
            paths.extend(checkpoint/name for name in sorted(shards))
    components=root/"source/diffusers"
    if text:
        paths.extend(components/name for name in (
            "tokenizer/tokenizer.json","text_encoder/config.json",
            "text_encoder/model.safetensors.index.json",
            "text_encoder/model-00001-of-00002.safetensors","text_encoder/model-00002-of-00002.safetensors",
            "text_connector/config.json","text_connector/diffusion_pytorch_model.safetensors"))
    if vae:
        paths.extend(components/name for name in ("vae/config.json","vae/diffusion_pytorch_model.safetensors"))
    return tuple(file_signature(path) for path in paths)


def validate(prompt, preset, width, height, seed, count):
    if not prompt.strip() or len(prompt.encode("utf-8")) > 16384:
        raise ValueError("Enter a prompt up to 16 KiB")
    if preset not in PRESETS:
        raise ValueError("Unsupported P-Image preset")
    if not all(64 <= n <= 8192 and n % 32 == 0 for n in (width, height)) or width*height > 2912**2:
        raise ValueError("Dimensions must be multiples of 32; maximum 2912² pixels")
    if not 1 <= count <= 8 or not 0 <= seed <= 2**64-count:
        raise ValueError("Invalid batch count or seed range")
    if width*height*count > 16*1024*1024:
        raise ValueError("IMAGE batch exceeds 16 Mi pixels")

def child_env():
    return {k:v for k,v in os.environ.items() if not k.startswith("P_IMAGE_")}

def run(command, logfile, interrupt, progress, total, *, extra_env=None):
    interrupt()
    with logfile.open("wb") as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True, env={**child_env(),**(extra_env or {})})
        offset, pending, done = 0, b"", 0
        try:
            while True:
                interrupt()
                with logfile.open("rb") as reader:
                    reader.seek(offset)
                    pending += reader.read()
                    offset = reader.tell()
                lines = pending.split(b"\n")
                pending = lines.pop()
                for line in lines:
                    if re.match(rb"decoded \d+/\d+$",line):
                        done=int(line.split()[1].split(b"/")[0]);progress(min(done,total),total)
                    if re.match(rb"denoise \d+/8:", line):
                        done += 1
                        progress(min(done,total),total)
                try:
                    result = child.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=3)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
                finally:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
    if result:
        with logfile.open("rb") as reader:
            reader.seek(max(0, logfile.stat().st_size-8192))
            raise RuntimeError("P-Image Metal failed: " + reader.read().decode(errors="replace"))
    progress(total,total)

def manifest(root, prompt, width, height, seed, count):
    return [dict(prompt=prompt,width=width,height=height,seed=seed+i,
                 output=str(root/f"{i}.png")) for i in range(count)]

def generate(prompt, preset, width, height, seed, count, models, interrupt, progress, loras=()):
    import numpy as np
    from PIL import Image
    import torch
    validate(prompt,preset,width,height,seed,count)
    exe=binary()
    root=model_dir(models)
    with tempfile.TemporaryDirectory(prefix="p-image-metal-comfy-") as tmp:
        tmp=Path(tmp)
        entries=manifest(tmp,prompt,width,height,seed,count)
        request=tmp/"manifest.json"
        payload=json.dumps(entries,ensure_ascii=False).encode("utf-8")
        if len(payload)>65536:
            raise ValueError("Batch manifest exceeds 64 KiB; shorten prompt or reduce batch count")
        request.write_bytes(payload)
        command=[str(exe),"generate-batch",str(request),"--preset",preset,"--model-dir",str(root)]
        if len(loras)>8:
            raise ValueError("At most eight LoRA adapters")
        for path,strength in loras:
            if not math.isfinite(strength):
                raise ValueError("Nonfinite LoRA strength")
            command.extend(["--lora",str(path),str(strength)])
        run(command,tmp/"render.log",interrupt,progress,8*count)
        images=[]
        for entry in entries:
            with Image.open(entry["output"]) as im:
                if im.size != (width,height):
                    raise RuntimeError("Unexpected native image geometry")
                images.append(np.asarray(im.convert("RGB"),dtype=np.float32)/255.0)
        return torch.from_numpy(np.stack(images))
