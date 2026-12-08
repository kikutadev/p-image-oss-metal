#!/usr/bin/env python3
"""Measure a native Metal speed/memory configuration on the external 8MP case."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

CONFIGS = {
    "bf16": ["--preset", "bf16"],
    "q4-fast": ["--preset", "q4-fast"],
    "bf16-speed": ["--model", "bf16", "--profile", "fast", "--resident-blocks", "4",
                   "--vae-precision", "half8", "--vae-batch", "16", "--vae-overlap", "64"],
    "bf16-reuse": ["--preset", "bf16-reuse"],
    "q4-low-memory": ["--preset", "q4-low-memory"],
}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metal", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("reference_png", type=Path)
    p.add_argument("compare", type=Path)
    p.add_argument("configuration", choices=CONFIGS)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    binary, model, reference, compare, out = (v.resolve() for v in
        (a.metal, a.model, a.reference_png, a.compare, a.output))
    repo = Path(__file__).resolve().parents[1]
    case = json.loads((repo / "assets/independent-metal-highres-benchmark.json").read_text())["artwork_case"]
    w, h, seed, prompt = (case[k] for k in ("width", "height", "seed", "prompt"))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("P_IMAGE_", "H3_"))}
    env.update(P_IMAGE_MODEL_DIR=str(model), P_IMAGE_GALLERY_DIR=str(out / "gallery"))
    out.mkdir()
    def snapshot(phase):
        with (out / "context.txt").open("a") as f:
            f.write(phase + "\n")
            for cmd in (["date", "-u"], ["sw_vers"], ["sysctl", "-n", "hw.model", "hw.memsize"],
                        ["memory_pressure", "-Q"], ["sysctl", "vm.swapusage"]):
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    config = CONFIGS[a.configuration]
    result = {"configuration": a.configuration, "options": config, "binary_sha256": digest(binary),
              "reference_sha256": digest(reference), "width": w, "height": h, "seed": seed}
    snapshot("before")
    img = out / "image.png"
    with (out / "render.json").open("wb") as stdout, (out / "render.log").open("wb") as stderr:
        code = subprocess.run(["/usr/bin/time", "-l", str(binary), "generate", prompt,
                              *config, "--size", f"{w}x{h}", "--seed", str(seed), "-o", str(img),
                              "--json"], env=env, stdout=stdout, stderr=stderr).returncode
    snapshot("after")
    log = (out / "render.log").read_text(errors="replace")
    result.update(exit_code=code, artifact_present=img.is_file() and img.stat().st_size > 0)
    for key, pattern in (("elapsed_seconds", r"([\d.]+)\s+real"),
                         ("peak_rss_bytes", r"(\d+)\s+maximum resident set size"),
                         ("peak_footprint_bytes", r"(\d+)\s+peak memory footprint")):
        match = re.findall(pattern, log)
        if match:
            result[key] = float(match[-1]) if key == "elapsed_seconds" else int(match[-1])
    def save():
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    save()
    if code or not result["artifact_present"]:
        raise SystemExit(code or 1)
    metrics = json.loads((out / "render.json").read_text())
    assert (metrics["width"], metrics["height"], metrics["seed"], metrics["steps"]) == (w, h, seed, 8)
    for key in ("output", "gallery_id"):
        metrics.pop(key, None)
    result["render"] = metrics
    result["image_sha256"] = digest(img)
    quality = json.loads(subprocess.check_output([str(compare), str(reference), str(img)], text=True))
    assert (quality["width"], quality["height"]) == (w, h)
    result["quality_vs_bf16"] = quality
    result["qualified_render"] = True
    save()
    print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
