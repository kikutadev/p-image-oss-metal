#!/usr/bin/env python3
"""Render the README hero from the matched Q4 benchmark (requires Pillow)."""
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
q = json.loads((ROOT / "assets/external-q4-benchmark.json").read_text())
m = json.loads((ROOT / "assets/metal-speed-8mp-benchmark.json").read_text())["runs"]
base, fast = q["phosphene"]["stream"], m["q4-fast"]
assert q["resolution"] == [3456, 2304] and q["steps"] == 8
W, H = 1600, 690
im = Image.new("RGB", (W, H), "#101922")
d = ImageDraw.Draw(im)
fonts = Path(os.environ.get("SHOWCASE_FONT_DIR", "/System/Library/Fonts/Supplemental"))
white, mint, muted, gray = "#F6F8FA", "#85EDCE", "#A1B1C1", "#8196A9"

def font(size, bold=False):
    return ImageFont.truetype(str(fonts / ("Arial Bold.ttf" if bold else "Arial.ttf")), size)

def text(x, y, s, size, color=white, bold=False, anchor="lt"):
    f = font(size, bold)
    box = d.textbbox((x, y), s, font=f, anchor=anchor)
    assert 0 <= box[0] <= box[2] <= W and 0 <= box[1] <= box[3] <= H, (s, box)
    d.text((x, y), s, font=f, fill=color, anchor=anchor)

text(64, 48, "P-Image-OSS", 70, bold=True)
text(64 + round(d.textlength("P-Image-OSS", font=font(70, True))) + 20,
     48, "Metal", 70, mint, True)
text(1536, 77, "Rust / Apple silicon", 29, muted, anchor="rt")
d.line((64, 144, 1536, 144), fill="#344450", width=2)

def metric(x, key, label, unit, divisor, precision):
    width = 694
    b, f = base[key] / divisor, fast[key] / divisor
    text(x, 180, label, 35, white, True)
    text(x+width, 173, f"−{round(100*(1-f/b))}%", 70, mint, True, "rt")
    for name, value, y, color in [
        ("Phosphene MLX · Q4 Stream", b, 299, gray),
        ("Metal · Q4 Fast", f, 447, mint),
    ]:
        text(x, y, name, 31, white if color == mint else muted, color == mint)
        text(x+width, y-2, f"{value:.{precision}f} {unit}", 37, color, True, "rt")
        d.rounded_rectangle((x, y+58, x+width, y+85), radius=6, fill="#263744")
        d.rounded_rectangle((x, y+58, x+round(width*value/b), y+85), radius=6, fill=color)

metric(64, "peak_footprint_bytes", "Peak physical memory", "GiB", 2**30, 2)
metric(842, "elapsed_seconds", "Generation time", "s", 1, 1)
d.line((800, 178, 800, 559), fill="#344450", width=2)
text(800, 616, "8 MP  ·  M1 Max  ·  Same Q4 G64 DiT weights", 29, muted, anchor="mt")
out = ROOT / "assets/showcase/hero.png"
im.save(out, optimize=True)
print(out.relative_to(ROOT), im.size)
