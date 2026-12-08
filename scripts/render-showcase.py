#!/usr/bin/env python3
"""Render the README/social PNG from the recorded same-Q4 benchmark.

Requires Pillow. Uses system Arial on macOS, or set SHOWCASE_FONT_DIR to
a directory containing Arial.ttf and Arial Bold.ttf.
"""
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
q = json.loads((ROOT / "assets/external-q4-benchmark.json").read_text())
m = json.loads((ROOT / "assets/metal-speed-8mp-benchmark.json").read_text())["runs"]
base, fast, low = q["phosphene"]["stream"], m["q4-fast"], m["q4-low-memory"]
assert fast["image_sha256"] == low["image_sha256"]
assert q["resolution"] == [3456, 2304] and q["steps"] == 8

W, H = 1600, 900
im = Image.new("RGB", (W, H))
d = ImageDraw.Draw(im)
for y in range(H):
    t = y / H
    d.line((0, y, W, y), fill=(int(15-5*t), int(29-10*t), int(43-12*t)))
FONT_DIR = Path(os.environ.get("SHOWCASE_FONT_DIR", "/System/Library/Fonts/Supplemental"))
white, muted, teal, dim = "#F3F8FF", "#B0C2D2", "#83F2D2", "#506779"

def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("Arial Bold.ttf" if bold else "Arial.ttf")), size)

def text(x, y, s, size, color=white, bold=False, anchor="lt"):
    f = font(size, bold)
    bounds = d.textbbox((x, y), s, font=f, anchor=anchor)
    assert bounds[0] >= 0 and bounds[1] >= 0 and bounds[2] <= W and bounds[3] <= H, (s, bounds)
    d.text((x, y), s, font=f, fill=color, anchor=anchor)

# Header: title and platform, with a schematic tiled-compute mark.
d.rounded_rectangle((66, 48, 77, 212), radius=5, fill=teal)
text(99, 49, "P-Image-OSS Metal", 83, bold=True)
text(102, 148, "Native Rust / Metal image generation for Apple silicon", 34, muted)
text(102, 196, "No MLX or PyTorch runtime dependency", 23, muted)
for i in range(5):
    for j in range(5):
        x, y = 1428+i*21, 52+j*21
        color = teal if (i,j) in {(0,0),(1,1),(2,2),(3,3),(4,4),(2,1),(3,2),(4,3)} else "#304858"
        d.rounded_rectangle((x,y,x+16,y+16),radius=2,fill=color)
text(1530, 172, "8 MP", 49, bold=True, anchor="rt")
text(1530, 225, "3456 × 2304", 22, muted, anchor="rt")
d.line((66, 263, 1534, 263), fill="#3E5668", width=2)

text(74, 281, "SAME Q4 G64 DiT WEIGHTS", 22, muted, True)
text(1526, 281, "M1 Max · 32 GiB · 8 steps", 22, muted, anchor="rt")
d.line((800, 332, 800, 668), fill="#344B5E", width=2)

def comparison(x, end, key, unit, label, precision):
    b, f = base[key], fast[key]
    if key == "peak_footprint_bytes":
        b, f = b / 2**30, f / 2**30
    change = round(100 * (1 - f/b))
    text(x, 329, f"{change}%", 116, teal, True)
    text(x, 453, label, 34, white, True)
    for name, value, y, color in [
        ("Phosphene / MLX Stream", b, 518, "#7C93A8"),
        ("Metal Q4 Fast", f, 600, teal),
    ]:
        value_label = f"{value:.{precision}f} {unit}"
        text(x, y, name, 24, muted if y==518 else white, y==600)
        text(end, y, value_label, 27, color, True, anchor="rt")
        d.rounded_rectangle((x, y+36, end, y+52), radius=8, fill="#2C4254")
        d.rounded_rectangle((x, y+36, x+round((end-x)*value/b), y+52), radius=8, fill=color)

comparison(74, 754, "peak_footprint_bytes", "GiB", "less peak physical memory", 2)
comparison(846, 1526, "elapsed_seconds", "s", "less generation time", 1)

# The second preset is shown separately, not conflated with the Fast timing.
d.rounded_rectangle((66, 699, 1534, 815), radius=17, fill="#163B3A", outline="#376663", width=2)
text(95, 719, "2.39 GiB", 66, teal, True)
text(441, 721, "Q4 Low Memory", 31, white, True)
text(441, 765, "Same PNG as Q4 Fast · " + f"{low['elapsed_seconds']:.1f} s", 27, muted)
text(1502, 738, "MIT", 41, white, True, anchor="rt")
text(1502, 783, "Source code", 22, muted, anchor="rt")
text(74, 836, "Single runs, separate sessions; text encoder and VAE arithmetic differ.", 21, muted)
text(1526, 836, "github.com/kikutadev/p-image-oss-metal", 21, muted, anchor="rt")
out = ROOT / "assets/showcase/hero.png"
out.parent.mkdir(parents=True, exist_ok=True)
im.save(out, optimize=True)
print(out.relative_to(ROOT), im.size)
