#!/usr/bin/env python3
"""Render the README hero from measured Q4 benchmark results.

Requires Pillow and Arial fonts (SHOWCASE_FONT_DIR overrides the default).
"""
import json
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
q = json.loads((ROOT / "assets/external-q4-benchmark.json").read_text())
m = json.loads((ROOT / "assets/metal-speed-8mp-benchmark.json").read_text())["runs"]
base, fast = q["phosphene"]["stream"], m["q4-fast"]
assert q["resolution"] == [3456, 2304] and q["steps"] == 8

W, H = 1600, 640
im = Image.new("RGB", (W, H), "#101922")
d = ImageDraw.Draw(im)
fonts = Path(os.environ.get("SHOWCASE_FONT_DIR", "/System/Library/Fonts/Supplemental"))
white, mint, muted = "#F6F8FA", "#85EDCE", "#A1B1C1"

def text(x, y, s, size, color=white, bold=False, anchor="lt"):
    f = ImageFont.truetype(str(fonts / ("Arial Bold.ttf" if bold else "Arial.ttf")), size)
    box = d.textbbox((x, y), s, font=f, anchor=anchor)
    assert 0 <= box[0] <= box[2] <= W and 0 <= box[1] <= box[3] <= H, (s, box)
    d.text((x, y), s, font=f, fill=color, anchor=anchor)

# One title, two numbers, a single line of comparison context.
text(80, 67, "P-Image-OSS", 76, bold=True)
title_width = d.textlength("P-Image-OSS", font=ImageFont.truetype(str(fonts / "Arial Bold.ttf"), 76))
text(80 + round(title_width) + 22, 67, "Metal", 76, mint, True)
text(1520, 91, "Rust / Apple silicon", 28, muted, anchor="rt")
d.line((80, 183, 1520, 183), fill="#344450", width=2)

def metric(x, key, label):
    ratio = fast[key] / base[key]
    text(x, 216, f"−{round(100 * (1-ratio))}%", 164, mint, True)
    text(x+8, 402, label, 42, white, True)
    # The track is the external baseline; fill is the measured Metal ratio.
    d.rounded_rectangle((x+8, 475, x+648, 487), radius=6, fill="#42535F")
    d.rounded_rectangle((x+8, 475, x+8+round(640*ratio), 487), radius=6, fill=mint)

metric(80, "peak_footprint_bytes", "Peak memory")
metric(850, "elapsed_seconds", "Generation time")
d.line((800, 225, 800, 495), fill="#344450", width=2)
text(800, 568, "8 MP  ·  Same Q4 DiT  ·  Metal Fast vs Phosphene MLX Stream", 29, muted, anchor="mt")
out = ROOT / "assets/showcase/hero.png"
im.save(out, optimize=True)
print(out.relative_to(ROOT), im.size)
