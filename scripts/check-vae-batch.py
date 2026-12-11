#!/usr/bin/env python3
"""Real native layer-major VAE batch versus independent single-image decodes."""
import argparse,hashlib,json,os,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument("baseline");p.add_argument("candidate");p.add_argument("vae",type=Path);p.add_argument("report",type=Path)
p.add_argument("--width",type=int,default=768);p.add_argument("--height",type=int,default=1024)
a=p.parse_args()
env={**os.environ,"P_IMAGE_VAE_PREFETCH":"1","P_IMAGE_VAE_HALF":"8","P_IMAGE_VAE_BATCH":"4","P_IMAGE_VAE_OVERLAP":"64"}
# Avoid competing child writes to a single broker report.
env.pop("AI_RUNTIME_METAL_REPORT",None)
rng=np.random.default_rng(312)
with tempfile.TemporaryDirectory() as d:
    d=Path(d);paths=[]
    for i in range(2):
        path=d/f"{i}.f32"
        rng.normal(0,.6,size=24*a.width*a.height//256).astype("<f4").tofile(path);paths.append(path)
    rows=[]
    for j,mode in enumerate(("separate","batch","batch","separate")):
        outputs=[d/f"{j}-{i}.png" for i in range(2)]
        weights=str(a.vae/"diffusion_pytorch_model.safetensors");config=str(a.vae/"config.json")
        w,h=str(a.width),str(a.height)
        t=time.monotonic()
        commands=([[a.baseline,"decode",weights,config,str(x),w,h,str(y)] for x,y in zip(paths,outputs)]
                  if mode=="separate" else [[a.candidate,"decode-batch",weights,config,w,h,*[str(v) for pair in zip(paths,outputs) for v in pair]]])
        for cmd in commands:
            proc=subprocess.run(cmd,env=env,capture_output=True,text=True)
            assert proc.returncode==0,proc.stderr[-2000:]
        elapsed=time.monotonic()-t
        hashes=[hashlib.sha256(Image.open(path).convert("RGB").tobytes()).hexdigest() for path in outputs]
        row=dict(mode=mode,seconds=elapsed,hashes=hashes);rows.append(row);print(row,flush=True)
    assert all(row["hashes"]==rows[0]["hashes"] for row in rows)
    assert rows[0]["hashes"][0]!=rows[0]["hashes"][1]
    a.report.write_text(json.dumps(rows,indent=2)+"\n")
    print("PASS independent images and exact RGB batch")
