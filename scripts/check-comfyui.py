#!/usr/bin/env python3
"""Exercise the installed native node through a real ComfyUI API server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("comfy",type=Path)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--width",type=int,default=416)
    p.add_argument("--height",type=int,default=608)
    p.add_argument("--preset",default="q4-fast")
    p.add_argument("--prompt-file",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--registration-only",action="store_true")
    p.add_argument("--ksampler",action="store_true")
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--sampler",choices=("euler","heun","dpmpp_2m"),default="euler")
    p.add_argument("--standard-lora",action="store_true")
    p.add_argument("--stock-clip",action="store_true",help="Use standard CLIPTextEncode and paired LoraLoader with native text socket")
    p.add_argument("--stock-decode",action="store_true",help="Use ordinary VAEDecode with native decode-only VAE")
    p.add_argument("--split",type=int,help="Split Euler schedule at this step using two KSamplerAdvanced nodes")
    p.add_argument("--lora",nargs=2,action="append",default=[],metavar=("FILE","STRENGTH"))
    a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    models=a.model_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="p-image-comfy-qa-") as d:
        root=Path(d);(root/"custom_nodes").mkdir()
        (root/"custom_nodes/p_image_metal").symlink_to(ROOT)
        (root/"models/loras").mkdir(parents=True)
        for i,(file,strength) in enumerate(a.lora):
            (root/"models/loras"/f"adapter-{i}.safetensors").symlink_to(Path(file).resolve())
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        url=f"http://127.0.0.1:{port}"
        def request(path,data=None):
            r=urllib.request.Request(url+path,data=None if data is None else json.dumps(data).encode(),
                                    headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(r,timeout=15) as f:return json.load(f)
        env={**os.environ,"P_IMAGE_METAL_BIN":str(ROOT/"target/release/p-image-oss-metal")}
        # These paths describe a single direct child, not the several
        # independent grandchildren of a Comfy graph.
        for key in ("AI_RUNTIME_METAL_REPORT","AI_RUNTIME_REQUEST_REPORT"):
            env.pop(key,None)
        with (out/"comfy.log").open("wb") as log:
            proc=subprocess.Popen([sys.executable,str(a.comfy.resolve()/"main.py"),"--base-directory",str(root),
                "--output-directory",str(out),"--listen","127.0.0.1","--port",str(port),"--cpu",
                "--disable-all-custom-nodes","--whitelist-custom-nodes","p_image_metal"],env=env,
                stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(90):
                    if proc.poll() is not None: raise RuntimeError("ComfyUI failed to start")
                    try: info=request("/object_info");break
                    except OSError:time.sleep(1)
                else:raise RuntimeError("ComfyUI startup failed")
                assert info["PImageMetalGenerate"]["output"]==["IMAGE"]
                assert info["PImageMetalLoRA"]["output"]==["P_IMAGE_METAL_LORAS"]
                assert info["PImageMetalGenerate"]["input"]["optional"]["loras"][0]=="P_IMAGE_METAL_LORAS"
                if a.lora:
                    choices=info["PImageMetalLoRA"]["input"]["required"]["lora_name"][0]
                    assert all(f"adapter-{i}.safetensors" in choices for i in range(len(a.lora)))
                for name,kind in [("PImageMetalModel","MODEL"),("PImageMetalTextEncode","CONDITIONING"),("PImageMetalEmptyLatent","LATENT"),("PImageMetalDecode","IMAGE")]:
                    assert info[name]["output"]==[kind]
                print("Node registered",flush=True)
                if a.registration_only:return
                if a.ksampler:
                    g=json.loads((ROOT/"comfyui_p_image_metal/workflows/ksampler-api.json").read_text())
                    g["1"]["inputs"].update(model_dir=str(models),preset=a.preset)
                    g["6"]["inputs"]["model_dir"]=str(models)
                    g["4"]["inputs"].update(width=a.width,height=a.height,batch_size=a.count)
                    g["5"]["inputs"].update(seed=a.seed,steps=a.steps,sampler_name=a.sampler)
                    if a.prompt_file:g["3"]["inputs"]["prompt"]=a.prompt_file.read_text()
                    first=7
                else:
                    g=json.loads((ROOT/"comfyui_p_image_metal/workflows/generate-api.json").read_text())
                    g["1"]["inputs"].update(model_dir=str(models),width=a.width,height=a.height,seed=a.seed,preset=a.preset,batch_count=a.count)
                    if a.prompt_file:g["1"]["inputs"]["prompt"]=a.prompt_file.read_text()
                    first=3
                if a.standard_lora:
                    assert a.ksampler
                    previous="1"
                    for i,(file,strength) in enumerate(a.lora):
                        node=str(first+i)
                        g[node]={"class_type":"LoraLoaderModelOnly","inputs":{"model":[previous,0],"lora_name":f"adapter-{i}.safetensors","strength_model":float(strength)}}
                        previous=node
                    g["5"]["inputs"]["model"]=[previous,0]
                else:
                    for i,(file,strength) in enumerate(a.lora):
                        node=str(first+i)
                        inputs={"lora_name":f"adapter-{i}.safetensors","strength":float(strength)}
                        if i:inputs["previous"]=[str(first+i-1),0]
                        g[node]={"class_type":"PImageMetalLoRA","inputs":inputs}
                        g["1"]["inputs"]["loras"]=[node,0]
                if a.split is not None:
                    assert a.ksampler and 0<a.split<a.steps
                    k=g["5"]["inputs"]
                    base={**k,"noise_seed":k["seed"]}
                    base.pop("seed");base.pop("denoise")
                    g["5"]={"class_type":"KSamplerAdvanced","inputs":dict(base,add_noise="enable",start_at_step=0,end_at_step=a.split,return_with_leftover_noise="enable")}
                    g["200"]={"class_type":"KSamplerAdvanced","inputs":dict(base,add_noise="disable",start_at_step=a.split,end_at_step=a.steps,return_with_leftover_noise="disable",latent_image=["5",0])}
                    g["6"]["inputs"]["samples"]=["200",0]
                if a.stock_clip:
                    assert a.ksampler
                    g["202"]={"class_type":"PImageMetalCLIPLoader","inputs":{"model_dir":str(models)}}
                    clip=["202",0]
                    if a.standard_lora:
                        for i in range(len(a.lora)):
                            node=g[str(first+i)]
                            node["class_type"]="LoraLoader"
                            node["inputs"].update(clip=clip,strength_clip=0.)
                            clip=[str(first+i),1]
                    g["3"]={"class_type":"CLIPTextEncode","inputs":{"text":g["3"]["inputs"]["prompt"],"clip":clip}}
                if a.stock_decode:
                    assert a.ksampler
                    g["201"]={"class_type":"PImageMetalVAELoader","inputs":{"model_dir":str(models)}}
                    g["6"]={"class_type":"VAEDecode","inputs":{"samples":g["6"]["inputs"]["samples"],"vae":["201",0]}}
                (out/"graph.json").write_text(json.dumps(g,indent=2))
                pid=request("/prompt",{"prompt":g})["prompt_id"]
                while True:
                    if proc.poll() is not None:raise RuntimeError("ComfyUI exited")
                    try:
                        history=request("/history/"+pid).get(pid)
                    except (TimeoutError,ConnectionError):
                        time.sleep(1)
                        continue
                    if history:
                        (out/"history.json").write_text(json.dumps(history,indent=2))
                        assert history["status"]["status_str"]=="success",history["status"]
                        entries=history["outputs"]["2"]["images"]
                        assert len(entries)==a.count
                        for entry in entries:
                            with Image.open(out/entry["subfolder"]/entry["filename"]) as im:
                                assert im.size==(a.width,a.height)
                                print(entry["filename"],hashlib.sha256(im.convert("RGB").tobytes()).hexdigest(),flush=True)
                        print("PASS",flush=True);break
                    time.sleep(1)
            finally:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=="__main__":main()
