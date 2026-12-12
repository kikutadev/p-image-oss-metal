"""Real stitched RGB precision, batch parity and prior PNG compatibility."""
import argparse,os,subprocess,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("baseline");p.add_argument("candidate");p.add_argument("vae",type=Path)
p.add_argument("--width",type=int,default=768);p.add_argument("--height",type=int,default=1024)
a=p.parse_args()
env={**os.environ,"P_IMAGE_VAE_PREFETCH":"1","P_IMAGE_VAE_HALF":"8","P_IMAGE_VAE_BATCH":"4","P_IMAGE_VAE_OVERLAP":"64"}
env.pop("AI_RUNTIME_METAL_REPORT",None)
rng=np.random.default_rng(1234)
def run(exe,mode,pairs):
    args=[exe,mode,str(a.vae/"diffusion_pytorch_model.safetensors"),str(a.vae/"config.json"),str(a.width),str(a.height)]
    args.extend(str(v) for pair in pairs for v in pair)
    r=subprocess.run(args,env=env,capture_output=True,text=True)
    assert r.returncode==0,r.stderr[-3000:]
with tempfile.TemporaryDirectory() as d:
    d=Path(d);pairs=[]
    for i in range(2):
        src=d/f"{i}.f32";rng.normal(0,.6,size=24*a.width*a.height//256).astype("<f4").tofile(src)
        pairs.append((src,d/f"{i}-raw.f32"))
    run(a.candidate,"decode-batch-f32",pairs)
    for i,(src,out) in enumerate(pairs):
        single=d/f"{i}-single.f32";old=d/f"{i}-old.png";new=d/f"{i}-new.png"
        run(a.candidate,"decode-batch-f32",[(src,single)])
        run(a.baseline,"decode-batch",[(src,old)])
        run(a.candidate,"decode-batch",[(src,new)])
        raw=np.fromfile(out,dtype="<f4").reshape(a.height,a.width,3)
        assert np.array_equal(raw,np.fromfile(single,dtype="<f4").reshape(raw.shape))
        assert np.isfinite(raw).all() and raw.min()>=0 and raw.max()<=1
        assert np.array_equal(np.array(Image.open(old)),np.array(Image.open(new)))
        assert np.array_equal(np.floor(raw*255+.5).astype(np.uint8),np.array(Image.open(old)))
        fraction=np.count_nonzero(raw*255!=np.rint(raw*255))/raw.size
        assert fraction>.1
        print("image",i,"fractional 8-bit levels",fraction,flush=True)
    print("PASS prior PNG, float batch/single and rounded float parity")
