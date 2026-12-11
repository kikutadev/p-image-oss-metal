#!/usr/bin/env python3
"""Compare repeated real Metal x0 predictions with fresh workers, both streams."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("binary",type=Path)
    parser.add_argument("models",type=Path)
    parser.add_argument("--lora",nargs=2,action="append",default=[])
    a=parser.parse_args()
    command=[str(a.binary.resolve()),"predict-server",str(a.models.resolve()),"q4-fast"]
    for f,s in a.lora:command.extend(["--lora",str(Path(f).resolve()),s])
    rng=np.random.default_rng(123)
    frames=[]
    for w,h,nt,sigma in [(128,128,3,1.),(128,128,3,.925372),(128,128,4,.81),(128,160,4,.528718),(128,160,4,.528718)]:
        video=rng.standard_normal(24*w*h//256,dtype=np.float32).astype("<f4")
        audio=rng.standard_normal(128,dtype=np.float32).astype("<f4")
        ctx=rng.standard_normal(nt*5120,dtype=np.float32).astype("<f4")
        frames.append((json.dumps(dict(width=w,height=h,tokens=nt,sigma=sigma)).encode()+b"\n"+video.tobytes()+audio.tobytes()+ctx.tobytes(),(video.size+audio.size)*4))
    def run(batch):
        start=time.monotonic()
        with tempfile.TemporaryFile() as log:
            p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
            try:
                assert p.stdout.read(6)==b"ready\n"
                outputs=[]
                for frame,size in batch:
                    t=time.monotonic()
                    p.stdin.write(frame);p.stdin.flush()
                    response=p.stdout.read(size)
                    assert len(response)==size
                    assert np.isfinite(np.frombuffer(response,dtype="<f4")).all()
                    outputs.append((response,time.monotonic()-t))
                p.stdin.close()
                assert p.wait()==0
                log.seek(0);diagnostics=log.read().decode(errors="replace")
                return outputs,diagnostics,time.monotonic()-start
            finally:
                if p.poll() is None:p.kill();p.wait()
                p.stdout.close()
    fresh=[]
    for f in frames:
        out,_,elapsed=run([f]);fresh.append((out[0][0],out[0][1],elapsed))
    reused,log,total=run(frames)
    for i,((expected,seconds,wall),(actual,reuse)) in enumerate(zip(fresh,reused)):
        assert expected==actual,f"frame {i} changed"
        print(json.dumps(dict(frame=i,video_sha256=hashlib.sha256(actual[:-512]).hexdigest(),audio_sha256=hashlib.sha256(actual[-512:]).hexdigest(),fresh_seconds=seconds,reuse_seconds=reuse,fresh_wall=wall)),flush=True)
    assert "reused predictor workspaces: 2" in log,log[-2000:]
    print(json.dumps(dict(reuse_wall=total,fresh_wall=sum(v[2] for v in fresh),exact=True)),flush=True)
if __name__=="__main__":main()
