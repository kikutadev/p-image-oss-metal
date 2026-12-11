#!/usr/bin/env python3
"""Real Metal regression: omitted consecutive contexts vs complete wire frames."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

exe,models=map(lambda x:str(Path(x).resolve()),sys.argv[1:3])
rng=np.random.default_rng(81)
ctx=[rng.standard_normal(37*5120,dtype=np.float32).tobytes() for _ in range(2)]
frames=[(i,rng.standard_normal(24*8*8+128,dtype=np.float32).tobytes()) for i in (0,0,1,1,0,0)]
def run(reuse):
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen([exe,"predict-server",models,"q4-fast"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            assert p.stdout.read(6)==b"ready\n"
            result=[];prev=None
            for i,latent in frames:
                skip=reuse and prev==i
                header=dict(width=128,height=128,tokens=37,sigma=.81,reuse_context=skip)
                p.stdin.write(json.dumps(header).encode()+b"\n"+latent+(b"" if skip else ctx[i]))
                p.stdin.flush()
                data=p.stdout.read(len(latent));assert len(data)==len(latent)
                assert np.isfinite(np.frombuffer(data,dtype="<f4")).all()
                result.append(data);prev=i
            p.stdin.close();assert p.wait()==0
            log.seek(0);return result,log.read().decode()
        finally:
            if p.poll() is None:p.kill();p.wait()
            p.stdout.close()
full,_=run(False)
short,log=run(True)
assert full==short
assert "omitted context bytes: 2273280" in log,log[-2000:]
print("PASS: six joint predictions exact, three omitted 757760-byte contexts, 2273280 bytes saved")
