"""Verify client framing, mutation, invalid inputs and session reset on CPU."""
import sys
from pathlib import Path
comfy=Path(sys.argv[1]).resolve()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
import torch
from comfyui_p_image_metal.predictor import Predictor

child=r"""
import sys,json
r=sys.stdin.buffer;w=sys.stdout.buffer
cache=[]
w.write(b"ready\n");w.flush()
while line:=r.readline():
 h=json.loads(line);n=(24*h["width"]*h["height"]//256+128)*4
 data=r.read(n)
 assert h["context_bf16"]
 slot=h["context_slot"]
 if slot is None:
  ctx=r.read(h["tokens"]*5120*2)
  cache.insert(0,ctx);del cache[2:]
 else:
  assert len(cache[slot])==h["tokens"]*5120*2
  cache.insert(0,cache.pop(slot))
 w.write(data);w.flush()
"""
p=Predictor([sys.executable,"-c",child])
v=torch.arange(24*8*8,dtype=torch.float32).reshape(1,24,1,8,8)
a=torch.arange(128,dtype=torch.float32).reshape(1,32,2,2)
c=torch.zeros(1,2,5120)
sent=[]
write=p.write
def record(data):
 sent.append(memoryview(data).nbytes)
 write(data)
p.write=record
for _ in range(2):
 with p.session():
  for ctx,expected in [(c,4),(c.clone(),3),(c+1,4),(c+1,3),(c+1.00001,3),(c,3)]:
   start=len(sent)
   x,y=p.evaluate(v,a,.8,ctx)
   assert torch.equal(v,x) and torch.equal(a,y)
   assert len(sent)-start==expected
   if expected==4:assert sent[-1]==ctx.numel()*2
  c[0,0,0]=3
  start=len(sent);p.evaluate(v,a,.8,c);assert len(sent)-start==4
  c[0,0,0]=0
  start=len(sent);p.evaluate(v,a,.8,c);assert len(sent)-start==3
  start=len(sent)
  try:p.evaluate(v,a,.8,c+float("nan"))
  except ValueError:pass
  else:raise AssertionError("nonfinite context accepted")
  assert len(sent)==start
 assert not p.contexts and p.child is None
print("PASS: exact repeated-context suppression, changed/mutated inputs, no partial invalid frame, fresh-session reset")
