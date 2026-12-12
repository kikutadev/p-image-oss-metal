"""Interrupt a predictor when its child stops reading a large request."""
import os,sys,time
from pathlib import Path
from unittest.mock import patch
comfy=Path(sys.argv[1]).resolve()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
from comfyui_p_image_metal.predictor import Predictor,model_management
class Cancelled(Exception):pass
child="import sys,time;sys.stdout.buffer.write(b'ready\\n');sys.stdout.flush();time.sleep(60)"
# The actual OS pipe, not a mocked select or write.
p=Predictor([sys.executable,"-c",child])
pid=None
start=None
def interrupt():
    if start is not None and time.monotonic()-start>.35:raise Cancelled()
try:
    with patch.object(model_management,"throw_exception_if_processing_interrupted",interrupt):
        with p.session():
            pid=p.child.pid
            assert not os.get_blocking(p.child.stdin.fileno())
            assert not os.get_blocking(p.child.stdout.fileno())
            start=time.monotonic()
            writer=p._write if hasattr(p,"_write") else p.write
            writer(b"x"*(8*1024*1024))
except Cancelled:pass
else:raise AssertionError("stalled child did not cancel")
assert p.child is None and time.monotonic()-start<8
try:os.kill(pid,0)
except ProcessLookupError:pass
else:raise AssertionError("child not reaped")
assert all(c is None for c in p.contexts)
print("PASS real stalled pipe interruption and child reaping")
