"""Sampling-scoped resident subprocess, with bounded binary IO."""
import contextlib
import json
import logging
import os
import select
import subprocess
import tempfile

import numpy as np
import torch
from comfy import model_management
from . import client


def patch_video(video):
    b,c,t,h,w=video.shape
    if (b,c,t)!=(1,24,1) or h%2 or w%2:
        raise ValueError("Expected one P-Image video latent [1,24,1,H,W], even H/W")
    return video.reshape(1,24,1,h//2,2,w//2,2).permute(0,2,3,5,1,4,6).contiguous().reshape(-1,96)


def unpatch_video(rows,h,w):
    return rows.reshape(1,1,h//2,w//2,24,2,2).permute(0,4,1,2,5,3,6).contiguous().reshape(1,24,1,h,w)


def patch_audio(audio):
    if tuple(audio.shape)!=(1,32,2,2):
        raise ValueError("Expected P-Image audio latent [1,32,2,2]")
    return audio[0].permute(1,2,0).contiguous().reshape(4,32)


def unpatch_audio(rows):
    return rows.reshape(2,2,32).permute(2,0,1).unsqueeze(0).contiguous()


def f32(tensor):
    return tensor.detach().cpu().float().contiguous().numpy().astype("<f4",copy=False)


class Predictor:
    def __init__(self,command):
        self.command=command
        self.child=None
        self.contexts=[]

    @contextlib.contextmanager
    def session(self):
        if self.child is not None:
            raise RuntimeError("Concurrent P-Image predictor session")
        self.contexts.clear()
        with tempfile.TemporaryFile() as log:
            self.child=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=log,bufsize=0,env=client.child_env())
            try:
                os.set_blocking(self.child.stdin.fileno(), False)
                os.set_blocking(self.child.stdout.fileno(), False)
                if self.read(6)!=b"ready\n":
                    raise RuntimeError("P-Image predictor startup failed")
                yield self
            except (EOFError,BrokenPipeError,RuntimeError) as exc:
                if self.child.poll() is not None or isinstance(exc,(EOFError,BrokenPipeError)):
                    log.seek(0)
                    raise RuntimeError("P-Image predictor failed: "+log.read().decode(errors="replace")[-8192:]) from exc
                raise
            finally:
                child,self.child=self.child,None
                self.contexts.clear()
                try:child.stdin.close()
                except BrokenPipeError:pass
                try:child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill();child.wait()
                child.stdout.close()
                if child.returncode==0:
                    log.seek(0)
                    diagnostics=log.read().decode(errors="replace").strip()
                    if diagnostics:
                        logging.info("P-Image Metal predictor: %s",diagnostics[-8192:])

    def read(self,size):
        result=bytearray(size)
        view=memoryview(result)
        fd=self.child.stdout.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([fd],[],[],0.25)[0]:
                try:
                    n=os.readv(fd,[view[:65536]])
                except BlockingIOError:
                    continue
                if not n:raise EOFError("Predictor closed stdout")
                view=view[n:]
        return result

    def write(self,data):
        view=memoryview(data).cast("B")
        fd=self.child.stdin.fileno()
        while view:
            model_management.throw_exception_if_processing_interrupted()
            if select.select([],[fd],[],0.25)[1]:
                try:
                    n=os.write(fd,view[:65536])
                except BlockingIOError:
                    continue
                if not n:raise EOFError("Predictor closed stdin")
                view=view[n:]

    def evaluate(self,video,audio,sigma,context):
        if self.child is None:raise RuntimeError("P-Image predictor session is not active")
        h,w=video.shape[-2:]
        if not 4<=h<=512 or not 4<=w<=512 or h*w*256>2912**2 or not np.isfinite(sigma) or not 0<sigma<=1:
            raise ValueError("Invalid P-Image prediction geometry/sigma")
        if context.ndim!=3 or context.shape[0]!=1 or context.shape[2]!=5120 or not 1<=context.shape[1]<=1024:
            raise ValueError("Invalid P-Image text context")
        arrays=[f32(patch_video(video)),f32(patch_audio(audio)),f32(context)]
        if not all(np.isfinite(a).all() for a in arrays):raise ValueError("Nonfinite P-Image predictor input")
        # Same round-to-nearest-even BF16 words as Rust read_context.
        # Compare the actual native key: distinct F32 inputs can collapse
        # to the same BF16 tensor, so F32 equality cannot mirror its LRU.
        words=arrays[2].view("<u4")
        key=((words+np.uint32(0x7fff)+(words>>16&1))>>16).astype("<u2")
        if np.any((key&0x7f80)==0x7f80):
            raise ValueError("P-Image context outside BF16 range")
        slot=next((i for i,previous in enumerate(self.contexts) if np.array_equal(previous,key)),None)
        self.write(json.dumps(dict(width=w*16,height=h*16,tokens=context.shape[1],sigma=float(sigma),context_slot=slot,context_bf16=True),allow_nan=False).encode()+b"\n")
        for a in arrays[:2]:self.write(a)
        if slot is None:self.write(key)
        raw=self.read((24*h*w+128)*4)
        out=np.frombuffer(raw,dtype="<f4")
        if not np.isfinite(out).all():raise RuntimeError("Nonfinite native prediction")
        if slot is None:
            self.contexts.insert(0,key)
            del self.contexts[2:]
        else:self.contexts.insert(0,self.contexts.pop(slot))
        out=torch.from_numpy(out)
        return unpatch_video(out[:-128],h,w).to(video.device),unpatch_audio(out[-128:]).to(audio.device)
