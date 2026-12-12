#!/usr/bin/env python3
"""Exercise real ComfyUI KSampler and joint-latent contracts without GPU work."""
import contextlib
import json
import subprocess
from pathlib import Path
import sys
from unittest.mock import patch

comfy=Path(sys.argv[1]).resolve()
sys.argv=[sys.argv[0],"--cpu"]
sys.path[:0]=[str(comfy),str(Path(__file__).resolve().parents[1])]
import comfy.options
comfy.options.enable_args_parsing()
import torch
import nodes
from comfy import utils,sd
from safetensors.torch import load_file
from comfyui_p_image_metal import adapters
from comfyui_p_image_metal import native_model as n
from comfyui_p_image_metal.predictor import patch_video,unpatch_video,patch_audio,unpatch_audio

v=torch.arange(24*8*12,dtype=torch.float32).reshape(1,24,1,8,12)
a=torch.arange(128,dtype=torch.float32).reshape(1,32,2,2)
assert torch.equal(v,unpatch_video(patch_video(v),8,12))
assert torch.equal(a,unpatch_audio(patch_audio(a)))
# Independent scalar layout checks, not only an inverse roundtrip.
assert patch_video(v)[0,4:8].tolist()==[96,97,108,109]
assert patch_video(v)[1,:4].tolist()==[2,3,14,15]
assert patch_audio(a)[2,:4].tolist()==[2,6,10,14]

calls=[]
class Fake:
    def __init__(self,command):self.command=command
    @contextlib.contextmanager
    def session(self):yield self
    def evaluate(self,video,audio,sigma,context):
        calls.append((video.clone(),audio.clone(),sigma))
        return torch.ones_like(video)*0.25,torch.ones_like(audio)*0.75

with patch.object(n,"Predictor",Fake):
    model=n.load_model("q4-fast","",())
    with patch.object(n,"source_identity",return_value=("changed",)):
        try:n.check_patcher(model)
        except ValueError as e:assert "reload MODEL" in str(e)
        else:raise AssertionError("stale MODEL accepted")
    ctx=[[torch.zeros(1,3,5120),{"p_image_source":model.model.native_text_source}]]
    latent=n.empty_latent(128,192)
    result=nodes.common_ksampler(model,42,2,1.0,"euler","simple",ctx,ctx,latent)[0]
    assert len(calls)==2,calls
    assert abs(calls[0][2]-1.)<1e-7 and abs(calls[1][2]-float(model.model.model_sampling.sigmas[-5]))<1e-6
    # Audio is updated and carried across Euler steps, not silently regenerated.
    sigma=calls[1][2]
    torch.testing.assert_close(calls[1][1],sigma*calls[0][1]+(1-sigma)*0.75)
    video,audio=result["samples"].unbind()
    torch.testing.assert_close(video,torch.full_like(video,0.25))
    torch.testing.assert_close(audio,torch.full_like(audio,0.75))
    assert model.model.active is None
    # A flow partial sample is normalized by Comfy at the split point.
    # Resume without new noise and compare every evaluated stream, not just
    # the final constant x0 returned by the fake predictor.
    calls.clear()
    full=nodes.common_ksampler(model,42,4,1.0,"euler","simple",ctx,ctx,latent)[0]
    expected=list(calls);calls.clear()
    first=nodes.common_ksampler(model,42,4,1.0,"euler","simple",ctx,ctx,latent,last_step=2)[0]
    split=nodes.common_ksampler(model,42,4,1.0,"euler","simple",ctx,ctx,first,disable_noise=True,start_step=2)[0]
    assert len(calls)==len(expected)==4
    for before,after in zip(expected,calls):
        assert before[2]==after[2]
        for x,y in zip(before[:2],after[:2]):torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)
    for x,y in zip(full["samples"].unbind(),split["samples"].unbind()):torch.testing.assert_close(x,y)
    calls.clear()
    batched=nodes.common_ksampler(model,42,2,1.0,"euler","simple",ctx,ctx,n.empty_latent(128,192,2))[0]
    assert len(calls)==4
    assert not torch.equal(calls[0][0],calls[1][0])
    assert not torch.equal(calls[0][1],calls[1][1])
    assert [tuple(x.shape) for x in batched["samples"].unbind()]==[(2,24,1,12,8),(2,32,2,2)]
    for bad in (torch.ones(1,24,1,12,8),
                n.NestedTensor((torch.zeros(1,24,1,12,8),torch.zeros(1,32,2,3)))):
        try:nodes.common_ksampler(model,42,2,1.0,"euler","simple",ctx,ctx,{"samples":bad})
        except ValueError as e:assert "joint" in str(e)
        else:raise AssertionError("malformed joint latent accepted")
    stock_empty=nodes.common_ksampler(model,42,2,1.0,"euler","simple",ctx,ctx,{"samples":torch.zeros(1,24,1,12,8)})[0]
    assert [tuple(x.shape) for x in stock_empty["samples"].unbind()]==[(1,24,1,12,8),(1,32,2,2)]
    assert model.model.active is None
    print("PASS joint batch, split/resume trajectory on both streams")
    # Constant x0 is an analytic solution for both image and audio:
    # x(sigma) = sigma * x(1) + (1-sigma) * x0.
    for sampler,expected_calls in [("heun",5),("dpmpp_2m",3)]:
        calls.clear()
        result=nodes.common_ksampler(model,42,3,1.0,sampler,"simple",ctx,ctx,latent)[0]
        assert len(calls)==expected_calls,(sampler,calls)
        first_v,first_a,_=calls[0]
        for v,a,sigma in calls:
            torch.testing.assert_close(v,sigma*first_v+(1-sigma)*.25,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(a,sigma*first_a+(1-sigma)*.75,rtol=1e-5,atol=1e-6)
        video,audio=result["samples"].unbind()
        torch.testing.assert_close(video,torch.full_like(video,.25))
        torch.testing.assert_close(audio,torch.full_like(audio,.75))
        assert model.model.active is None
        print("PASS",sampler,expected_calls,"joint evaluations and analytic trajectory")
    try:nodes.common_ksampler(model,42,2,1.0,"euler_ancestral","simple",ctx,ctx,latent)
    except ValueError as e:assert "Euler" in str(e)
    else:raise AssertionError("Unsupported sampler was accepted")
print("PASS: layout, real KSampler schedule, joint audio trajectory, output, cleanup, sampler rejection")


# The standard decode socket calls exactly the same implementation.
from comfyui_p_image_metal.nodes import PImageMetalVAELoader,PImageMetalDecode
with patch.object(n,"decode",return_value=torch.ones(2,192,128,3)*.5) as native_decode:
    vae=PImageMetalVAELoader().load("")[0]
    latent=n.empty_latent(128,192,2)
    standard=nodes.VAEDecode().decode(vae,latent)[0]
    direct=PImageMetalDecode().decode(latent,"")[0]
    assert torch.equal(standard,direct)
    assert torch.equal(native_decode.call_args_list[0].args[0]["samples"],latent["samples"].unbind()[0])
    with patch.object(n.client,"model_signatures",return_value=("changed",)):
        try:vae.decode(latent["samples"])
        except ValueError as e:assert "reload VAE" in str(e)
        else:raise AssertionError("stale VAE accepted")
    for method in (vae.encode,vae.decode_tiled):
        try:method(None)
        except ValueError:pass
        else:raise AssertionError("unsupported VAE operation accepted")
print("PASS standard VAEDecode socket, shared decoder and explicit unsupported operations")

# The native child returns F32 values, not PNG bytes; use a fractional
# level that cannot be represented by an 8-bit image.
import numpy as np
with patch.object(n.client,"run") as run:
    def fake_decode(command,*args,**kwargs):
        assert command[1]=="decode-batch-f32"
        for i,(src,out) in enumerate(zip(command[6::2],command[7::2])):
            assert np.fromfile(src,dtype="<f4").size==24*8*12
            np.full((192,128,3),0.12345+i*.25,dtype="<f4").tofile(out)
    run.side_effect=fake_decode
    actual=n.decode(n.empty_latent(128,192,2),"",lambda:None,lambda *_:None)
    assert actual.shape==(2,192,128,3) and torch.all(actual[0]==0.12345) and torch.all(actual[1]==0.37345)
    for invalid in (b"",bytes(192*128*3*4+1),np.full((192,128,3),np.nan,dtype="<f4").tobytes()):
        def bad_decode(command,*args,**kwargs):
            for out in command[7::2]:Path(out).write_bytes(invalid)
        run.side_effect=bad_decode
        try:n.decode(n.empty_latent(128,192,2),"",lambda:None,lambda *_:None)
        except RuntimeError:pass
        else:raise AssertionError("invalid native IMAGE accepted")
print("PASS native F32 socket without PNG quantization")

# Ordinary CLIPTextEncode is routed to the same native conditioning pipeline.
from comfyui_p_image_metal.nodes import PImageMetalCLIPLoader
from comfyui_p_image_metal import native_text
with patch.object(native_text.client,"run") as run:
    def fake_text(command,*args,**kwargs):
        Path(command[4]).write_bytes(bytes(5120*4))
    run.side_effect=fake_text
    clip=PImageMetalCLIPLoader().load("")[0]
    cond=nodes.CLIPTextEncode().encode(clip,"quiet forest")[0]
    direct=n.encode(model,"quiet forest")
    assert torch.equal(cond[0][0],direct[0][0])
    assert cond[0][1]==direct[0][1]
    assert cond[0][1]["p_image_source"]==model.model.native_text_source
    try:nodes.CLIPSetLastLayer().set_last_layer(clip,-2)
    except ValueError:pass
    else:raise AssertionError("unsupported layer selection accepted")
print("PASS standard CLIPTextEncode and native text signature")
# Shared storage is legal for clone-local factors, but safetensors export
# requires disjoint storage. Independent tensors remain borrowed.
import tempfile
from safetensors.torch import save_file
shared=torch.arange(12,dtype=torch.float32).reshape(3,4)
independent=torch.ones(2)
packed=adapters.export_tensors({"a":shared,"b":shared,"c":independent})
assert packed["a"].data_ptr()==shared.data_ptr()
assert packed["b"].data_ptr()!=shared.data_ptr()
assert packed["c"].data_ptr()==independent.data_ptr()
with tempfile.TemporaryDirectory() as tmp:
    file=Path(tmp)/"factors.safetensors";save_file(packed,str(file))
    assert all(torch.equal(v,load_file(str(file))[k]) for k,v in packed.items())
print("PASS shared factor export and borrowed independent storage")

# Standard Comfy LoRA loader, using real community weights. All exported
# factors must survive native format validation and clone isolation.
root=Path(__file__).resolve().parents[1]
model=n.load_model("q4-fast","",())
file=root/"models/lora-seedream/Seedreamstyle_H3_Resume_6K.safetensors"
if file.is_file():
    weights=load_file(str(file))
    clip=PImageMetalCLIPLoader().load("")[0]
    with_clip,returned=sd.load_lora_for_models(model,clip,weights,.65,0.)
    assert returned is clip and with_clip.get_attachment(adapters.KEY)
    try:sd.load_lora_for_models(model,clip,weights,.65,.1)
    except ValueError:pass
    else:raise AssertionError("unsupported text LoRA accepted")

    # Reject partial application before Comfy can discard unknown keys.
    first=next(k for k in weights if k.endswith(".lora_down.weight"))
    stem=first.removesuffix(".lora_down.weight")
    for invalid in (
        dict(weights, unexpected=torch.ones(1)),
        {k:v for k,v in weights.items() if k!=stem+".lora_up.weight"},
        dict(weights, **{model.model.p_image_native_aliases[stem]+".lora_down.weight":weights[first]}),
    ):
        try:sd.load_lora_for_models(model,None,invalid,0.65,0.)
        except ValueError:pass
        else:raise AssertionError("Partial or duplicate LoRA accepted")
    active,_=sd.load_lora_for_models(model,None,weights,0.65,0.)
    zero,_=sd.load_lora_for_models(model,None,weights,0.,0.)
    assert not model.get_attachment(adapters.KEY)
    assert not zero.get_attachment(adapters.KEY)
    groups=active.get_attachment(adapters.KEY)
    assert len(groups)==1 and len(groups[0][2])==600
    clone=active.clone()
    assert clone.get_attachment(adapters.KEY)==groups
    assert not model.clone_has_same_weights(active)
    with adapters.effective_loras(active) as loras:
        assert len(loras)==1 and loras[0][1]==0.65
        checkpoint=Path(model.model.native_source[0])/"dit-q4"
        proc=subprocess.run([str(n.client.binary()),"inspect-lora",str(checkpoint),loras[0][0]],
                            capture_output=True,check=True)
        report=json.loads(proc.stdout)
        assert report["targets"]==200 and report["ranks"]==[16]
        exported=load_file(loras[0][0])
        aliases=model.model.p_image_native_aliases
        for key,tensor in weights.items():
            stem,suffix=key.rsplit(".",1) if key.endswith(".alpha") else (key.rsplit(".",2)[0], ".".join(key.rsplit(".",2)[1:]))
            name=aliases[stem]+"."+suffix
            assert torch.equal(exported[name],tensor),key
    assert not Path(loras[0][0]).exists()
    print("PASS: actual rank-16 standard loader, 600 tensors exact, zero/clone isolation, native preflight and cleanup")
else:
    print("SKIP: local real community LoRA fixture not installed")


# High-rank publisher adapter includes both core and token-refiner projections.
# CPU-only exact conversion check; do not recommend applying this already-merged
# adapter a second time for art.
file=root/"models/lora-publisher/loras/p-image-oss_lora_bf16.safetensors"
if file.is_file():
    import gc
    for key in ("weights","exported","active","zero","clone","groups"):
        globals().pop(key,None)
    gc.collect()
    from safetensors import safe_open
    weights=load_file(str(file))
    active,_=sd.load_lora_for_models(model,None,weights,0.5,0.)
    groups=active.get_attachment(adapters.KEY)
    assert len(groups)==1 and len(groups[0][2])==624
    with adapters.effective_loras(active) as loras:
        checkpoint=Path(model.model.native_source[0])/"dit-q4"
        proc=subprocess.run([str(n.client.binary()),"inspect-lora",str(checkpoint),loras[0][0]],
                            capture_output=True,check=True)
        report=json.loads(proc.stdout)
        assert report["targets"]==208 and report["refiner_targets"]==8 and report["ranks"]==[128,384],report
        with safe_open(loras[0][0],framework="pt",device="cpu") as exported:
            for key,value in weights.items():
                stem=key.removesuffix(".alpha") if key.endswith(".alpha") else key.rsplit(".",2)[0]
                suffix=".alpha" if key.endswith(".alpha") else (".lora_down.weight" if key.endswith(".lora_A.weight") else ".lora_up.weight")
                assert torch.equal(exported.get_tensor(model.model.p_image_native_aliases[stem]+suffix),value),key
    print("PASS: publisher rank-128/384, 624 exact tensors, 208 targets including 8 refiner")
else:
    print("SKIP: local publisher adapter not installed")
