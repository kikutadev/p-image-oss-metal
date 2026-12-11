"""Native P-Image MODEL for standard ComfyUI joint-latent sampling."""
from pathlib import Path
from threading import Lock
import tempfile
import math

import numpy as np
import torch
from comfy import model_base,model_management,supported_models,utils,conds
from comfy.nested_tensor import NestedTensor
from comfy.patcher_extension import WrappersMP
from . import client,adapters
from .predictor import Predictor,patch_video,f32

KEY="p_image_metal"


class NativeDiffusion(torch.nn.Module):
    dtype=torch.float32


class NativeModel(model_base.BaseModel):
    def __init__(self,config,source,sigmas):
        super().__init__(config,model_base.ModelType.FLOW,device=torch.device("cpu"))
        self.diffusion_model=NativeDiffusion()
        self.native_source=source
        self.model_sampling.sigmas=torch.tensor(sigmas[-2::-1],dtype=torch.float32)
        self.active=None

    def extra_conds(self,**kwargs):
        if kwargs.get("p_image_source")!=self.native_source[0]:
            raise ValueError("Use P-Image Metal Text Encode from the same model directory")
        if any(kwargs.get(key) is not None for key in ("control","denoise_mask","minimax_keyframes","minimax_refs","noise_concat","area","mask")):
            raise ValueError("Native P-Image supports text conditioning without masks or controls")
        context=kwargs.get("cross_attn")
        if context is None:raise ValueError("Missing native P-Image conditioning")
        return {"c_crossattn":conds.CONDRegular(context)}

    def _apply_model(self,x,t,c_concat=None,c_crossattn=None,control=None,transformer_options=None,**kwargs):
        if self.active is None:raise RuntimeError("P-Image predictor session is not active")
        options=transformer_options or {}
        if control is not None or c_concat is not None or options.get("patches") or options.get("patches_replace") or kwargs:
            raise ValueError("Unsupported P-Image model modification")
        shapes=self.latent_shapes
        if shapes is None or len(shapes)!=2:
            raise ValueError("Use P-Image Metal Empty Latent (joint image/audio)")
        video,audio=utils.unpack_latents(x,shapes)
        if t.numel()!=video.shape[0] or c_crossattn is None or c_crossattn.shape[0]!=video.shape[0]:
            raise ValueError("Invalid P-Image batch/conditioning")
        outputs=[]
        for i,sigma in enumerate(t.detach().cpu().float().reshape(-1).tolist()):
            v,a=self.active.evaluate(video[i:i+1],audio[i:i+1],sigma,c_crossattn[i:i+1])
            outputs.append(utils.pack_latents([v,a])[0])
        return torch.cat(outputs,dim=0)


def check_patcher(patcher):
    if not isinstance(patcher.model,NativeModel):
        raise ValueError("Expected P-Image Metal MODEL")
    for name in ("patches","hook_patches","weight_wrapper_patches","injections","additional_models","object_patches"):
        if getattr(patcher,name,None):raise ValueError("Unsupported native model modification: "+name)
    if patcher.model_options.get("model_function_wrapper"):
        raise ValueError("Unsupported model function wrapper")
    for kind,groups in patcher.wrappers.items():
        if groups and (kind!=WrappersMP.OUTER_SAMPLE or set(groups)!={KEY}):
            raise ValueError("Unsupported P-Image MODEL wrapper")


def adapter_args(loras):
    result=[]
    if len(loras)>8:raise ValueError("At most eight LoRA adapters")
    for path,strength in loras:
        if not math.isfinite(strength):raise ValueError("Nonfinite LoRA strength")
        result.extend(["--lora",str(path),str(strength)])
    return result


def load_model(preset,models,loras):
    if preset not in client.PRESETS:raise ValueError("Unsupported P-Image preset")
    root=str(client.model_dir(models))
    source=(root,preset,tuple(loras))
    adapter_args(loras)
    exe=client.binary()
    cfg=supported_models.MiniMaxH3({"image_model":"minimax_h3","disable_unet_model_creation":True})
    cfg.sampling_settings={"shift":1.0,"multiplier":1000}
    cfg.set_inference_dtype(torch.float32,None,device=torch.device("cpu"))
    data=adapters.load_targets(root,preset)
    model=NativeModel(cfg,source,data["sigmas"])
    model.p_image_native_targets=data["targets"]
    model.p_image_native_aliases=data["aliases"]
    adapters.install_keys()
    adapters.install_strict_loader()
    # Native Metal owns the heavy allocations; Comfy's sampler holds only
    # the small joint latent and conditioning on CPU.
    patcher=adapters.NativePatcher(model,torch.device("cpu"),torch.device("cpu"))
    lock=Lock()
    def outer(executor,noise,latent_image,sampler,sigmas,denoise_mask=None,callback=None,disable_pbar=False,seed=None,latent_shapes=None):
        current=executor.class_obj.model_patcher
        check_patcher(current)
        if denoise_mask is not None:
            raise ValueError("P-Image masks are not supported")
        if getattr(getattr(sampler,"sampler_function",None),"__name__","")!="sample_euler":
            raise ValueError("Use Euler with the simple scheduler for native P-Image")
        levels=sigmas.detach().cpu().float().tolist()
        if not 2<=len(levels)<=9 or not 0<=levels[-1]<1 or any(not math.isfinite(v) or v<=0 or v>1 for v in levels[:-1]) or any(a<=b for a,b in zip(levels,levels[1:])):
            raise ValueError("P-Image requires 1–8 strictly descending Euler steps, ending at zero or a lower positive sigma")
        if latent_shapes is None or len(latent_shapes)!=2:
            raise ValueError("Expected joint image/audio LATENT")
        v,a=latent_shapes
        if len(v)!=5 or len(a)!=4 or tuple(v[1:3])!=(24,1) or tuple(a[1:])!=(32,2,2) or v[0]!=a[0]:
            raise ValueError("Invalid joint image/audio shapes")
        client.validate("latent",preset,v[-1]*16,v[-2]*16,0,v[0])
        if not lock.acquire(blocking=False):raise RuntimeError("Concurrent sampling of one P-Image MODEL is unsupported")
        try:
            model_management.unload_all_models()
            model_management.soft_empty_cache()
            with adapters.effective_loras(current) as effective:
                command=[str(exe),"predict-server",root,preset,*adapter_args(effective)]
                with Predictor(command).session() as active:
                    model.active=active
                    return executor(noise,latent_image,sampler,sigmas,denoise_mask,callback,disable_pbar,seed,latent_shapes=latent_shapes)
        finally:
            model.active=None
            lock.release()
    patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE,KEY,outer)
    return patcher


def encode(model,prompt):
    check_patcher(model)
    if not prompt.strip() or len(prompt.encode("utf-8"))>16384:raise ValueError("Enter a prompt up to 16 KiB")
    root=Path(model.model.native_source[0])/"source/diffusers"
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    with tempfile.TemporaryDirectory(prefix="p-image-condition-") as d:
        folder=Path(d);out=folder/"text.f32"
        client.run([str(client.binary()),"condition",str(root),prompt,str(out)],folder/"condition.log",
                   model_management.throw_exception_if_processing_interrupted,lambda *_:None,1,
                   extra_env={"P_IMAGE_TEXT_PREFETCH":"1"})
        raw=np.fromfile(out,dtype="<f4")
        if raw.size%5120 or not 5120<=raw.size<=1024*5120 or not np.isfinite(raw).all():
            raise RuntimeError("Invalid native text context")
        return [[torch.from_numpy(raw.reshape(1,-1,5120)),{"p_image_source":str(Path(model.model.native_source[0]))}]]


def empty_latent(width,height,batch_size=1):
    client.validate("latent","q4-fast",width,height,0,batch_size)
    return {"samples":NestedTensor((torch.zeros((batch_size,24,1,height//16,width//16)),
                                    torch.zeros((batch_size,32,2,2))))}


def decode(latent,models,interrupt,progress):
    from PIL import Image
    samples=latent["samples"]
    if samples.is_nested:
        samples=samples.unbind()[0]
    if samples.ndim!=5 or samples.shape[1:3]!=(24,1) or not 1<=samples.shape[0]<=8:
        raise ValueError("Expected P-Image single-frame video latent")
    h,w=samples.shape[-2:]
    client.validate("decode","q4-fast",w*16,h*16,0,samples.shape[0])
    root=client.model_dir(models)/"source/diffusers/vae"
    images=[]
    with tempfile.TemporaryDirectory(prefix="p-image-decode-") as d:
        folder=Path(d)
        command=[str(client.binary()),"decode-batch",str(root/"diffusion_pytorch_model.safetensors"),
                 str(root/"config.json"),str(w*16),str(h*16)]
        outputs=[]
        for i in range(samples.shape[0]):
            raw=folder/f"{i}.f32";out=folder/f"{i}.png"
            values=f32(patch_video(samples[i:i+1]))
            if not np.isfinite(values).all():raise ValueError("Nonfinite P-Image latent")
            values.tofile(raw)
            command.extend((str(raw),str(out)))
            outputs.append(out)
        client.run(command,folder/"decode.log",interrupt,progress,len(outputs),
                   extra_env={"P_IMAGE_VAE_PREFETCH":"1","P_IMAGE_VAE_HALF":"8","P_IMAGE_VAE_BATCH":"4","P_IMAGE_VAE_OVERLAP":"64"})
        for out in outputs:
            with Image.open(out) as im:
                if im.size!=(w*16,h*16):raise RuntimeError("Unexpected native decoded geometry")
                images.append(np.asarray(im.convert("RGB"),dtype=np.float32)/255.)
    return torch.from_numpy(np.stack(images))
