"""Ordinary ComfyUI LoRA patches, stored on MODEL clones, never dense weights."""
import contextlib
import functools
import json
import math
from pathlib import Path
import subprocess
import tempfile
import uuid

import torch
from comfy import model_patcher
from safetensors.torch import save_file
from . import client

KEY="p_image_metal_lora_groups"


def load_targets(root,preset):
    root=Path(root)
    checkpoint=client.checkpoint_path(root,preset)
    result=subprocess.run([str(client.binary()),"lora-targets",str(checkpoint)],
                          capture_output=True,env=client.child_env(),check=False)
    if result.returncode:
        raise RuntimeError("P-Image model validation failed: "+result.stderr.decode(errors="replace")[-4096:])
    data=json.loads(result.stdout)
    sigmas=data.get("sigmas",[])
    if len(sigmas)!=9 or sigmas[0]!=1 or sigmas[-1]!=0 or any(not math.isfinite(s) for s in sigmas) or any(a<=b for a,b in zip(sigmas,sigmas[1:])):
        raise ValueError("Invalid native P-Image schedule; rebuild the Rust binary")
    if len(data["targets"])!=208 or not data["aliases"]:
        raise ValueError("Unsupported native P-Image projection layout")
    return data


def install_keys():
    from comfy import lora
    original=lora.model_lora_keys_unet
    if getattr(original,"_p_image_native_keys",False):return
    @functools.wraps(original)
    def discover(model,key_map=None):
        result=original(model,{} if key_map is None else key_map)
        for alias,stem in getattr(model,"p_image_native_aliases",{}).items():
            name="diffusion_model."+stem+".weight"
            if alias in result and result[alias]!=name:
                raise ValueError("Conflicting P-Image LoRA alias: "+alias)
            result[alias]=name
        return result
    discover._p_image_native_keys=True
    lora.model_lora_keys_unet=discover


def normalize_adapter(model,weights):
    aliases=model.p_image_native_aliases
    formats=((".lora_down.weight",".lora_up.weight"),
             (".lora_A.weight",".lora_B.weight"),
             (".lora_A.default.weight",".lora_B.default.weight"),
             (".lora_A",".lora_B"),
             (".lora.down.weight",".lora.up.weight"),
             ("_lora.down.weight","_lora.up.weight"),
             (".lora_linear_layer.down.weight",".lora_linear_layer.up.weight"))
    used=set();targets=set();canonical={}
    for key in weights:
        for down,up in formats:
            if not key.endswith(down):continue
            stem=key[:-len(down)]
            if stem not in aliases:
                raise ValueError("Unknown native LoRA target: "+stem)
            name="diffusion_model."+aliases[stem]+".weight"
            if name in targets:
                raise ValueError("Duplicate native LoRA target: "+stem)
            if stem+up not in weights:
                raise ValueError("Missing native LoRA up factor: "+stem)
            target=name.removesuffix(".weight")
            target=target.removeprefix('diffusion_model.')
            if aliases.get(target)!=aliases[stem]:
                raise ValueError("Invalid canonical native LoRA alias: "+target)
            targets.add(name);used.update((key,stem+up))
            canonical[target+".lora_down.weight"]=weights[key]
            canonical[target+".lora_up.weight"]=weights[stem+up]
            if stem+".alpha" in weights:
                alpha=weights[stem+".alpha"]
                if not isinstance(alpha,torch.Tensor) or alpha.numel()!=1 or alpha.is_complex() or not math.isfinite(float(alpha.item())):
                    raise ValueError("Invalid native LoRA alpha: "+stem)
                used.add(stem+".alpha")
                canonical[target+".alpha"]=alpha
            break
    if not targets or used!=set(weights):
        raise ValueError("Unsupported or orphan native LoRA tensors")
    return canonical,targets


def validate_raw_adapter(model,weights):
    return normalize_adapter(model,weights)[1]


def install_strict_loader():
    # Comfy normally logs unmatched tensors and applies a subset. For the
    # native MODEL, fail the entire load instead of reporting partial success.
    from comfy import sd
    original=sd.load_lora_for_models
    if getattr(original,"_p_image_native_strict",False):return
    @functools.wraps(original)
    def load(model,clip,lora,strength_model,strength_clip,*args,**kwargs):
        from .native_text import NativeTextEncoder
        native_clip=isinstance(clip,NativeTextEncoder)
        if native_clip and (model is None or not hasattr(model.model,"p_image_native_aliases")):
            raise ValueError("P-Image native CLIP requires P-Image native MODEL")
        if model is not None and hasattr(model.model,"p_image_native_aliases"):
            if clip is not None and strength_clip!=0:
                raise ValueError("P-Image native MODEL has no CLIP LoRA targets")
            if native_clip and clip.source!=model.model.native_text_source:
                raise ValueError("P-Image MODEL and CLIP text files differ")
            lora,targets=normalize_adapter(model.model,lora)
            prior=model.get_attachment(KEY) or ()
            result=original(model,None if native_clip else clip,lora,strength_model,strength_clip,*args,**kwargs)
            groups=result[0].get_attachment(KEY) or ()
            expected=len(prior)+int(strength_model!=0)
            if len(groups)!=expected or tuple(g[0] for g in groups[:len(prior)])!=tuple(g[0] for g in prior):
                raise ValueError("Native LoRA stack was not preserved or appended")
            if strength_model!=0:
                if any(groups[-1][0]==g[0] for g in prior):
                    raise ValueError("Native LoRA attachment identity was reused")
                accepted={k.removesuffix(".lora_down.weight")+".weight" for k in groups[-1][2] if k.endswith(".lora_down.weight")}
                accepted={"diffusion_model."+k for k in accepted}
                if accepted!=targets:
                    raise ValueError("Incomplete native LoRA mapping")
            return (result[0],clip) if native_clip else result
        return original(model,clip,lora,strength_model,strength_clip,*args,**kwargs)
    load._p_image_native_strict=True
    sd.load_lora_for_models=load


class NativePatcher(model_patcher.ModelPatcher):
    def clone_has_same_weights(self,clone,*args,**kwargs):
        if self.get_attachment(KEY) or clone.get_attachment(KEY):
            if self.patches_uuid!=clone.patches_uuid:return False
        return super().clone_has_same_weights(clone,*args,**kwargs)

    def add_patches(self,patches,strength_patch=1.0,strength_model=1.0):
        from comfy.weight_adapter.lora import LoRAAdapter
        if not math.isfinite(strength_patch) or strength_model!=1.0:
            raise ValueError("P-Image supports finite ordinary LoRA strength")
        tensors,accepted={},[]
        for name,patch in patches.items():
            if not isinstance(name,str) or not name.startswith("diffusion_model.") or not name.endswith(".weight"):
                raise ValueError("Unsupported P-Image LoRA target")
            stem=name.removeprefix("diffusion_model.").removesuffix(".weight")
            shape=self.model.p_image_native_targets.get(stem)
            if shape is None or type(patch) is not LoRAAdapter:
                raise ValueError("Unsupported P-Image LoRA target/type: "+name)
            up,down,alpha,mid,dora,reshape=patch.weights
            if any(x is not None for x in (mid,dora,reshape)):
                raise ValueError("Only two-matrix LoRA is supported")
            if down.ndim!=2 or up.ndim!=2 or not 1<=down.shape[0]<=min(shape) or tuple(down.shape[1:])!=(shape[1],) or tuple(up.shape)!=(shape[0],down.shape[0]):
                raise ValueError("Invalid native LoRA dimensions: "+name)
            for suffix,v in ((".lora_down.weight",down),(".lora_up.weight",up)):
                if v.dtype not in (torch.float16,torch.bfloat16,torch.float32):
                    raise ValueError("Unsupported native LoRA dtype")
                if strength_patch != 0:
                    tensors[stem+suffix]=v.detach()
            if alpha is not None:
                if not math.isfinite(float(alpha)):raise ValueError("Nonfinite native LoRA alpha")
                if strength_patch != 0:
                    tensors[stem+".alpha"]=torch.tensor(float(alpha),dtype=torch.float32)
            accepted.append(name)
        if not accepted:
            raise ValueError("LoRA has no recognized P-Image targets")
        if strength_patch!=0:
            groups=self.get_attachment(KEY) or ()
            if len(groups)+len(self.model.native_source[2])>=8:
                raise ValueError("At most eight LoRA adapters")
            self.set_attachments(KEY,groups+((uuid.uuid4().hex,float(strength_patch),tensors),))
            self.patches_uuid=uuid.uuid4()
        return accepted


def export_tensors(tensors):
    """Borrow independent contiguous CPU factors, copying shared storage only."""
    result={};seen=set()
    for name,value in tensors.items():
        tensor=value.detach().cpu().contiguous()
        ptr=tensor.untyped_storage().data_ptr()
        if ptr in seen:tensor=tensor.clone()
        seen.add(tensor.untyped_storage().data_ptr())
        result[name]=tensor
    return result


@contextlib.contextmanager
def effective_loras(patcher):
    loras=patcher.model.native_source[2]
    groups=patcher.get_attachment(KEY) or ()
    if not groups:
        yield loras
        return
    with tempfile.TemporaryDirectory(prefix="p-image-metal-loras-") as d:
        extra=[]
        for i,(_,strength,tensors) in enumerate(groups):
            path=Path(d)/f"{i}.safetensors"
            save_file(export_tensors(tensors),str(path))
            extra.append((str(path),strength))
        yield loras+tuple(extra)
