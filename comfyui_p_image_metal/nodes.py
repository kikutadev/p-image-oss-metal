"""ComfyUI IMAGE integration with the native fixed eight-step sampler."""
from comfy import model_management
import folder_paths
import math
from pathlib import Path
from comfy.utils import ProgressBar
from . import client

class PImageMetalGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "prompt":("STRING",{"multiline":True,"default":"A quiet winter forest, soft daylight"}),
            "preset":(list(client.PRESETS),),
            "width":("INT",{"default":768,"min":64,"max":8192,"step":32}),
            "height":("INT",{"default":1024,"min":64,"max":8192,"step":32}),
            "seed":("INT",{"default":42,"min":0,"max":2**64-1}),
            "batch_count":("INT",{"default":1,"min":1,"max":8}),
            "model_dir":("STRING",{"default":"","multiline":False}),
        },"optional":{"loras":("P_IMAGE_METAL_LORAS",)}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="generate"
    RETURN_TYPES=("IMAGE",)
    @classmethod
    def IS_CHANGED(cls,preset,model_dir,**kwargs):
        return client.model_signatures(model_dir,preset,text=True,vae=True)
    def generate(self,prompt,preset,width,height,seed,batch_count,model_dir,loras=()):
        client.validate(prompt,preset,width,height,seed,batch_count)
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        bar=ProgressBar(batch_count*8)
        return (client.generate(prompt,preset,width,height,seed,batch_count,model_dir,
                                model_management.throw_exception_if_processing_interrupted,
                                bar.update_absolute,loras),)

class PImageMetalLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"lora_name":(folder_paths.get_filename_list("loras"),),
                            "strength":("FLOAT",{"default":0.7,"min":-2.0,"max":2.0,"step":0.05})},
                "optional":{"previous":("P_IMAGE_METAL_LORAS",)}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="load"
    RETURN_TYPES=("P_IMAGE_METAL_LORAS",)
    @classmethod
    def IS_CHANGED(cls,lora_name,strength,previous=()):
        path=Path(folder_paths.get_full_path_or_raise("loras",lora_name))
        return client.file_signature(path)
    def load(self,lora_name,strength,previous=()):
        if not math.isfinite(strength) or len(previous)>=8:
            raise ValueError("Invalid LoRA strength or stack length")
        path=folder_paths.get_full_path_or_raise("loras",lora_name)
        if Path(path).suffix.lower()!=".safetensors":
            raise ValueError("P-Image requires a safetensors LoRA")
        return (tuple(previous)+((path,strength),),)

# Import lazily so the standalone IMAGE node remains independent of MODEL APIs.
class PImageMetalModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"preset":(list(client.PRESETS),),"model_dir":("STRING",{"default":""})},
                "optional":{"loras":("P_IMAGE_METAL_LORAS",)}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="load"
    RETURN_TYPES=("MODEL",)
    @classmethod
    def IS_CHANGED(cls,preset,model_dir,**kwargs):
        return client.model_signatures(model_dir,preset,text=True)
    def load(self,preset,model_dir,loras=()):
        from .native_model import load_model
        return (load_model(preset,model_dir,loras),)

class PImageMetalCLIPLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model_dir":("STRING",{"default":""})}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="load"
    RETURN_TYPES=("CLIP",)
    @classmethod
    def IS_CHANGED(cls,model_dir,**kwargs):
        return client.model_signatures(model_dir,text=True)
    def load(self,model_dir):
        from .native_text import NativeTextEncoder
        from .adapters import install_strict_loader
        clip=NativeTextEncoder(model_dir)
        install_strict_loader()
        return (clip,)


class PImageMetalTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model":("MODEL",),"prompt":("STRING",{"multiline":True,"default":"A quiet winter forest"})}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="encode"
    RETURN_TYPES=("CONDITIONING",)
    def encode(self,model,prompt):
        from .native_model import encode
        return (encode(model,prompt),)

class PImageMetalEmptyLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"width":("INT",{"default":768,"min":64,"max":8192,"step":32}),
                            "height":("INT",{"default":1024,"min":64,"max":8192,"step":32})}, "optional":{"batch_size":("INT",{"default":1,"min":1,"max":8})}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="create"
    RETURN_TYPES=("LATENT",)
    def create(self,width,height,batch_size=1):
        from .native_model import empty_latent
        return (empty_latent(width,height,batch_size),)

class NativeDecodeVAE:
    """Decode-only VAE socket backed by the native Metal decoder."""
    def __init__(self,model_dir):
        self.model_dir=str(client.model_dir(model_dir))
        self.signature=client.model_signatures(self.model_dir,vae=True)

    def decode(self,samples):
        if self.signature!=client.model_signatures(self.model_dir,vae=True):
            raise ValueError("P-Image VAE files changed; reload VAE")
        from .native_model import decode
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        bar=ProgressBar(samples.shape[0])
        return decode({"samples":samples},self.model_dir,
                      model_management.throw_exception_if_processing_interrupted,bar.update_absolute)

    def encode(self,*args,**kwargs):
        raise ValueError("P-Image Metal VAE is decode-only; image encoding is not implemented")

    def decode_tiled(self,*args,**kwargs):
        raise ValueError("Use ordinary VAEDecode; native Metal manages its own tiling")

    def temporal_compression_decode(self):
        return 4

    def spacial_compression_decode(self):
        return 16


class PImageMetalVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"model_dir":("STRING",{"default":""})}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="load"
    RETURN_TYPES=("VAE",)
    @classmethod
    def IS_CHANGED(cls,model_dir,**kwargs):
        return client.model_signatures(model_dir,vae=True)
    def load(self,model_dir):
        return (NativeDecodeVAE(model_dir),)


class PImageMetalDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"samples":("LATENT",),"model_dir":("STRING",{"default":""})}}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="decode"
    RETURN_TYPES=("IMAGE",)
    @classmethod
    def IS_CHANGED(cls,model_dir,**kwargs):
        return client.model_signatures(model_dir,vae=True)
    def decode(self,samples,model_dir):
        return (NativeDecodeVAE(model_dir).decode(samples["samples"]),)
