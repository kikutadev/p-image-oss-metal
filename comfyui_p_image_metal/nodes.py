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
        stat=path.stat()
        return (str(path),stat.st_size,stat.st_mtime_ns,strength,previous)
    def load(self,lora_name,strength,previous=()):
        if not math.isfinite(strength) or len(previous)>=8:
            raise ValueError("Invalid LoRA strength or stack length")
        path=folder_paths.get_full_path_or_raise("loras",lora_name)
        if Path(path).suffix.lower()!=".safetensors":
            raise ValueError("P-Image requires a safetensors LoRA")
        return (tuple(previous)+((path,strength),),)
