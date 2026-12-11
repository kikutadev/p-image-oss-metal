"""ComfyUI IMAGE integration with the native fixed eight-step sampler."""
from comfy import model_management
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
        }}
    CATEGORY="P-Image-OSS Metal"
    FUNCTION="generate"
    RETURN_TYPES=("IMAGE",)
    def generate(self,prompt,preset,width,height,seed,batch_count,model_dir):
        client.validate(prompt,preset,width,height,seed,batch_count)
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        bar=ProgressBar(batch_count*8)
        return (client.generate(prompt,preset,width,height,seed,batch_count,model_dir,
                                model_management.throw_exception_if_processing_interrupted,
                                bar.update_absolute),)
