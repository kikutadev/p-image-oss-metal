"""Text-only CLIP socket for ordinary ComfyUI CLIPTextEncode."""
from pathlib import Path
import tempfile
import numpy as np
import torch
from comfy import model_management
from . import client


class NativeTextEncoder:
    def __init__(self,models):
        self.models=str(client.model_dir(models))
        self.source=client.model_signatures(self.models,text=True)

    def tokenize(self,text):
        if not isinstance(text,str) or not text.strip() or len(text.encode("utf-8"))>16384:
            raise ValueError("Enter a P-Image prompt up to 16 KiB")
        # The native tokenizer and connector are a single pipeline.
        return text

    def encode_from_tokens_scheduled(self,tokens,**kwargs):
        if kwargs:raise ValueError("P-Image native CLIP supports ordinary text encoding only")
        prompt=self.tokenize(tokens)
        if client.model_signatures(self.models,text=True)!=self.source:
            raise ValueError("P-Image text files changed; reload CLIP")
        root=Path(self.models)/"source/diffusers"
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
            return [[torch.from_numpy(raw.reshape(1,-1,5120)),{"p_image_source":self.source}]]

    def clone(self):
        return self

    def clip_layer(self,*args):
        raise ValueError("Native P-Image text encoder uses its fixed layer selection")
