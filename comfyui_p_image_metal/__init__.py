from .nodes import (PImageMetalGenerate,PImageMetalLoRA,PImageMetalModel,
                    PImageMetalTextEncode,PImageMetalEmptyLatent,PImageMetalDecode,PImageMetalVAELoader)

NODE_CLASS_MAPPINGS = {cls.__name__:cls for cls in (PImageMetalGenerate,PImageMetalLoRA,
    PImageMetalModel,PImageMetalTextEncode,PImageMetalEmptyLatent,PImageMetalDecode,PImageMetalVAELoader)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PImageMetalGenerate":"P-Image-OSS Metal Generate",
    "PImageMetalLoRA":"P-Image-OSS Metal LoRA",
    "PImageMetalModel":"P-Image-OSS Metal Model",
    "PImageMetalTextEncode":"P-Image-OSS Metal Text Encode",
    "PImageMetalEmptyLatent":"P-Image-OSS Metal Empty Latent",
    "PImageMetalVAELoader":"P-Image-OSS Metal VAE Loader (Decode Only)",
    "PImageMetalDecode":"P-Image-OSS Metal Decode",
}
