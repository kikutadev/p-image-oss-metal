"""Verify native LoRA validation and no-op handling without a GPU."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

package = types.ModuleType("comfyui_p_image_metal_adapter_test")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
comfy = types.ModuleType("comfy")
comfy.model_patcher = types.SimpleNamespace(ModelPatcher=object)

with patch.dict(sys.modules, {"comfy": comfy, package.__name__: package}):
    from comfyui_p_image_metal_adapter_test import adapters


class LoRAAdapter:
    def __init__(self, weights):
        self.weights = weights


class AdapterTests(unittest.TestCase):
    def test_zero_strength_validates_without_materializing_factors(self):
        name = "diffusion_model.block.weight"
        model = types.SimpleNamespace(p_image_native_targets={'block':(4,3)}, native_source=(None,None,()))
        state = {}
        patcher = types.SimpleNamespace(
            model=model, get_attachment=state.get,
            set_attachments=state.__setitem__, patches_uuid="base",
        )
        weights = (torch.ones(4,2), torch.ones(2,3), 2, None, None, None)
        module = types.SimpleNamespace(LoRAAdapter=LoRAAdapter)
        with patch.dict(sys.modules, {"comfy.weight_adapter.lora": module}):
            add = adapters.NativePatcher.add_patches
            with patch.object(torch.Tensor,"detach",side_effect=AssertionError("zero-strength factor copied")), patch.object(torch,"tensor",side_effect=AssertionError("zero-strength alpha allocated")):
                self.assertEqual(add(patcher,{name:LoRAAdapter(weights)},0),[name])
                self.assertEqual(state,{})
                self.assertEqual(patcher.patches_uuid,"base")
                with self.assertRaises(ValueError):
                    add(patcher,{name:LoRAAdapter((weights[0],weights[1],float("nan"),None,None,None))},0)
                with self.assertRaises(ValueError):
                    add(patcher,{name:LoRAAdapter((weights[0],weights[1][:,:2],2,None,None,None))},0)
            self.assertEqual(add(patcher,{name:LoRAAdapter(weights)},0.5),[name])
            self.assertEqual(len(state[adapters.KEY]),1)
            self.assertNotEqual(patcher.patches_uuid,"base")
            self.assertEqual(len(state[adapters.KEY][0][2]),3)

    def test_raw_alpha_and_canonical_alias(self):
        model=types.SimpleNamespace(p_image_native_aliases={"alias":"block","block":"block","diffusion_model.block":"block"})
        weights={"alias.lora_down.weight":torch.ones(2,3),"alias.lora_up.weight":torch.ones(4,2)}
        for alpha in (torch.tensor(float("nan")),torch.tensor(float("inf")),torch.ones(2),torch.tensor(1j)):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError,"Invalid native LoRA alpha"):
                    adapters.normalize_adapter(model,dict(weights,**{"alias.alpha":alpha}))
        adapters.normalize_adapter(model,dict(weights,**{"alias.alpha":torch.tensor(2.)}))
        getattr(model,"p_image_native_aliases")["block"]="wrong"
        with self.assertRaisesRegex(ValueError,"Invalid canonical"):
            adapters.normalize_adapter(model,weights)

    def test_stack_requires_fresh_attachment(self):
        model=types.SimpleNamespace(p_image_native_aliases={"block":"block","diffusion_model.block":"block"})
        weights={"block.lora_down.weight":torch.ones(2,3),"block.lora_up.weight":torch.ones(4,2)}
        tensor_key="block.lora_down.weight"
        old=("old",0.5,{tensor_key:torch.ones(2,3)})
        new=("new",0.5,{tensor_key:torch.ones(2,3)})
        base=types.SimpleNamespace(model=model,get_attachment=lambda key:(old,))
        def run(groups,strength):
            result=types.SimpleNamespace(get_attachment=lambda key:groups)
            fake_sd=types.SimpleNamespace(load_lora_for_models=lambda *args,**kwargs:(result,None))
            fake_comfy=types.SimpleNamespace(sd=fake_sd)
            modules={"comfy":fake_comfy}
            if "p_image"=="p_image":
                modules[adapters.__package__+".native_text"]=types.SimpleNamespace(NativeTextEncoder=type("NativeTextEncoder",(),{}))
            with patch.dict(sys.modules,modules):
                adapters.install_strict_loader()
                return fake_sd.load_lora_for_models(base,None,weights,strength,0)
        self.assertIsNotNone(run((old,new),0.5))
        self.assertIsNotNone(run((old,),0))
        for groups,strength in (((old,),0.5),((old,old),0.5),((new,new),0.5),((old,new),0)):
            with self.subTest(groups=len(groups),strength=strength):
                with self.assertRaises(ValueError):
                    run(groups,strength)
