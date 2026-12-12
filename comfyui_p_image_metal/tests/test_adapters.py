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
