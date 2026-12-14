import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from extensions.qwen21 import omni, prefetch
from extensions.qwen21.engine import direct_cfg
from extensions.qwen21.residency import GIB


def sample(steps=8):
    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)

    g = {
        "1": node("UnetLoaderGGUF", unet_name="qwen-image-2.1-step90000-Q8_0.gguf"),
        "2": node(
            "CLIPLoader",
            clip_name="qwen3vl_8b_int8_convrot.safetensors",
            type="qwen_image",
            device="default",
        ),
        "4": node("TextEncodeQwenImage21", clip=["2", 0], resolution=1024),
        "5": node(
            "KSampler",
            model=["1", 0],
            positive=["4", 0],
            negative=["4", 1],
            latent_image=["4", 2],
            cfg=5,
            steps=steps,
            sampler_name="er_sde",
            scheduler="simple",
            denoise=1.0,
        ),
    }
    if steps in (4, 8):
        g["11"] = node(
            "LoraLoaderBypassModelOnly",
            model=["1", 0],
            strength_model=1.0,
            lora_name=f"chatrlabs-omni-turbo-{steps}step-fp32.safetensors",
        )
        g["13"] = node(
            "ModelSamplingFlux",
            model=["11", 0],
            max_shift=0.6935483870967742,
            base_shift=0.5,
            width=1024,
            height=1024,
        )
        g["5"]["inputs"].update(model=["13", 0], cfg=1, sampler_name="euler")
    return g


class OmniTest(unittest.TestCase):
    def test_scoped_routes_leave_original_graph_intact(self):
        for steps in (4, 8, 35):
            g = sample(steps)
            self.assertIsNone(direct_cfg(g))
            self.assertEqual(omni.route(g), "standard" if steps == 35 else "turbo")
            self.assertEqual(g, sample(steps))
            with patch.dict(os.environ, {"Q21_OMNI": "0"}):
                self.assertIsNone(omni.route(g))

    def test_nonstandard_graphs_fail_closed(self):
        for node, key, value in [
            ("1", "unet_name", "qwen-image-2.1-UC-Q8_0.gguf"),
            ("5", "cfg", 1.000001),
            ("5", "steps", 4),
            ("5", "denoise", 0.5),
            ("5", "model", ["11", 0]),
            ("11", "model", ["4", 1]),
            ("11", "strength_model", 0.5),
            ("11", "strength_model", True),
            ("5", "denoise", True),
            ("11", "lora_name", "other.safetensors"),
            ("13", "base_shift", 0.51),
            ("5", "scheduler", "karras"),
            ("5", "negative", ["4", 0]),
            ("5", "cfg", True),
        ]:
            g = sample()
            g[node]["inputs"][key] = value
            self.assertIsNone(omni.route(g), (node, key))
        g = sample()
        g["11"]["class_type"] = "LoraLoaderModelOnly"
        self.assertIsNone(omni.route(g))
        g = sample()
        g["6"] = {"class_type": "PreviewImage", "inputs": {"images": ["4", 1]}}
        self.assertIsNone(omni.route(g))
        g = sample(35)
        g["5"]["inputs"]["cfg"] = 1
        self.assertIsNone(omni.route(g))

    def test_no_automatic_unknown_injection(self):
        for value in ({}, {"bypass_lora": [object()]}, {"other": [object()]}):
            self.assertFalse(omni.verified_injection(NS(injections=value)))

    def test_check_exact_adapter_count_and_matching_ejection(self):
        class Manager:
            count = 224

            def get_hook_count(self):
                return self.count

            def pair(self):
                return NS(inject=lambda: self, eject=lambda: self)

        manager = Manager()
        pair = manager.pair()
        model = NS(injections={"bypass_lora": [pair]})
        module = NS(BypassInjectionManager=Manager)
        with patch.dict(sys.modules, {"comfy.weight_adapter.bypass": module}):
            self.assertTrue(omni.verified_injection(model))
            manager.count = 223
            self.assertFalse(omni.verified_injection(model))
            manager.count = 224
            pair.eject = Manager().pair().eject
            self.assertFalse(omni.verified_injection(model))

    def test_reference_and_reroute_preserve_origins(self):
        for steps in (4, 8, 35):
            g = sample(steps)
            g["8"] = {"class_type": "LoadImage", "inputs": {"image": "ref.png"}}
            g["4"]["inputs"]["images.image_1"] = ["8", 0]
            self.assertTrue(omni.route(g))
            g["9"] = {"class_type": "LoadImage", "inputs": {"image": "second.png"}}
            g["4"]["inputs"]["images.image_2"] = ["9", 0]
            self.assertIsNone(omni.route(g))
        g = sample(35)
        g["5"]["inputs"]["model"] = ["4", 1]
        self.assertIsNone(omni.route(g))

    def test_file_hints_are_exact(self):
        self.assertEqual(prefetch.WEIGHT_SIZES[omni.MODEL], 7687183136)
        self.assertNotIn("qwen-image-2.1-step90000-BF16.gguf", prefetch.WEIGHT_SIZES)

    def test_only_verified_turbo_can_skip_negative(self):
        self.assertIsNone(omni.verified_route(sample(), {}))
        self.assertEqual(omni.verified_route(sample(35), {}), "standard")
        nodes = {"LoraLoaderBypassModelOnly": object, "ModelSamplingFlux": object}
        with patch.object(omni, "_known_turbo", return_value=True):
            self.assertEqual(omni.verified_route(sample(), nodes), "turbo")
        with patch.object(omni, "_known_turbo", return_value=False):
            self.assertIsNone(omni.verified_route(sample(), nodes))

    def test_turbo_reserves_adapter_memory_without_changing_default_path(self):
        self.assertEqual(omni.with_adapter(4 * GIB, True), 4 * GIB + (768 << 20))
        self.assertIsNone(omni.with_adapter(None, True))
        self.assertEqual(omni.with_adapter(4 * GIB, False), 4 * GIB)
