import os
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

from extensions.qwen21 import engine, omni


class LayoutDecision(unittest.TestCase):
    def setUp(self):
        block = NS(attn=NS(to_q=NS(weight=NS(tensor_type=NS(name="Q8_0")))))
        self.net = NS(inner_dim=4096, transformer_blocks=[block] * 32)
        self.args = [None] * 7 + [{"samples": NS(shape=(1, 64, 64, 64))}]

    def choose(self, route="turbo", reference=True, profiled=True, direct_weight=None):
        return engine.sampler_layouts(
            profiled, route, reference, object(), self.net, self.args, direct_weight=direct_weight
        )

    def test_turbo_requires_verified_bypass_and_supported_latent(self):
        with patch.object(omni, "verified_injection", return_value=False):
            self.assertIsNone(self.choose())
        with patch.object(omni, "verified_injection", return_value=True):
            self.assertTrue(self.choose().square_reference)
            self.assertTrue(self.choose(reference=False).text_wave)
            self.assertIsNone(self.choose(profiled=False))
            with patch.dict(os.environ, Q21_TURBO_LAYOUT="0"):
                self.assertIsNone(self.choose())
            self.args[-1]["samples"].shape = (1, 64, 48, 48)
            self.assertIsNone(self.choose())

    def test_square_requires_known_route_and_supports_opt_out(self):
        self.assertTrue(self.choose("standard").square_reference)
        self.assertFalse(self.choose(None).square_reference)
        self.assertFalse(self.choose("standard", False).square_reference)
        with patch.dict(os.environ, Q21_SQUARE_REFERENCE="0"):
            self.assertFalse(self.choose("standard").square_reference)

    def test_direct_euler_reference_checks_model_quantization_and_geometry(self):
        q8 = "qwen-image-2.1-UC-Q8_0.gguf"
        q4 = "qwen-image-2.1-UC-Q4_K_M.gguf"
        self.args[3:5] = ["euler", "simple"]
        ref = self.args[7]["samples"]
        self.args[5:7] = [[[None, {"reference_latents": [ref]}]]] * 2

        def direct(name=q8, reference=True):
            return self.choose(None, reference, direct_weight=name)

        self.assertTrue(direct().square_reference)
        self.assertEqual(direct().prefix_base, 4096)
        ref.shape = (1, 64, 48, 48)
        self.assertTrue(direct().region)
        self.assertEqual(direct().image_tokens, 2304)
        self.assertEqual(direct().prefix_base, 2304)
        self.assertFalse(direct(q4).region)
        self.assertFalse(direct(reference=False).region)
        with patch.dict(os.environ, Q21_REGION="0"):
            self.assertFalse(direct().region)
        ref.shape = (1, 64, 64, 64)
        self.assertEqual(direct(reference=False).prefix_base, 0)
        self.assertIsNone(direct(omni.MODEL).prefix_base)
        self.assertIsNone(direct("unknown.gguf").prefix_base)
        with patch.dict(os.environ, Q21_PREFIX_GEMM="0"):
            self.assertIsNone(direct().prefix_base)
        self.assertTrue(direct(omni.MODEL).square_reference)
        self.assertFalse(direct("unknown.gguf").square_reference)
        self.assertFalse(direct(q4).square_reference)
        with patch.dict(os.environ, Q21_SQUARE_REFERENCE="0"):
            self.assertFalse(direct().square_reference)
        with patch.dict(os.environ, Q21_DIRECT_LAYOUT="0"):
            self.assertFalse(direct().square_reference)
        self.args[3] = "other"
        self.assertFalse(direct().square_reference)
        self.args[3] = "euler"
        for shape in ((1, 64, 48, 86), (1, 64, 86, 48)):
            ref.shape = shape
            self.assertTrue(direct().portrait_reference)
            self.assertEqual(direct().prefix_base, 4128)
            self.assertFalse(direct().square_reference)
            self.assertFalse(direct(reference=False).portrait_reference)
        ref.shape = (1, 64, 64, 64)
        self.net.transformer_blocks[0].attn.to_q.weight.tensor_type.name = "Q4_K"
        self.assertTrue(direct(q4).square_reference)
        self.assertTrue(direct(q4, False).text_wave)
        self.assertFalse(direct().square_reference)
        self.args[5][0][1]["reference_latents"].append(ref)
        self.assertFalse(direct(q4).square_reference)
        ref.shape = (2, 64, 64, 64)
        self.assertFalse(direct(q4, False).text_wave)
