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

    def choose(self, route="turbo", reference=True, profiled=True):
        return engine.sampler_layouts(profiled, route, reference, object(), self.net, self.args)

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

    def test_square_only_for_omni_and_supports_opt_out(self):
        self.assertTrue(self.choose("standard").square_reference)
        self.assertFalse(self.choose(None).square_reference)
        self.assertFalse(self.choose("standard", False).square_reference)
        with patch.dict(os.environ, Q21_SQUARE_REFERENCE="0"):
            self.assertFalse(self.choose("standard").square_reference)
