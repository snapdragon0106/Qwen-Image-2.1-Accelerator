import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from extensions.qwen21 import encoder_gemm as gemm
from extensions.qwen21.reference import ReferenceOps


class EncoderTests(unittest.TestCase):
    def test_bounds_and_input_types(self):
        self.assertTrue(gemm.supports((1, 1024, 4096), (12288, 4096)))
        self.assertTrue(gemm.supports((1, 1061, 4096), (1024, 4096)))
        self.assertTrue(gemm.supports((1, 1163, 4096), (12288, 4096)))
        self.assertTrue(gemm.supports((4128, 1152), (4304, 1152)))
        for n, k in gemm.VISION:
            for rows in (4095, 4096, 4097, 4128, 4129):
                self.assertEqual(gemm.supports((rows, k), (n, k)), rows in (4096, 4128))
        for shape in (
            (2, 1163, 4096),
            (1, 1559, 4096),
            (1, 1023, 4096),
            (1, 1221, 4095),
            (1, 4128, 4096),
        ):
            self.assertFalse(gemm.supports(shape, (12288, 4096)))
        self.assertFalse(gemm.supports((4128, 1152), (4096, 1152)))
        self.assertFalse(gemm.supports((1, 1221, 4096), (1024, 4096, 1)))
        x = torch.zeros(1, 4, 4)
        w = torch.ones(4, 4)
        with ReferenceOps():
            self.assertTrue(torch.equal(F.linear(x, w), x))

    def test_switch(self):
        with patch.dict(os.environ, {"Q21_ENCODER_GEMM": "0"}):
            self.assertFalse(ReferenceOps().accelerate)

    @torch.inference_mode()
    def test_invalid_input_does_not_compile(self):
        with patch.object(gemm, "program") as build:
            with self.assertRaises(ValueError):
                gemm.linear(torch.empty(1), None, None)
            build.assert_not_called()


@unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
class EncoderDeviceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_text_vision_and_tails(self):
        for m, n, k in (
            (1041, 4096, 4096),
            (1046, 12288, 4096),
            (1061, 1024, 4096),
            (1069, 4096, 12288),
            (1163, 4096, 4096),
            (1221, 12288, 4096),
            (1286, 4096, 12288),
            (1163, 1024, 4096),
            (4096, 4304, 1152),
            (4096, 1152, 4304),
            (4096, 3456, 1152),
            (4096, 1152, 1152),
            (4128, 4304, 1152),
            (4128, 1152, 4304),
            (4128, 3456, 1152),
            (4128, 1152, 1152),
        ):
            x = torch.randn((m, k) if m in (4096, 4128) else (1, m, k), device="cuda")
            w = torch.randn(n, k, device=x.device)
            bias = torch.randn(n, device=x.device) if m in (4096, 4128) else None
            expected = F.linear(x, w, bias)
            actual = gemm.linear(x, w, bias)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)), (m, n, k))
            with self.assertRaises(ValueError):
                gemm.linear(x[..., 1:], w, bias)
            with self.assertRaises(ValueError):
                gemm.linear(x, w.t(), bias)
            del x, w, bias, expected, actual
