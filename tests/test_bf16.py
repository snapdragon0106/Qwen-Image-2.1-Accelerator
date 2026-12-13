from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest

import torch

from extensions.qwen21 import engine
from extensions.qwen21.bf16 import BF16Decoder


class BF16Tests(unittest.TestCase):
    def test_cpu_probe_covers_all_formats(self):
        from extensions.qwen21.probe import probe

        with redirect_stdout(StringIO()) as stream:
            probe("cpu", "portable")
        for kind in ("Q4_K", "Q6_K", "Q8_0", "BF16"):
            for dtype in ("bfloat16", "float16", "float32"):
                self.assertIn(f" {kind} torch.{dtype}: exact", stream.getvalue())

    def setUp(self):
        self.decoder = BF16Decoder("cpu")
        self.weights = torch.tensor([[1, -2, -0.0], [0.5, 1e-30, -0.25]], dtype=torch.bfloat16)
        self.data = self.weights.view(torch.uint8)

    def test_preserve_bits_and_avoid_copy(self):
        expected = (self.data.view(torch.int16).to(torch.int32) << 16).view(torch.float32)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            result = self.decoder.decode(self.data, "BF16", (2, 3), dtype)
            self.assertTrue(torch.equal(result.view(torch.uint8), expected.to(dtype).view(torch.uint8)))
            if dtype == torch.bfloat16:
                self.assertEqual(result.data_ptr(), self.data.data_ptr())

    def test_reject_invalid_storage(self):
        for data, kind, shape, dtype in [
            (self.data, "Q8_0", (2, 3), torch.bfloat16),
            (self.data, "BF16", (2, 3), torch.uint8),
            (self.data.T, "BF16", (2, 3), torch.bfloat16),
            (self.data, "BF16", (1, 3), torch.bfloat16),
            (self.data, "BF16", (-2, -3), torch.bfloat16),
            (self.weights, "BF16", (2, 3), torch.bfloat16),
            (torch.zeros(13, dtype=torch.uint8)[1:], "BF16", (2, 3), torch.bfloat16),
        ]:
            with self.assertRaises(ValueError):
                self.decoder.decode(data, kind, shape, dtype)

    @torch.inference_mode()
    def test_dispatch_verifies_and_preserves_patches(self):
        self.data.tensor_type = SimpleNamespace(name="BF16")
        self.data.tensor_shape = self.weights.shape
        layer = SimpleNamespace(dequant_dtype=None)
        calls = []

        def original(tensor, dtype):
            calls.append(True)
            return self.weights.clone()

        dispatch = engine.Dispatch()
        for _ in range(2):
            actual = dispatch(layer, original, self.data, self.weights.dtype)
            self.assertEqual(actual.data_ptr(), self.data.data_ptr())
        self.assertEqual(dispatch.backends, {"BF16Decoder"})
        self.assertEqual(len(calls), 1)
        self.data.patches = ["adapter"]
        dispatch(layer, original, self.data, self.weights.dtype)
        self.assertEqual(len(calls), 2)
