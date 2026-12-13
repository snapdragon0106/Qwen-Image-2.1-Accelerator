from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import torch
from extensions.qwen21 import engine


class DispatchTests(unittest.TestCase):
    @torch.inference_mode()
    def setUp(self):
        self.data = torch.zeros(144, dtype=torch.uint8)
        self.data.tensor_type = SimpleNamespace(name="Q4_K")
        self.data.tensor_shape = (256,)
        self.layer = SimpleNamespace(dequant_dtype=None)
        self.expected = torch.ones(256, dtype=torch.bfloat16)
        self.target = engine.Dispatch()
        self.decoder = Mock()
        self.decoder.decode.return_value = self.expected.clone()
        self.original = Mock(return_value=self.expected)
        cache = patch.dict(engine.DECODERS, {(self.data.device, self.expected.dtype): self.decoder})
        cache.start()
        self.addCleanup(cache.stop)

    @torch.inference_mode()
    def invoke(self):
        return self.target(self.layer, self.original, self.data, self.expected.dtype)

    def test_verify_once(self):
        self.assertTrue(torch.equal(self.invoke(), self.expected))
        self.assertTrue(torch.equal(self.invoke(), self.expected))
        self.assertEqual(self.original.call_count, 1)
        self.assertEqual(self.target.calls, 2)

    def test_failure_during_comparison(self):
        with patch.object(torch, "equal", side_effect=RuntimeError("verification failed")):
            self.assertIs(self.invoke(), self.expected)
        self.assertIs(self.invoke(), self.expected)
        self.assertEqual(self.decoder.decode.call_count, 1)
        self.assertEqual(self.target.calls, 0)

    def test_wrong_value_disables_decoder(self):
        self.decoder.decode.return_value = torch.zeros_like(self.expected)
        self.assertIs(self.invoke(), self.expected)
        self.assertIs(self.invoke(), self.expected)
        self.assertEqual(self.decoder.decode.call_count, 1)

    def test_oom_during_verify(self):
        self.original.side_effect = [torch.OutOfMemoryError("test"), self.expected]
        self.assertIs(self.invoke(), self.expected)
        self.assertEqual(self.original.call_count, 2)

    def test_lora_and_explicit_dtype_bypass(self):
        self.data.patches = [1]
        self.assertIs(self.invoke(), self.expected)
        self.data.patches = []
        self.layer.dequant_dtype = "target"
        self.assertIs(self.invoke(), self.expected)
        self.decoder.decode.assert_not_called()
