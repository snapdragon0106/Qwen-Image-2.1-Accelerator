import os
from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from extensions.qwen21 import blocks, fused, layout, wave


class FusedTests(unittest.TestCase):
    def test_two_outputs_both_checked_once_and_signed_zero_counts(self):
        scope = layout.Layouts()
        values = (torch.ones(5), torch.zeros(5))
        fast = Mock(return_value=tuple(x.clone() for x in values))
        base = Mock(return_value=values)
        for _ in range(2):
            self.assertIs(scope.checked_call("good", fast, base), fast.return_value)
        base.assert_called_once()
        self.assertEqual(fast.call_count, 2)
        fast.return_value[1][0] = -0.0
        for _ in range(2):
            self.assertIs(scope.checked_call("bad", fast, base), values)
        self.assertEqual(fast.call_count, 3)
        self.assertIn("bad", scope.disabled)
        self.assertFalse(layout._same_output(values[:1], values))
        self.assertFalse(layout._same_output(values, values[0]))
        self.assertFalse(layout._same_output(values[0], values[0].view(torch.int32)))

    def test_projection_rejects_patches_hooks_and_unfamiliar_ops(self):
        class GGMLTensor:
            device, dtype, shape = torch.device("cpu"), torch.uint8, (12288, 4096)
            tensor_type = SimpleNamespace(name="Q8_0")
            patches = []

            def is_contiguous(self):
                return True

            def data_ptr(self):
                return 0

        class Linear(torch.nn.Identity):
            def forward_ggml_cast_weights(self, x):
                return x

        x = torch.ones(1)
        scope = layout.Layouts()
        scope.prefix_base = 4128
        scope.wave = object()
        gate = Linear().eval()
        gate.weight = GGMLTensor()
        gate.dequant_dtype = gate.bias = None
        gate.forward_ggml_cast_weights = partial(scope.linear, gate, gate.forward_ggml_cast_weights)
        module = SimpleNamespace(gate_layer=gate, proj=gate)
        with patch.dict(os.environ, Q21_FUSED_FFN="1"):
            self.assertFalse(fused.eligible(module, scope, x))
            with patch.object(fused, "_known", return_value=True):
                self.assertTrue(fused.eligible(module, scope, x))
                with gate.register_forward_pre_hook(lambda *_: None):
                    self.assertFalse(fused.eligible(module, scope, x))
                with gate.register_forward_hook(lambda *_: None):
                    self.assertFalse(fused.eligible(module, scope, x))
                for obj, key, val in (
                    (scope, "prefix_base", None),
                    (scope, "wave_gemm", False),
                    (scope, "wave", None),
                    (gate.weight, "patches", ["loras"]),
                    (gate.weight, "shape", (4096, 4096)),
                    (gate.weight, "tensor_type", SimpleNamespace(name="Q4_K")),
                    (gate, "forward_ggml_cast_weights", partial(lambda x: x, gate)),
                    (gate, "forward_ggml_cast_weights", partial(scope.linear, gate, lambda x: x)),
                    (gate, "dequant_dtype", torch.float32),
                    (gate, "bias", torch.ones(1)),
                    (gate, "training", True),
                ):
                    with patch.object(obj, key, val):
                        self.assertFalse(fused.eligible(module, scope, x), key)
                with patch.dict(os.environ, Q21_FUSED_FFN="0"):
                    self.assertFalse(fused.eligible(module, scope, x))

    def test_projection_replay_is_limited_to_next_call_and_identical_tensor(self):
        scope = layout.Layouts()
        q, k, v = objects = [object() for _ in range(3)]
        attention = SimpleNamespace(to_q=q, to_k=k, to_v=v)
        model = SimpleNamespace(transformer_blocks=[SimpleNamespace(attn=attention)])
        combine = fused._Triple(scope, model)
        x = torch.ones(2)
        pending = x, tuple(objects[1:]), (2, 3)
        scope.separate = Mock(return_value="native")
        combine.pending = pending
        self.assertEqual(combine(k, None, x), 2)
        self.assertEqual(combine(v, None, x), 3)
        self.assertIsNone(combine.pending)
        scope.separate.assert_not_called()
        for layer, val in [(k, x.clone()), (v, x), (q, x)]:
            combine.pending = pending
            self.assertEqual(combine(layer, None, val), "native")
            self.assertIsNone(combine.pending)
        scope.separate.side_effect = RuntimeError("operator failed")
        with self.assertRaisesRegex(RuntimeError, "operator failed"):
            combine(q, None, x)
        self.assertEqual(scope.separate.call_count, 4)

    def test_rotary_hook_scoped_to_own_model_and_restored_on_exception(self):
        def original(*args, **kwargs):
            return "native"

        original.__module__ = "comfy_kitchen"
        kitchen = SimpleNamespace(rms_rope=original, __file__=__file__)

        class Attention:
            def forward(self, *args):
                return kitchen.rms_rope(*args)

        attention = Attention()
        q = SimpleNamespace(
            Attention=Attention,
            __file__=__file__,
            comfy=SimpleNamespace(
                quant_ops=SimpleNamespace(ck=kitchen),
                model_management=SimpleNamespace(in_training=False),
            ),
        )
        model = SimpleNamespace(transformer_blocks=[SimpleNamespace(attn=attention)])
        scope = layout.Layouts()
        with fused.tune_rope(q, model, scope):
            self.assertIs(kitchen.rms_rope, original)
        scope.prefix_base = 4128
        inputs = (torch.empty(1, 4128, 1, 1), None, None, None, None, 1.0e-6)
        with self.assertRaises(KeyboardInterrupt), patch.dict(os.environ, Q21_WAVE_ROPE="1"):
            with fused.tune_rope(q, model, scope), torch.inference_mode():
                self.assertIsNot(kitchen.rms_rope, original)
                self.assertEqual(kitchen.rms_rope(*inputs), "native")
                self.assertEqual(Attention().forward(*inputs), "native")
                self.assertEqual(attention.forward(*inputs), "native")
                self.assertEqual(kitchen.rms_rope(epsilon=0.5), "native")
                raise KeyboardInterrupt
        self.assertIs(kitchen.rms_rope, original)
        with fused.tune_rope(q, model, scope):
            kitchen.rms_rope = torch.neg
        self.assertIs(kitchen.rms_rope, torch.neg)


@unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
class FusedDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.ops = fused.program(cls.device)

    @torch.inference_mode()
    def test_qkv_matches_all_three_individual_projections(self):
        unpack = wave.Wave(self.device).decode
        weights = []
        for _ in range(3):
            a = torch.randint(0, 256, (4096, 128, 34), device=self.device, dtype=torch.uint8)
            scale = torch.randn(4096, 128, 1, device=self.device, dtype=torch.float16) * 0.002
            a[:, :, :2] = scale.view(torch.uint8)
            weights.append(a)
        for rows in (2304, 4096, 4128):
            x = torch.randn(1, rows, 4096, device=self.device, dtype=torch.bfloat16)
            expected = tuple(F.linear(x, unpack(w, (4096, 4096))) for w in weights)
            actual = self.ops.triple(x, *weights)
            self.assertTrue(layout._same_output(actual, expected))
            self.assertTrue(all(t.is_contiguous() for t in actual))
        with self.assertRaises(ValueError):
            self.ops.triple(x[:, 1:], *weights)
        with self.assertRaises(ValueError):
            self.ops.triple(x, weights[0], weights[1], weights[2][1:])

    @torch.inference_mode()
    def test_matmul_and_silu_are_bit_exact_for_all_three_native_orders(self):
        def q8():
            data = torch.randint(0, 256, (12288, 128, 34), dtype=torch.uint8, device=self.device)
            scale = torch.randn(12288, 128, 1, dtype=torch.float16, device=self.device) * 0.0025
            data[:, :, :2] = scale.view(torch.uint8)
            return data

        gate, up = q8(), q8()
        lookup = blocks.Kernels(self.device).table
        unpack = wave.Wave(self.device).decode
        a, b = (unpack(t, (12288, 4096)) for t in (gate, up))
        for rows in (2304, 4096, 4128):
            x = torch.randn(1, rows, 4096, dtype=torch.bfloat16, device=self.device)
            x[:, 0].zero_()
            expected = F.silu(F.linear(x, a)) * F.linear(x, b)
            actual = self.ops.product(x, gate, up, lookup)
            self.assertTrue(layout._same_output(actual, expected), rows)
            del expected, actual
        for args in [
            (x[:, 1:], gate, up, lookup),
            (x, gate, up[1:], lookup),
            (x, gate, up, lookup[:-1]),
            (x._neg_view(), gate, up, lookup),
        ]:
            with self.assertRaises(ValueError):
                self.ops.product(*args)

    @torch.inference_mode()
    def test_rotary_matches_native_and_rejects_strides(self):
        import comfy_kitchen as ck

        for rows in (2304, 4096, 4128):
            q = torch.randn(1, rows, 32, 128, device=self.device, dtype=torch.bfloat16)
            k = torch.randn_like(q)
            q[:, 0].zero_()
            q[:, 1].mul_(0.0001)
            k[:, 1].mul_(100.0)
            qs = torch.randn(128, device=self.device, dtype=torch.bfloat16)
            ks = torch.randn_like(qs)
            pe = torch.randn(1, rows, 1, 64, 2, 2, device=self.device)
            expected = ck.rms_rope(q, k, pe, qs, ks, 1.0e-6)
            actual = self.ops.rotate(q, k, pe, qs, ks)
            self.assertTrue(layout._same_output(actual, expected), rows)
            scales = (torch.nn.Parameter(qs, False), torch.nn.Parameter(ks, False))
            self.assertTrue(layout._same_output(self.ops.rotate(q, k, pe, *scales), expected), rows)
        for args in [
            (q, k, pe.transpose(-1, -2), qs, ks),
            (q, k, pe, qs.float(), ks),
            (q, k[:, 1:], pe, qs, ks),
            (q, k, pe, qs[:1], ks),
        ]:
            with self.assertRaises(ValueError):
                self.ops.rotate(*args)
