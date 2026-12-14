import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from extensions.qwen21 import layout, prefix


class FeedForward(torch.nn.Module):
    fused = False

    def __init__(self):
        super().__init__()
        self.gate_layer = torch.nn.Identity()
        self.proj = torch.nn.Identity()
        self.out = torch.nn.Identity()

    def forward(self, x):
        return self.out(F.silu(self.gate_layer(x)) * self.proj(x))


class BlockTests(unittest.TestCase):
    def test_verifies_native_attention_before_installing_both_paths(self):
        layers = layout.Layouts()
        options = {}
        mlp = FeedForward()
        net = SimpleNamespace(transformer_blocks=[SimpleNamespace(img_mlp=mlp)])
        model = SimpleNamespace(
            model=SimpleNamespace(diffusion_model=net),
            model_options={"transformer_options": options},
            load_device=None,
        )

        def native():
            pass

        q = SimpleNamespace(
            __file__=__file__,
            QwenImage21Transformer2DModel=type(net),
            SwiGLUFeedForward=FeedForward,
            prefix_cached_attention=native,
            AttentionTensorContainer=None,
            optimized_attention=None,
        )

        def verified():
            return q if q.prefix_cached_attention is native else None

        kernels = object()
        with (
            patch.object(prefix, "verified_module", verified),
            patch("extensions.qwen21.blocks.verified_module", verified),
            patch("extensions.qwen21.blocks.Kernels", return_value=kernels),
            patch.dict(os.environ, {"Q21_BLOCKS": "1", "Q21_PACK_KV": "1", "Q21_PREFIX": "1"}),
        ):
            with layout.tune_sampler(model, layers, reference=True, blocks=True):
                self.assertIsNot(q.prefix_cached_attention, native)
                self.assertIs(layers.blocks, kernels)
                self.assertIn("forward", vars(mlp))
        self.assertIs(q.prefix_cached_attention, native)
        self.assertIsNone(layers.blocks)
        self.assertNotIn("forward", vars(mlp))
        self.assertEqual(options, {})

    def test_bad_join_disables_only_this_length_and_returns_original(self):
        layouts = layout.Layouts()
        a = torch.arange(4128 * 8).reshape(1, 4128, 2, 4)
        b = a + a.numel()
        calls = []

        def broken(x, y):
            calls.append(x.shape)
            return torch.cat([y, x], 1).transpose(1, 2).contiguous()

        layouts.blocks = SimpleNamespace(join=broken)
        expected = torch.cat((a, b), dim=1).transpose(1, 2)
        for _ in range(2):
            self.assertTrue(torch.equal(prefix.pack(layouts, a, b), expected))
        self.assertEqual(len(calls), 1)
        for rows in (2304, 4096):
            self.assertTrue(
                torch.equal(prefix.pack(layouts, a, b[:, :rows]), expected[:, :, : 4128 + rows])
            )
        self.assertEqual(len(calls), 1)

    def test_forward_cleanup_and_fallback(self):
        from extensions.qwen21.blocks import attach

        layouts = layout.Layouts()
        module = FeedForward()
        x = torch.randn(1, 2, 8)
        ref = module(x)
        with self.assertRaises(KeyboardInterrupt), attach(layouts, [module], object()):
            self.assertIn("forward", vars(module))
            self.assertTrue(torch.equal(ref, module(x)))
            raise KeyboardInterrupt
        self.assertNotIn("forward", vars(module))
        self.assertIsNone(layouts.blocks)

    def test_product_mismatch_and_launch_failure_keep_native_results(self):
        from extensions.qwen21.blocks import _product

        gate = torch.tensor([[-1.75, 0.25, 5.0]], dtype=torch.bfloat16)
        up = torch.tensor([[2.0, -3.0, 1.0]], dtype=torch.bfloat16)
        expected = F.silu(gate) * up
        for launch_failure in (False, True):
            calls = []

            def invalid(a, b):
                calls.append(a.shape)
                if launch_failure:
                    raise RuntimeError("launch failed")
                return a * b

            layouts = layout.Layouts()
            layouts.blocks = SimpleNamespace(gate=invalid)
            for _ in range(2):
                self.assertTrue(torch.equal(_product(layouts, gate, up), expected))
            self.assertEqual(len(calls), 1)

    def test_cleanup_keeps_newer_override(self):
        from extensions.qwen21.blocks import attach

        module = FeedForward()
        replacement = torch.neg
        with attach(layout.Layouts(), [module], object()):
            module.forward = replacement
        self.assertIs(module.forward, replacement)

    def test_disable_without_compiling(self):
        from extensions.qwen21.blocks import tune_blocks

        layouts = layout.Layouts()
        with patch.dict(os.environ, {"Q21_BLOCKS": "0"}), tune_blocks(None, layouts, True):
            self.assertIsNone(layouts.blocks)

    @torch.inference_mode()
    def test_norm_only_replaces_known_uniform_scale_rows(self):
        from extensions.qwen21.blocks import tune_norm

        scales = (object(), object())
        first, second = SimpleNamespace(eps=1e-6), SimpleNamespace(eps=1e-6)
        block = SimpleNamespace(img_norm1=first, img_norm2=second)
        net = SimpleNamespace(transformer_blocks=[block])
        x = torch.tensor([1.0]).expand(1, 4128, 4096)
        shift = object()
        calls = []

        def native(norm, x, scale, prefix_len, zero):
            calls.append(prefix_len)
            return x

        module = SimpleNamespace(
            __file__=__file__,
            _modulated_norm=native,
            QwenImage21TransformerBlock=type(block),
            comfy=SimpleNamespace(model_management=SimpleNamespace(in_training=False)),
        )
        layouts = layout.Layouts()
        layouts.prefix_base = 4128
        layouts.blocks = SimpleNamespace(norm=Mock(return_value=x))
        with patch.dict(os.environ, Q21_ROW_NORM="1"), tune_norm(module, net, layouts):
            run = module._modulated_norm
            self.assertIs(run(first, x, scales, 0, shift), x)
            self.assertIs(layouts.blocks.norm.call_args.args[1], scales[1])
            self.assertIs(run(second, x, scales, 4128, shift), x)
            self.assertIs(layouts.blocks.norm.call_args.args[1], scales[0])
            run(second, x, scales, 4050, shift)
            run(SimpleNamespace(eps=1e-6), x, scales, 0, shift)
            second.eps = 1e-4
            run(second, x, scales, 0, shift)
            module.comfy.model_management.in_training = True
            run(first, x, scales, 0, shift)
            self.assertEqual(layouts.blocks.norm.call_count, 2)
            self.assertEqual(calls, [0, 4128, 4050, 0, 0, 0])
        self.assertIs(module._modulated_norm, native)
        with patch.dict(os.environ, Q21_ROW_NORM="0"), tune_norm(module, net, layouts):
            self.assertIs(module._modulated_norm, native)
        with patch.dict(os.environ, Q21_ROW_NORM="1"), tune_norm(module, net, layouts):
            module._modulated_norm = torch.neg
        self.assertIs(module._modulated_norm, torch.neg)


@unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
class BlockDeviceTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        del cls.kernels

    @classmethod
    def setUpClass(cls):
        from extensions.qwen21.blocks import Kernels

        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.kernels = Kernels(cls.device)

    @torch.inference_mode()
    def test_adaln_matches_native_for_both_prefix_and_target(self):
        import comfy_kitchen as ck

        for n in (2304, 2319, 4096, 4128, 4143, 4281, 4640):
            x = torch.randn((1, n, 4096), device=self.device, dtype=torch.bfloat16)
            x[:, 0].zero_()
            x[:, 1].fill_(2.0)
            x[:, 2].mul_(0.002).add_(0.75)
            x[:, 3].mul_(123.0)
            s = torch.randn_like(x[:, :1])
            zero = torch.zeros_like(s)
            expected = ck.adaln(x, s, zero, 1e-6)
            actual = self.kernels.norm(x, s, zero)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)), n)
        for inputs in [
            (x[:, :2], s, zero),
            (x, s.float(), zero),
            (x, s, zero[..., :1]),
            (x.transpose(1, 2), s, zero),
        ]:
            with self.assertRaises(ValueError):
                self.kernels.norm(*inputs)

    @torch.inference_mode()
    def test_join_exact_for_first_last_and_odd_prefix(self):
        def make(n):
            return torch.randint(
                -32768, 32768, (1, n, 32, 128), device=self.device, dtype=torch.int16
            ).view(torch.bfloat16)

        current = make(4128)
        for n in (4128, 4245, 4640):
            pk = make(n)
            result = self.kernels.join(pk, current)
            expected = torch.cat([pk, current], 1).transpose(1, 2)
            self.assertTrue(result.is_contiguous())
            self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
        offset = pk.new_empty(pk.numel() + 1)[1:].view_as(pk)
        for bad in (make(4127), make(4641), pk.float(), pk.transpose(1, 2), offset, pk._neg_view()):
            with self.assertRaises(ValueError):
                self.kernels.join(bad, current)
        with self.assertRaises(ValueError):
            self.kernels.join(pk, current[:, 1:])

    @torch.inference_mode()
    def test_swiglu_matches_bf16_rounding(self):
        shape = (1, 4128, 12288)
        gate = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
        up = torch.randn_like(gate)
        # Include signed zero, subnormals, infinities and NaNs on both sides.
        bits = torch.arange(65536, device=self.device, dtype=torch.int32).short().view(torch.bfloat16)
        gate.flatten()[:65536].copy_(bits)
        up.flatten()[65536:131072].copy_(bits)
        expected = F.silu(gate) * up
        actual = self.kernels.gate(gate, up)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        with self.assertRaises(ValueError):
            self.kernels.gate(gate[:, 1:], up)
        with self.assertRaises(ValueError):
            self.kernels.gate(gate, up.float())
