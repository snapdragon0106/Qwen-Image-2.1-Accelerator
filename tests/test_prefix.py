import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from extensions.qwen21 import layout, prefix


class Box:
    def __init__(self, tensor):
        self.tensor = tensor

    def peek(self):
        assert self.tensor is not None
        return self.tensor

    def take(self):
        value = self.peek()
        self.tensor = None
        return value


def native(pk, pv, transformer_options):
    def call(q, k, v, heads, preferred_attention=None):
        return attend(q.take(), torch.cat((pk, k.take()), 1), torch.cat((pv, v.take()), 1), heads)

    return call


def attend(q, k, v, heads, skip_reshape=False, **kwargs):
    if not skip_reshape:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


class PrefixTests(unittest.TestCase):
    def test_user_override_and_preferred_backend_take_precedence(self):
        options = {}
        attn = SimpleNamespace(comfy_attention=SimpleNamespace(function=Mock()))
        diffusion = SimpleNamespace(transformer_blocks=[SimpleNamespace(attn=attn)])
        model = SimpleNamespace(
            model_options={"transformer_options": options},
            model=SimpleNamespace(diffusion_model=diffusion),
        )
        with patch.object(prefix, "verified_module", return_value=self.module) as check:
            with layout.tune_attention(model, self.layouts, reference=True):
                self.assertNotIn("optimized_attention_override", options)
            attn.comfy_attention.function = None
            custom = options["optimized_attention_override"] = object()
            with layout.tune_attention(model, self.layouts, reference=True):
                self.assertIs(options["optimized_attention_override"], custom)
            check.assert_not_called()
            options.clear()
            with (
                patch.dict(os.environ, {"Q21_PREFIX": "0"}),
                layout.tune_attention(model, self.layouts, reference=True),
            ):
                self.assertIs(self.module.prefix_cached_attention, native)
                self.assertIn("optimized_attention_override", options)
            check.assert_not_called()
            with (
                patch.dict(os.environ, {"Q21_PREFIX": "1"}),
                layout.tune_attention(model, self.layouts, reference=True),
            ):
                self.assertIsNot(self.module.prefix_cached_attention, native)
            check.assert_called_once()
            self.assertIs(self.module.prefix_cached_attention, native)
            self.assertEqual(options, {})

    def setUp(self):
        self.module = SimpleNamespace(
            prefix_cached_attention=native,
            optimized_attention=Mock(side_effect=attend),
            AttentionTensorContainer=Box,
        )
        self.layouts = layout.Layouts()
        self.options = {"optimized_attention_override": self.layouts.attention}
        self.qkv = [torch.randn(1, 6, 2, 4) for _ in range(3)]
        self.kv = [torch.randn(1, 9, 2, 4) for _ in range(2)]

    def run_call(self, options=None, preferred=None):
        inputs = [Box(t) for t in self.qkv]
        fn = self.module.prefix_cached_attention(*self.kv, self.options if options is None else options)
        result = fn(*inputs, self.qkv[0].shape[2], preferred_attention=preferred)
        self.assertTrue(all(box.tensor is None for box in inputs))
        return result

    def scope(self):
        return prefix.replace_factory(
            self.module, self.layouts, self.options["optimized_attention_override"]
        )

    def test_scope_exact_and_bypass_other_graphs(self):
        expected = self.run_call()
        with (
            self.assertRaises(KeyboardInterrupt),
            self.scope(),
            patch.object(prefix, "eligible", return_value=True),
        ):
            self.assertTrue(torch.equal(expected, self.run_call({})))
            self.assertTrue(
                torch.equal(expected, self.run_call(preferred=SimpleNamespace(function=Mock())))
            )
            self.module.optimized_attention.assert_not_called()
            self.assertTrue(torch.equal(expected, self.run_call()))
            self.assertTrue(self.layouts.checked)
            args = self.module.optimized_attention.call_args
            self.assertTrue(args.kwargs["skip_reshape"])
            self.assertTrue(args.args[1].is_contiguous())
            self.assertEqual(args.args[1].shape, (1, 2, 15, 4))
            raise KeyboardInterrupt
        self.assertIs(self.module.prefix_cached_attention, native)

    def test_recreate_inputs_after_mismatch_or_error(self):
        expected = self.run_call()
        for error in (lambda *a, **kw: expected + 1, torch.OutOfMemoryError("mock")):
            self.layouts.disabled.clear()
            self.module.optimized_attention.reset_mock()
            self.module.optimized_attention.side_effect = error
            with self.scope(), patch.object(prefix, "eligible", return_value=True):
                for _ in range(2):
                    self.assertTrue(torch.equal(expected, self.run_call()))
                self.assertEqual(self.module.optimized_attention.call_count, 1)
                self.assertTrue(self.layouts.disabled)

    def test_reject_cpu_and_preserve_replacement(self):
        expected = self.run_call()
        other = Mock()
        with self.scope():
            self.assertTrue(torch.equal(expected, self.run_call()))
            self.module.optimized_attention.assert_not_called()
            self.module.prefix_cached_attention = other
        self.assertIs(self.module.prefix_cached_attention, other)

    def test_ignore_runtime_backend_change_and_removed_factory(self):
        expected = self.run_call()
        backend = self.module.optimized_attention
        with self.scope(), patch.object(prefix, "eligible", return_value=True):
            self.module.optimized_attention = Mock()
            self.assertTrue(torch.equal(self.run_call(), expected))
            backend.assert_not_called()
            del self.module.prefix_cached_attention
        self.assertFalse(hasattr(self.module, "prefix_cached_attention"))

    def test_supported_shape_and_bounds(self):
        def tensor(n, dtype=torch.bfloat16):
            return SimpleNamespace(
                shape=(1, n, 32, 128), ndim=4, dtype=dtype, is_cuda=True, device="cuda"
            )

        q = tensor(4128)
        with torch.inference_mode():
            for n in (4127, 4128, 4304, 4640, 4641, 8256):
                self.assertEqual(prefix.eligible(q, q, q, tensor(n), tensor(n), 32), 4128 <= n <= 4640)
            self.assertFalse(prefix.eligible(q, q, q, q, q, 16))
            self.assertFalse(prefix.eligible(q, q, q, q, tensor(4128, torch.float16), 32))
            self.assertFalse(prefix.eligible(q, q, q, q, tensor(4129), 32))

    @unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires verified Radeon")
    def test_bf16_with_reference_on_radeon(self):
        def sample(n):
            return torch.randn(1, n, 32, 128, device="cuda", dtype=torch.bfloat16)

        with torch.inference_mode():
            self.qkv = [sample(4128) for _ in range(3)]
            for rows in (4256, 4304):
                self.kv = [sample(rows) for _ in range(2)]
                with self.scope():
                    for _ in range(2):
                        self.qkv[0] = sample(4128)
                        expected = self.run_call({})
                        actual = self.run_call()
                        self.assertTrue(
                            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
                        )
            self.assertEqual(len(self.layouts.checked), 2)
