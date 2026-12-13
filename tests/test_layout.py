from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
import torch
from extensions.qwen21 import layout, engine


class LayoutTests(TestCase):
    def test_rounded_reference_uses_checked_transpose(self):
        layer = SimpleNamespace(weight=SimpleNamespace(shape=(4096, 4096)))
        with torch.inference_mode():
            for rows in (4127, 4128, 4129):
                x = SimpleNamespace(
                    ndim=3,
                    shape=(1, rows, 4096),
                    dtype=torch.bfloat16,
                    is_cuda=True,
                    is_contiguous=lambda: True,
                )
                layouts = layout.Layouts()
                layouts.checked_call = Mock()
                layouts.linear(layer, Mock(), x)
                self.assertEqual(layouts.checked_call.called, rows == 4128)

    def test_rectangular_weights_keep_native_order(self):
        t = layout.Layouts()
        x = torch.empty((1, 4096, 4096), device="meta", dtype=torch.bfloat16)
        layer = SimpleNamespace(weight=SimpleNamespace(shape=(12288, 4096)))
        original = Mock()
        t.linear(layer, original, x)
        original.assert_called_once_with(x)
        self.assertNotIn((12288, 4096), layout.MATRICES)
        self.assertNotIn((4096, 12288), layout.MATRICES)
        self.assertIn((4096, 4096), layout.MATRICES)

    def test_context_cleanup_and_preserve_other_overrides(self):
        opts = {}
        model = SimpleNamespace(model_options={"transformer_options": opts})
        with self.assertRaises(KeyboardInterrupt):
            with layout.tune_attention(model, layout.Layouts()):
                self.assertTrue(callable(opts["optimized_attention_override"]))
                raise KeyboardInterrupt
        self.assertEqual(opts, {})
        opts["optimized_attention_override"] = object()
        before = opts.copy()
        with layout.tune_attention(model, layout.Layouts()):
            self.assertEqual(opts, before)

    def test_new_override_survives_cleanup(self):
        opts = {}
        model = SimpleNamespace(model_options={"transformer_options": opts})
        replacement = object()
        with layout.tune_attention(model, layout.Layouts()):
            opts["optimized_attention_override"] = replacement
        self.assertIs(opts["optimized_attention_override"], replacement)
        with layout.tune_attention(object(), None):
            pass

    def test_reference_oom_retries_without_candidate(self):
        t = layout.Layouts()
        fast = Mock(return_value=torch.tensor([2.0]))
        base = Mock(side_effect=[torch.OutOfMemoryError("test"), torch.tensor([1.0])])
        self.assertEqual(t.checked_call("one", fast, base).item(), 1)
        self.assertIn("one", t.disabled)

    def test_no_transpose_when_decoder_is_unavailable(self):
        t = layout.Layouts()
        with self.assertRaises(RuntimeError):
            t.transposed(object(), lambda _: torch.ones(1), None)
        self.assertIsNone(t.target)

    def test_verify_once_and_disable_mismatch_per_shape(self):
        t = layout.Layouts()
        fast = Mock(return_value=torch.tensor([1.0]))
        base = Mock(return_value=torch.tensor([1.0]))
        for i in range(2):
            self.assertEqual(t.checked_call("one", fast, base).item(), 1)
        self.assertEqual((fast.call_count, base.call_count), (2, 1))
        fast.return_value = torch.tensor([-0.0])
        base.return_value = torch.tensor([0.0])
        for i in range(2):
            self.assertFalse(t.checked_call("two", fast, base).signbit().item())
        self.assertEqual((fast.call_count, base.call_count), (3, 3))
        fast.side_effect = torch.OutOfMemoryError("test")
        self.assertEqual(t.checked_call("one", fast, base).item(), 0)

    def test_skip_masked_attention(self):
        t = layout.Layouts()
        fn = Mock()
        q = torch.empty((1, 4096, 4096), device="meta", dtype=torch.bfloat16)
        t.attention(fn, q, q, q, 32, mask=True)
        fn.assert_called_once_with(q, q, q, 32, mask=True)

    def test_layout_preserves_values(self):
        q, k, v = [torch.rand(1, n, 16) for n in (13, 15, 15)]
        fn = Mock()
        layout.packed_attention(fn, q, k, v, 4, {})
        self.assertTrue(fn.call_args.kwargs["skip_reshape"])
        for i, x in enumerate((q, k, v)):
            y = fn.call_args.args[i]
            self.assertTrue(torch.equal(x, y.transpose(1, 2).flatten(2)))
            self.assertEqual(y.is_contiguous(), i != 0)

    def test_weight_flag_cleanup(self):
        t = layout.Layouts()
        layer = object()

        def fail(x):
            self.assertIs(t.target, layer)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            t.transposed(layer, fail, None)
        self.assertIsNone(t.target)

    def test_stage_unload_after_cancellation(self):
        clip = SimpleNamespace(patcher=SimpleNamespace(load_device=SimpleNamespace(type="cuda")))
        mm = SimpleNamespace(
            get_total_memory=lambda _: 16 << 30, loaded_models=lambda: [], unload_model_and_clones=Mock()
        )
        with self.assertRaises(KeyboardInterrupt):
            with engine.stage_models(mm, clip):
                raise KeyboardInterrupt
        mm.unload_model_and_clones.assert_called_once_with(clip.patcher)
