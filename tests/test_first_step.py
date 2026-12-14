import gc
import os
from types import SimpleNamespace as NS
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from weakref import ref

import torch

from extensions.qwen21 import first_step as step


class Holder:
    def _forward(self, *a, **kw):
        return a[0] + 1


class FirstStep(TestCase):
    @skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
    @torch.inference_mode()
    def test_actual_keys_bind_seed_context_and_optional_reference(self):
        layouts = NS(text_wave=True, attention=object())
        opts = {"cond_or_uncond": [1], "optimized_attention_override": layouts.attention}
        x = torch.randn((1, 64, 64, 64), device="cuda", dtype=torch.bfloat16)
        t = torch.ones(1, device="cuda")
        ctx = torch.randn(1, 9, 4096, device="cuda", dtype=torch.bfloat16)
        args = (x, t, ctx, None, None, opts)
        key = step._input(args, {"control": None}, layouts)
        self.assertIsNotNone(key)
        self.assertEqual(key, step._input(args, {}, layouts))
        for v in (x, t, ctx):
            v.add_(2.0)
            self.assertNotEqual(key, step._input(args, {}, layouts))
        for field, value in (("cond_or_uncond", [0]), ("unknown", True), ("callbacks", [object()])):
            with patch.dict(opts, {field: value}):
                self.assertIsNone(step._input(args, {}, layouts))
        layouts.text_wave = False
        self.assertIsNone(step._input(args, {}, layouts))
        refs = [x.clone()]
        ctx = torch.randn(1, 15, 4096, device="cuda", dtype=torch.bfloat16)
        opts["qwen_image21_cache"] = {"device": "cpu", "dtype": "default"}
        args = (x, t, ctx, refs, [8], opts)
        key = step._input(args, {}, layouts)
        self.assertIsNotNone(key)
        refs[0].zero_()
        self.assertNotEqual(key, step._input(args, {}, layouts))
        self.assertIsNone(step._input(args, {"control": object()}, layouts))

    def test_input_key_distinguishes_signed_zero_dtype_and_strides(self):
        x = torch.zeros((2, 2), dtype=torch.float32)
        k = step._key(x)
        self.assertEqual(k, step._key(x.clone()))
        self.assertNotEqual(k, step._key(x.t()))
        self.assertNotEqual(k, step._key(x.to(torch.bfloat16)))
        x[0, 1] = -0.0
        self.assertNotEqual(k, step._key(x))

    def test_reject_nonstandard_or_patched_weights(self):
        net = torch.nn.Linear(2, 2, bias=False).bfloat16()
        with self.assertRaises(ValueError):
            step._weights(net)
        net.weight.patches = ["adapter"]
        with self.assertRaisesRegex(ValueError, "patched"):
            step._weights(net)

    def test_plain_cpu_control_and_unrecognized_kwargs_bypass(self):
        x = torch.zeros(1, 64, 86, 48)
        args = (x, None, None, None, None, {})
        for a, kw in [
            (args[:5], {}),
            (args, {"control": object()}),
            (args, {"new_option": 0}),
            (args, {}),
        ]:
            self.assertIsNone(step._input(a, kw, None))

    def test_replay_only_second_call_after_identical_weights_and_inputs(self):
        args = (torch.randn(4),)
        original = Mock(side_effect=lambda x: x + 1)
        future = Mock()
        future.result.return_value = b"1"
        cached = step._Entry((b"1", b"key"), args[0] - 3)
        with patch.object(step, "_input", return_value=b"key"):
            trial = step._Probe(None, future, cached)
            for i in range(5):
                out = trial.call(original, *args)
                expected = cached.value if i == 1 else args[0] + 1
                self.assertTrue(torch.equal(out, expected))
        self.assertEqual(original.call_count, 4)
        self.assertIs(trial.next, cached)
        future.result.assert_called_once()

    def test_different_model_or_input_and_hash_failure_recompute(self):
        cached = step._Entry((b"1", b"key"), torch.tensor([-1.0]))
        x = torch.tensor([1.0])
        for key, digest in [(b"key", b"2"), (b"new", b"1"), (b"key", RuntimeError()), (None, b"1")]:
            future = Mock()
            if isinstance(digest, Exception):
                future.result.side_effect = digest
            else:
                future.result.return_value = digest
            trial = step._Probe(None, future, cached)
            fn = Mock(return_value=x)
            with patch.object(step, "_input", return_value=key):
                trial.call(fn, x)
                self.assertIs(trial.call(fn, x), x)
            self.assertEqual(fn.call_count, 2)
            if key is not None and not isinstance(digest, Exception):
                self.assertIsNot(trial.next.value, x)
                self.assertNotEqual(trial.next.key, cached.key)
            else:
                self.assertIsNone(trial.next)

    def test_native_error_not_caught_or_repeated(self):
        trial = step._Probe(None, None, None)
        fn = Mock(side_effect=RuntimeError("native"))
        trial.entries = 1
        with (
            patch.object(step, "_input", return_value=None),
            self.assertRaisesRegex(RuntimeError, "native"),
        ):
            trial.call(fn, torch.zeros(1))
        fn.assert_called_once()

    def test_abort_cleans_up_and_ownership_is_weak(self):
        owner = Holder()
        pid = step.OWNER.set(owner)
        net = Holder()
        patcher = NS(model=NS(diffusion_model=net))
        first = torch.zeros(1)
        try:
            with (
                patch.dict(os.environ, Q21_NEGATIVE_CACHE="1", Q21_RELOAD_CACHE="1", Q21_FIRST_STEP="1"),
                patch.object(step, "_ready", return_value=True),
                patch.object(step, "_weights", return_value={}),
                patch.object(step.reload_cache, "fingerprint", return_value=b"state"),
                patch.object(step, "_input", return_value="input"),
            ):
                with self.assertRaises(KeyboardInterrupt), step.reuse(patcher, None, True):
                    net._forward(first)
                    net._forward(first)
                    raise KeyboardInterrupt
                self.assertNotIn("_forward", vars(net))
                self.assertNotIn(owner, step._store)
                with step.reuse(patcher, None, True):
                    net._forward(first)
                    net._forward(first)
                self.assertIn(owner, step._store)
                self.assertNotIn("_forward", vars(net))
                replacement = Mock()
                with step.reuse(patcher, None, True):
                    net._forward = replacement
                self.assertIs(net._forward, replacement)
        finally:
            step.OWNER.reset(pid)
        r = ref(owner)
        del owner
        gc.collect()
        self.assertIsNone(r())
