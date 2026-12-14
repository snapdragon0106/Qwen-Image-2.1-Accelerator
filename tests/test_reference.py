import os
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from extensions.qwen21 import reference as ref
from extensions.qwen21.engine import ConditioningClip


class ReferenceTests(unittest.TestCase):
    def test_reuse_only_negative_from_verified_reference(self):
        calls = []
        clip = SimpleNamespace(encode_from_tokens_scheduled=lambda t: calls.append(t) or [t])
        with (
            patch("extensions.qwen21.negative_cache.encode_negative", return_value=["cached"]) as cache,
            patch.object(ref, "reference_ops") as scope,
        ):
            wrapper = ConditioningClip(clip, reference=True, positive_only=False)
            self.assertEqual(wrapper.encode_from_tokens_scheduled("one"), ["one"])
            self.assertEqual(wrapper.encode_from_tokens_scheduled("two"), ["cached"])
            self.assertEqual(cache.call_count, 1)
            self.assertEqual(cache.call_args.args[:2], (clip, "two"))
            self.assertEqual(calls, ["one"])
            scope.assert_called_once_with(clip, "one")
            self.assertEqual(cache.call_args.args[2](), ["two"])
            self.assertEqual(calls, ["one", "two"])

    def test_reference_scope_is_only_for_positive_with_images(self):
        events = []
        clip = SimpleNamespace(encode_from_tokens_scheduled=lambda t: events.append(t) or [t])

        @contextmanager
        def record(model, tokens):
            self.assertIs(model, clip)
            self.assertEqual(tokens, "image")
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        with patch.object(ref, "reference_ops", record):
            plain = ConditioningClip(clip, positive_only=True)
            plain.encode_from_tokens_scheduled("text")
            wrapped = ConditioningClip(
                clip, before_encode=lambda: events.append("release"), reference=True, positive_only=True
            )
            self.assertEqual(wrapped.encode_from_tokens_scheduled("image"), ["image"])
            self.assertEqual(wrapped.encode_from_tokens_scheduled(None), ["image"])
        self.assertEqual(events, ["text", "release", "enter", "image", "exit"])

    def test_guided_reference_reuses_only_vision_not_conditioning(self):
        events = []
        clip = SimpleNamespace(
            tokenize=lambda text, **kwargs: text,
            encode_from_tokens_scheduled=lambda t: events.append(t) or [t],
        )

        @contextmanager
        def record(model, tokens):
            events.append(("vision", tokens))
            yield

        with patch.object(ref, "reference_ops", record):
            wrapper = ConditioningClip(
                clip, lambda: events.append("release"), reference=True, positive_only=False
            )
            for text in ("day", "night"):
                self.assertEqual(wrapper.encode_from_tokens_scheduled(wrapper.tokenize(text)), [text])
        self.assertEqual(events, ["release", ("vision", "day"), "day", ("vision", "night"), "night"])

    def test_patch_geometry(self):
        x = torch.arange(24, dtype=torch.float32).reshape(3, 1, 2, 2, 2)
        weight = torch.arange(16, dtype=x.dtype).reshape(2, 1, 2, 2, 2)
        bias = torch.tensor([-1.0, 1.0])
        expected = F.conv3d(x, weight, bias, stride=(2, 2, 2))
        self.assertTrue(torch.equal(ref.project(x, weight, bias), expected))

    def test_portrait_patch_dispatch(self):
        # 768 x 1376 has 48 x 86 patches. Use meta tensors for CPU-only CI.
        w = torch.empty(1152, 3, 2, 16, 16, device="meta")
        b = torch.empty(1152, device="meta")
        with (
            patch.object(ref, "_fp32", return_value=True),
            patch.object(ref, "guarded_project", return_value="checked"),
            torch.backends.cudnn.flags(enabled=False),
        ):
            for count in (4096, 4128, 8192):
                x = torch.empty(count, 3, 2, 16, 16, device="meta")
                with ref.ReferenceOps():
                    out = F.conv3d(x, w, b, (2, 16, 16), (0, 0, 0), (1, 1, 1), 1)
                if count == 8192:
                    self.assertEqual(out.shape, (8192, 1152, 1, 1, 1))
                else:
                    self.assertEqual(out, "checked")

    def test_patch_mismatch_including_signed_zero_falls_back(self):
        x = torch.zeros(12, 1, 1, 1, 1)
        w = torch.ones(1, 1, 1, 1, 1)
        bias = torch.zeros(1)

        def original(z):
            return torch.full_like(z, -0.0)

        self.assertTrue(torch.signbit(ref.guarded_project(x, w, bias, original)).all())

    def test_linear_tile_keeps_full_reduction(self):
        w = torch.arange(2048 * 8, dtype=torch.float32).view(2048, 8) % 23
        for rows in (576, 577, 704, 705, 734, 768):
            with self.subTest(rows=rows):
                x = torch.arange(rows * 8, dtype=w.dtype).view(1, rows, 8) % 31
                self.assertTrue(torch.equal(ref.tiled(x, w), F.linear(x, w)))

    def test_large_reference_schedule_boundaries(self):
        weight = torch.empty(4096, 4096, device="meta")
        with patch.object(ref, "_fp32", return_value=True):
            for rows in (
                769,
                1023,
                1024,
                1061,
                1069,
                1070,
                1163,
                1202,
                1280,
                1281,
                1286,
                1408,
                1558,
                1559,
            ):
                with self.subTest(rows=rows):
                    x = torch.empty(1, rows, 4096, device="meta")
                    ops = ref.ReferenceOps()
                    with patch.object(ops.layouts, "checked_call") as checked, ops:
                        F.linear(x, weight)
                    self.assertEqual(checked.called, 1024 <= rows <= 1558)
                    if 1024 <= rows < 1070:
                        self.assertEqual(checked.call_args.args[0][0], "FP32")
                        with patch.object(ops.layouts, "checked_call") as fallback:
                            checked.call_args.args[2]()
                        fallback.assert_not_called()
                    elif checked.called:
                        with patch.object(F, "linear", wraps=F.linear) as linear:
                            ref.tiled(x, weight)
                        self.assertEqual(linear.call_count, 8)
                        self.assertEqual(linear.call_args.args[1].shape, (512, 4096))

    def test_skip_cpu_and_leave_torch_unchanged_on_cancel(self):
        original = F.linear
        x = torch.ones(1, 4)
        with patch.object(ref, "tiled", side_effect=AssertionError):
            with self.assertRaises(KeyboardInterrupt):
                with ref.ReferenceOps():
                    self.assertEqual(F.linear(x, x).item(), 4.0)
                    raise KeyboardInterrupt
            self.assertIs(original, F.linear)
            self.assertEqual(F.linear(x, x).item(), 4.0)

    @patch.dict(os.environ, {"Q21_REFERENCE": "0"})
    def test_disabled_uses_no_model_attributes(self):
        with ref.reference_ops(None, None):
            self.assertEqual(F.linear(torch.ones(1), torch.ones(1, 1)).item(), 1.0)

    @unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires verified Radeon")
    def test_radeon(self):
        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=False):
            x = torch.randn(32, 3, 2, 16, 16, device="cuda")
            w = torch.randn(1152, 3, 2, 16, 16, device="cuda")
            b = torch.randn(1152, device="cuda")
            y = F.conv3d(x, w, b, (2, 16, 16))
            self.assertTrue(torch.equal(y.view(torch.uint8), ref.project(x, w, b).view(torch.uint8)))
            with (
                patch.object(ref, "guarded_project", wraps=ref.guarded_project) as spy,
                ref.ReferenceOps(),
            ):
                self.assertTrue(torch.equal(y, F.conv3d(x, w, b, (2, 16, 16), (0, 0, 0), (1, 1, 1), 1)))
                spy.assert_called_once()
            for n, k in ref.LINEARS:
                w = torch.randn(n, k, device="cuda")
                for rows in (
                    576,
                    577,
                    642,
                    704,
                    705,
                    734,
                    768,
                    1070,
                    1163,
                    1202,
                    1280,
                    1281,
                    1286,
                    1408,
                    1558,
                ):
                    with self.subTest(rows=rows, n=n, k=k):
                        x = torch.randn(1, rows, k, device="cuda")
                        y = F.linear(x, w)
                        with ref.ReferenceOps() as ops:
                            z = F.linear(x, w)
                        self.assertIn(("reference", rows, n, k), ops.layouts.checked)
                        self.assertTrue(torch.equal(y.view(torch.uint8), z.view(torch.uint8)))
                        # Verify a different input after the first-call guard has run.
                        if rows in (734, 1202, 1286, 1558):
                            x = torch.randn_like(x)
                            y = F.linear(x, w)
                            with ops:
                                z = F.linear(x, w)
                            self.assertTrue(torch.equal(y.view(torch.uint8), z.view(torch.uint8)))
