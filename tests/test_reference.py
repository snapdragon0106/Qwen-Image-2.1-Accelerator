import os
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from extensions.qwen21 import reference as ref
from extensions.qwen21.engine import PositiveClip


class ReferenceTests(unittest.TestCase):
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
            plain = PositiveClip(clip)
            plain.encode_from_tokens_scheduled("text")
            wrapped = PositiveClip(clip, before_encode=lambda: events.append("release"), reference=True)
            self.assertEqual(wrapped.encode_from_tokens_scheduled("image"), ["image"])
            self.assertEqual(wrapped.encode_from_tokens_scheduled(None), ["image"])
        self.assertEqual(events, ["text", "release", "enter", "image", "exit"])

    def test_patch_geometry(self):
        x = torch.arange(24, dtype=torch.float32).reshape(3, 1, 2, 2, 2)
        weight = torch.arange(16, dtype=x.dtype).reshape(2, 1, 2, 2, 2)
        bias = torch.tensor([-1.0, 1.0])
        expected = F.conv3d(x, weight, bias, stride=(2, 2, 2))
        self.assertTrue(torch.equal(ref.project(x, weight, bias), expected))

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
                for rows in (576, 577, 642, 704, 705, 734, 768):
                    with self.subTest(rows=rows, n=n, k=k):
                        x = torch.randn(1, rows, k, device="cuda")
                        y = F.linear(x, w)
                        with ref.ReferenceOps() as ops:
                            z = F.linear(x, w)
                        self.assertIn(("reference", rows, n, k), ops.layouts.checked)
                        self.assertTrue(torch.equal(y.view(torch.uint8), z.view(torch.uint8)))
                        # Verify a different input after the first-call guard has run.
                        if rows == 734:
                            x = torch.randn_like(x)
                            y = F.linear(x, w)
                            with ops:
                                z = F.linear(x, w)
                            self.assertTrue(torch.equal(y.view(torch.uint8), z.view(torch.uint8)))
