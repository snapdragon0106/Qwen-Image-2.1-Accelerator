import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from extensions.qwen21 import encoder_gemm as gemm
from extensions.qwen21.reference import ReferenceOps, prompt_ops


class EncoderTests(unittest.TestCase):
    def test_packed_grid_covers_every_column_without_partial_workgroups(self):
        for n, k in gemm.TEXT | gemm.VISION:
            with self.subTest(n=n, k=k):
                rows, groups, blocks = gemm._plan(n, k)
                if (n, k) in {(4096, 12288), (1024, 4096)}:
                    self.assertEqual((rows, groups), (16, 2))
                else:
                    self.assertEqual((rows, groups), (8, 3))
                self.assertEqual(blocks % groups, 0)
                self.assertLess((blocks - groups) * 128, n)
                self.assertGreaterEqual(blocks * 128, n)

    def test_occupancy_plan_for_short_suffix_and_full_context(self):
        for n, k in gemm.TEXT:
            self.assertEqual(gemm._plan(n, k, 37)[:2], (8, 1))
            self.assertEqual(gemm._plan(n, k, 128)[:2], (8, 1))
        self.assertEqual(gemm._plan(12288, 4096, 175)[:2], (16, 2))
        self.assertEqual(gemm._plan(4096, 12288, 1061)[:2], (8, 4))
        self.assertEqual(gemm._plan(4096, 12288, 641)[:2], (16, 2))
        self.assertEqual(gemm._plan(4128, 1536, 1152)[:2], (8, 3))

    def test_prompt_linears_exclude_large_lengths_and_other_graphs(self):
        for n, k in gemm.TEXT:
            for m in (0, 15, 16, 23, 32, 33, 53, 64, 65, 103, 128, 129, 132, 321, 511, 512, 1024):
                wanted = 16 <= m < 512 and (m > 64 or n != 1024)
                self.assertEqual(gemm.supports_prompt((1, m, k), (n, k)), wanted)
                for shape in ((m, k), (2, m, k), (1, m, k // 2)):
                    self.assertFalse(gemm.supports_prompt(shape, (n, k)))
        for n, k in gemm.VISION:
            self.assertFalse(gemm.supports_prompt((1, 70, k), (n, k)))
        with torch.inference_mode(), patch.object(torch, "__version__", "2.9.1+rocm7.2.1"):
            for name in ("Q21_PROMPT_GEMM", "Q21_ENCODER_GEMM"):
                with patch.dict(os.environ, {name: "0"}), prompt_ops() as ops:
                    self.assertIsNone(ops)
            with patch.object(torch, "__version__", "unknown"), prompt_ops() as ops:
                self.assertIsNone(ops)

    def test_prompt_mode_skips_bias_keyword_arguments_and_non_gpu_inputs(self):
        x = torch.randn(1, 4, 4)
        w = torch.randn(4, 4)
        b = torch.randn(4)
        base = F.linear(x, w, b)
        with patch.object(gemm, "linear") as fast, ReferenceOps(prompt=True):
            self.assertTrue(torch.equal(base, F.linear(x, w, b)))
            self.assertTrue(torch.equal(base, F.linear(x, w, bias=b)))
            self.assertTrue(torch.equal(F.linear(x, w), F.linear(x, w, None)))
            fast.assert_not_called()

    def test_padded_groups_keep_native_row_order_even_for_tails(self):
        for m in (
            1,
            37,
            128,
            129,
            175,
            256,
            320,
            384,
            385,
            605,
            641,
            768,
            1024,
            1053,
            1172,
            1558,
            2304,
            4096,
            4128,
        ):
            for n, k in gemm.TEXT | gemm.VISION:
                rows, groups, blocks = gemm._plan(n, k, m)
                self.assertEqual(blocks % groups, 0)
                self.assertGreaterEqual(128 * blocks, n)
                if groups == 4:
                    self.assertEqual(k, 12288)
                count = ((m + 32 * rows - 1) // (32 * rows)) * 32
                lines = []
                for block in range(count):
                    start = (block % 32) * 8 + (block // 32) * rows * 32
                    for i in range(rows):
                        line = start + i % 8 + (i // 8) * 256
                        if line < m:
                            lines.append(line)
                            period = 16 if k == 1152 else 32
                            self.assertEqual(block % period, (line // 8) % period)
                self.assertEqual(sorted(lines), list(range(m)))

    def test_bounds_and_input_types(self):
        for m in (576, 599, 600, 605, 641, 768, 769, 800):
            self.assertEqual(gemm.supports((1, m, 4096), (4096, 4096)), 600 <= m <= 768)
        self.assertTrue(gemm.supports((1, 1024, 4096), (12288, 4096)))
        self.assertTrue(gemm.supports((1, 1061, 4096), (1024, 4096)))
        self.assertTrue(gemm.supports((1, 1163, 4096), (12288, 4096)))
        self.assertTrue(gemm.supports((4128, 1152), (4304, 1152)))
        for n, k in gemm.VISION:
            for rows in (2303, 2304, 2305, 4095, 4096, 4097, 4128, 4129):
                self.assertEqual(gemm.supports((rows, k), (n, k)), rows in (2304, 4096, 4128))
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
        with patch.dict(os.environ, {"Q21_CONVROT": "0"}):
            self.assertIsNone(ReferenceOps().convrot)

    @torch.inference_mode()
    def test_rejects_unverified_convrot_args(self):
        with patch.object(gemm, "program") as build:
            with self.assertRaises(ValueError):
                gemm.restore(torch.zeros(1, 512, dtype=torch.int8), torch.ones(1, 1))
            build.assert_not_called()
        op = ReferenceOps()
        op.convrot = lambda q, s, g, d: (g, d)
        q = torch.zeros(1, dtype=torch.int8).expand(4096, 4096)
        s = torch.ones(4096, 1)
        with patch.object(gemm, "restore") as fast:
            for group, dtype in ((256, 1), (256, 2), (128, 0), (64, 0), (0, 0)):
                self.assertEqual(
                    op.__torch_function__(op.convrot, (), (q, s, group, dtype)), (group, dtype)
                )
            fast.assert_not_called()

    @torch.inference_mode()
    def test_invalid_input_does_not_compile(self):
        with patch.object(gemm, "program") as build:
            with self.assertRaises(ValueError):
                gemm.linear(torch.empty(1), None, None)
            build.assert_not_called()


@unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
class EncoderDeviceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_prompt_projection_matches_fp32_and_never_merges_with_suffix_mode(self):
        for n, k in sorted(gemm.TEXT):
            w = torch.randn(n, k, device="cuda")
            for m in (
                16,
                23,
                32,
                33,
                53,
                64,
                65,
                103,
                128,
                129,
                132,
                196,
                256,
                320,
                321,
                384,
                385,
                511,
                512,
            ):
                x = torch.randn(1, m, k, device="cuda")
                expected = F.linear(x, w)
                with prompt_ops() as ops:
                    actual = F.linear(x, w)
                key = ("Prompt FP32", m, n, k)
                self.assertIsNotNone(ops)
                self.assertEqual(key in ops.layouts.checked, gemm.supports_prompt(x.shape, w.shape))
                self.assertFalse(ops.layouts.disabled)
                self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)), key)
                with self.assertRaises(ValueError):
                    gemm.linear(x, w, None, prompt=True, full_rows=1024 + m)
                with self.assertRaises(ValueError):
                    gemm.linear(x, w, torch.zeros(n, device="cuda"), prompt=True)
            del w

    @torch.inference_mode()
    def test_convrot_matches_native_group_arithmetic_and_scope(self):
        import comfy_kitchen  # noqa: F401

        fn = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype
        ops = ReferenceOps()
        self.assertIs(ops.convrot, fn)
        for n, k in gemm.TEXT:
            q = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
            s = torch.rand(n, 1, device=q.device) * 0.001
            q[0].zero_()
            q[1].fill_(-128)
            s[2].zero_()
            expected = fn(q, s, 256, 0)
            actual = gemm.restore(q, s)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
            with ops:
                via = fn(q, s, 256, 0)
            self.assertTrue(torch.equal(via.view(torch.int32), expected.view(torch.int32)))
            self.assertIn(("ConvRot FP32", n, k), ops.layouts.checked)
            for args in [(q, s.view(-1)), (q.t(), s), (q, s.half())]:
                with self.assertRaises(ValueError):
                    gemm.restore(*args)
            del actual, via, expected, q, s

    @torch.inference_mode()
    def test_batched_patch_projection_preserves_all_fp32_results(self):
        from extensions.qwen21.reference import project

        weight = torch.randn(1152, 3, 2, 16, 16, device="cuda")
        bias = torch.randn(1152, device="cuda")
        for size in (2304, 4096, 4128):
            x = torch.randn(size, 3, 2, 16, 16, device="cuda")
            x[0].zero_()
            x[2].mul_(0.005)
            expected = project(x, weight, bias)
            actual = gemm.patches(x, weight, bias)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)), size)
        for args in [(x, weight, bias[1:]), (x[1:], weight, bias), (x, weight.transpose(-1, -2), bias)]:
            with self.assertRaises(ValueError):
                gemm.patches(*args)

    @torch.inference_mode()
    def test_text_vision_and_tails(self):
        for m, n, k in (
            (605, 4096, 4096),
            (615, 12288, 4096),
            (632, 4096, 12288),
            (641, 1024, 4096),
            (768, 1024, 4096),
            (2304, 4304, 1152),
            (2304, 1152, 4304),
            (2304, 3456, 1152),
            (2304, 1152, 1152),
            (1024, 4096, 4096),
            (1172, 4096, 4096),
            (1172, 12288, 4096),
            (1172, 4096, 12288),
            (1172, 1024, 4096),
            (1111, 12288, 4096),
            (1558, 1024, 4096),
            (1558, 12288, 4096),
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
            x = torch.randn((m, k) if m in (2304, 4096, 4128) else (1, m, k), device="cuda")
            w = torch.randn(n, k, device=x.device)
            bias = torch.randn(n, device=x.device) if m in (2304, 4096, 4128) else None
            expected = F.linear(x, w, bias)
            actual = gemm.linear(x, w, bias)
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)), (m, n, k))
            with self.assertRaises(ValueError):
                gemm.linear(x[..., 1:], w, bias)
            with self.assertRaises(ValueError):
                gemm.linear(x, w.t(), bias)
            del x, w, bias, expected, actual
