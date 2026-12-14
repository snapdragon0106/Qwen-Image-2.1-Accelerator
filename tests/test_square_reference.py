import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from extensions.qwen21 import layout, prefix, wave


def tensor(rows):
    return SimpleNamespace(
        shape=(1, rows, 32, 128), ndim=4, is_cuda=True, device="cuda", dtype=torch.bfloat16
    )


class SquareReferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_square_prefix_is_opt_in_and_keeps_original_limits(self):
        q = tensor(4096)
        self.assertFalse(prefix.eligible(q, q, q, q, q, 32))
        for rows in (4095, 4096, 4104, 4608, 4609):
            p = tensor(rows)
            self.assertEqual(
                prefix.eligible(q, q, q, p, p, 32, square_reference=True), 4096 <= rows <= 4608
            )
        for invalid in (tensor(4128), tensor(4095)):
            self.assertFalse(prefix.eligible(q, q, invalid, q, q, 32, square_reference=True))
        legacy = tensor(4128)
        self.assertTrue(prefix.eligible(legacy, legacy, legacy, legacy, legacy, 32))

    def test_square_fallback_does_not_launch_fixed_length_join(self):
        layouts = layout.Layouts()
        layouts.square_reference = True
        layouts.blocks = Mock()
        p = torch.arange(4104).view(1, -1, 1, 1)
        current = p[:, :4096] + 10000
        actual = prefix.pack(layouts, p, current)
        self.assertTrue(torch.equal(actual, torch.cat((p, current), dim=1).transpose(1, 2)))
        layouts.blocks.join.assert_not_called()

    @torch.inference_mode()
    def test_tile_and_gate_lengths_without_enabling_text_attention(self):
        layouts = layout.Layouts()
        self.assertFalse(getattr(layouts, "square_reference", True))
        self.assertEqual(layouts.image_tokens, 4128)
        layouts.square_reference = True
        self.assertFalse(layouts.text_wave)
        self.assertEqual(layouts.image_tokens, 4096)
        layouts.wave = object()
        weight = SimpleNamespace(shape=(4096, 12288), tensor_type=SimpleNamespace(name="Q8_0"))
        x = tensor(4096)
        x.ndim, x.shape, x.is_contiguous = 3, (1, 4096, 12288), lambda: True
        calls = []

        def run(x):
            calls.append(layouts.tiled)
            layouts.applied = layouts.tiled
            return torch.ones(1)

        for _ in range(2):
            layouts.linear(SimpleNamespace(weight=weight), run, x)
        self.assertEqual(calls, [True, False, True])
        self.assertIn(("Q8 tile", 4096, 4096, 12288), layouts.checked)

    @torch.inference_mode()
    def test_wave_dispatch_rejects_invalid_shapes_before_launch(self):
        program = wave.Wave.__new__(wave.Wave)
        program._valid = Mock(return_value=True)
        program._attention = Mock(return_value=torch.zeros(1))
        q = tensor(4096)
        p = tensor(4104)
        layouts = layout.Layouts()
        layouts.square_reference = True
        layouts.wave = program
        fallback = Mock(return_value=torch.zeros(1))
        prefix.wave_attention(layouts, q, q, q, p, p, fallback)
        self.assertIn(("WMMA", 4096, 4104), layouts.checked)
        self.assertEqual(program._attention.call_count, 1)
        for rows in (4095, 4609):
            with self.assertRaises(ValueError):
                program.attention(q, q, q, tensor(rows), tensor(rows), square_reference=True)
        self.assertEqual(program._attention.call_count, 1)

    @unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires verified Radeon")
    @torch.inference_mode()
    def test_square_wmma_matches_reference_bits(self):
        def sample(rows):
            return torch.randn(1, rows, 32, 128, dtype=torch.bfloat16, device="cuda")

        q, k, v = (sample(4096) for _ in range(3))
        program = wave.load_wave(q.device)
        self.assertIsNotNone(program)
        for rows in (4104, 4163):
            pk, pv = sample(rows), sample(rows)
            expected = (
                F.scaled_dot_product_attention(
                    q.transpose(1, 2), prefix.joined(pk, k), prefix.joined(pv, v)
                )
                .transpose(1, 2)
                .flatten(2)
            )
            actual = program.attention(q, k, v, pk, pv, square_reference=True)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
