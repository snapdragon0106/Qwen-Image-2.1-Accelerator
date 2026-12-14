import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from extensions.qwen21 import layout, prefix


class WaveTests(unittest.TestCase):
    def test_pack_dispatches_neighboring_heads_before_next_token_tile(self):
        from extensions.qwen21.wave import Wave

        op = Wave.__new__(Wave)
        op._run = Mock()
        op.pack = object()
        k = torch.empty((1, 4096, 4096), device="meta", dtype=torch.bfloat16)
        keys, values = op._pack(k, k, k, k, 17)
        self.assertEqual(keys.shape, (32, 258, 16, 128))
        self.assertEqual(values.shape, keys.shape)
        op._run.assert_called_once_with(op.pack, 32, 258, 256, k, k, k, k, keys, values, 17, 4113)

    @torch.inference_mode()
    def test_first_step_projections_require_verified_prefix_and_check_each_length(self):
        layouts = layout.Layouts()
        layouts.wave = Mock()
        calls = []
        layer = SimpleNamespace(
            weight=SimpleNamespace(shape=(12288, 4096), tensor_type=SimpleNamespace(name="Q8_0"))
        )

        def run(x):
            calls.append(layouts.tiled)
            layouts.applied = layouts.tiled
            return torch.tensor([int(layouts.tiled and x.shape[1] == 4253)])

        def count(rows):
            calls.clear()
            x = SimpleNamespace(
                ndim=3,
                shape=(1, rows, 4096),
                dtype=torch.bfloat16,
                is_cuda=True,
                is_contiguous=lambda: True,
            )
            self.assertEqual(layouts.linear(layer, run, x).item(), 0)
            return tuple(calls)

        self.assertEqual(count(4254), (False,))
        layouts.prefix_base = 4128
        self.assertEqual(count(4254), (True, False))
        self.assertEqual(count(4254), (True,))
        self.assertEqual(count(4253), (True, False))
        self.assertEqual(count(4253), (False,))
        self.assertEqual(count(4640), (True, False))
        self.assertEqual(count(4641), (False,))
        self.assertEqual(count(39), (False,))
        layouts.prefix_base = 0
        self.assertEqual(count(9), (True, False))
        self.assertEqual(count(512), (True, False))
        self.assertEqual(count(513), (False,))
        self.assertEqual(count(0), (False,))
        layouts.wave_gemm = False
        self.assertEqual(count(9), (False,))

    def test_text_wave_only_for_single_square_q8(self):
        from extensions.qwen21.engine import text_wave_eligible

        kind = SimpleNamespace(name="Q8_0")
        layer = SimpleNamespace(weight=SimpleNamespace(tensor_type=kind))
        block = SimpleNamespace(attn=SimpleNamespace(to_q=layer))
        model = SimpleNamespace(inner_dim=4096, transformer_blocks=[block] * 32)
        samples = SimpleNamespace(shape=(1, 64, 64, 64))
        args = [None] * 7 + [{"samples": samples}]
        with patch.dict(os.environ, {"Q21_TEXT_WAVE": "1"}):
            self.assertTrue(text_wave_eligible(model, args))
            self.assertFalse(text_wave_eligible(model, []))
            self.assertFalse(text_wave_eligible(model, args[:7] + [{}]))
            samples.shape = (1, 64, 48, 86)
            self.assertFalse(text_wave_eligible(model, args))
            samples.shape = (1, 64, 64, 64)
            kind.name = "Q4_K"
            self.assertFalse(text_wave_eligible(model, args))
        with patch.dict(os.environ, {"Q21_TEXT_WAVE": "0"}):
            kind.name = "Q8_0"
            self.assertFalse(text_wave_eligible(model, args))

    @torch.inference_mode()
    def test_text_attention_checks_each_length_and_reverts_on_mismatch(self):
        layouts = layout.Layouts()
        layouts.text_wave = True
        layouts.wave = Mock()
        layouts.wave.text_attention.return_value = torch.ones(1)
        q = Mock(shape=(1, 4096, 4096), dtype=torch.bfloat16, is_cuda=True)
        fn = Mock(__name__="attention_pytorch")
        with patch.object(layout, "packed_attention", return_value=torch.zeros(1)) as old:
            fn.return_value = torch.zeros(1)
            for n in (4105, 4105, 4135):
                k = Mock(shape=(1, n, 4096), ndim=3)
                self.assertEqual(layouts.attention(fn, q, k, k, 32).item(), 0)
            self.assertEqual(old.call_count, 3)
            self.assertEqual(layouts.wave.text_attention.call_count, 2)
            for opts in ({"scale": 0.125}, {"skip_output_reshape": True}, {"mask": True}):
                layouts.attention(fn, q, k, k, 32, **opts)
            self.assertEqual(layouts.wave.text_attention.call_count, 2)

    def test_vector_switch_keeps_beta8_and_beta9_separate(self):
        from extensions.qwen21 import wave

        device = Mock(type="cuda")
        self.addCleanup(wave._compiled.cache_clear)
        with patch.dict(os.environ, {"Q21_WAVE": "1"}), patch.object(wave, "Wave") as build:
            build.side_effect = [object(), object()]
            os.environ.pop("Q21_VECTOR", None)
            default = wave.load_wave(device)
            build.assert_called_once_with(device, vector=True)
            os.environ["Q21_VECTOR"] = "0"
            self.assertIsNot(wave.load_wave(device), default)
            build.assert_called_with(device, vector=False)
            os.environ["Q21_VECTOR"] = "1"
            self.assertIs(wave.load_wave(device), default)
            self.assertEqual(build.call_count, 2)

    def test_microbenchmark_rejects_different_bits_before_timing(self):
        from tools.bench_wave import compare

        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare(
                "zero",
                lambda: torch.zeros(1, dtype=torch.bfloat16),
                lambda: -torch.zeros(1, dtype=torch.bfloat16),
            )

    def test_attention_mismatch_and_failure_disable_only_one_length(self):
        for error in (torch.zeros(2), RuntimeError("launch failed")):
            layouts = layout.Layouts()
            wave = Mock()
            layouts.wave = wave
            wave.attention.side_effect = [error, torch.ones(2), torch.ones(2)]
            x = torch.empty(1, 4128, 32, 128, device="meta")
            y = torch.empty(1, 4245, 32, 128, device="meta")
            fallback = Mock(return_value=torch.ones(2))
            for pk in (x, x, y, y):
                result = prefix.wave_attention(layouts, x, x, x, pk, pk, fallback)
                self.assertTrue(torch.equal(result, torch.ones(2)))
            self.assertEqual(wave.attention.call_count, 3)
            self.assertEqual(fallback.call_count, 3)

    def test_wave_disabled_or_unsupported(self):
        from extensions.qwen21.wave import load_wave

        with patch.dict(os.environ, {"Q21_WAVE": "0"}), patch("extensions.qwen21.wave.Wave") as load:
            self.assertIsNone(load_wave(torch.device("cuda:0")))
            load.assert_not_called()
        self.assertIsNone(load_wave(torch.device("cpu")))

    @torch.inference_mode()
    def test_rectangular_gemm_restores_state_and_uses_native_after_mismatch(self):
        layouts = layout.Layouts()
        layouts.wave = object()
        weight = SimpleNamespace(shape=(4096, 12288), tensor_type=SimpleNamespace(name="Q8_0"))
        layer = SimpleNamespace(weight=weight)
        x = SimpleNamespace(
            ndim=3,
            shape=(1, 4128, 12288),
            dtype=torch.bfloat16,
            is_cuda=True,
            is_contiguous=lambda: True,
        )
        calls = []

        def run(x):
            calls.append(layouts.tiled)
            layouts.applied = layouts.tiled
            return torch.tensor([float(layouts.tiled)])

        for _ in range(2):
            self.assertEqual(layouts.linear(layer, run, x).item(), 0)
        self.assertEqual(calls, [True, False, False])
        self.assertFalse(layouts.tiled)
        self.assertIsNone(layouts.target)


@unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
class WaveDeviceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_pack_reference_split_tail_and_all_bf16_bits(self):
        for count, current in ((0, 32), (0, 33), (17, 16), (31, 17), (33, 30)):
            tokens = count + current
            tiles = (tokens + 15) // 16

            def source():
                data = torch.randint(-32768, 32768, (1, tokens, 32, 128), dtype=torch.int16)
                data = data.to(self.device)
                padded = F.pad(data, (0, 0, 0, 0, 0, tiles * 16 - tokens))
                bits = data.view(torch.bfloat16)
                return bits[:, :count], bits[:, count:], padded

            pk, k, raw_k = source()
            pv, v, raw_v = source()
            keys, values = self.wave._pack(k, v, pk, pv, count)
            want_k = raw_k.view(tiles, 16, 32, 16, 8).permute(2, 0, 3, 1, 4)
            want_v = raw_v.view(tiles, 2, 8, 32, 8, 2, 8).permute(3, 0, 4, 1, 5, 6, 2)
            self.assertTrue(torch.equal(keys.view(torch.int16), want_k.reshape_as(keys)))
            self.assertTrue(torch.equal(values.view(torch.int16), want_v.reshape_as(values)))

    @torch.inference_mode()
    def test_text_attention_matches_packed_kv(self):
        def rand(n):
            return torch.randn((1, n, 4096), dtype=torch.bfloat16, device=self.device)

        q = rand(4096)
        for n in (4096, 4105, 4135, 4608):
            k, v = rand(n), rand(n)
            expected = (
                F.scaled_dot_product_attention(
                    q.view(1, 4096, 32, 128).transpose(1, 2),
                    k.view(1, n, 32, 128).transpose(1, 2).contiguous(),
                    v.view(1, n, 32, 128).transpose(1, 2).contiguous(),
                )
                .transpose(1, 2)
                .reshape_as(q)
            )
            actual = self.wave.text_attention(q, k, v)
            self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
        with self.assertRaises(ValueError):
            self.wave.text_attention(q, k, v[:, :-1])

    @classmethod
    def setUpClass(cls):
        from extensions.qwen21.wave import Wave

        cls.device = torch.device("cuda:0")
        cls.wave = Wave(cls.device, vector=True)
        cls.beta8 = Wave(cls.device, vector=False)

    @torch.inference_mode()
    def test_square_region_attention_preserves_every_bit(self):
        def rand(n):
            return torch.randn((1, n, 32, 128), dtype=torch.bfloat16, device=self.device)

        q, k, v = [rand(2304) for _ in range(3)]
        for n in (2304, 2319, 2340, 2816):
            pk, pv = rand(n), rand(n)
            expected = (
                F.scaled_dot_product_attention(
                    q.transpose(1, 2), prefix.joined(pk, k), prefix.joined(pv, v)
                )
                .transpose(1, 2)
                .flatten(2)
            )
            actual = self.wave.attention(q, k, v, pk, pv, square_reference=True)
            self.assertTrue(
                torch.equal(expected.contiguous().view(torch.int16), actual.view(torch.int16))
            )
            with self.assertRaises(ValueError):
                self.wave.attention(q, k, v, pk, pv)

    @torch.inference_mode()
    def test_max_vote_detects_an_update_in_either_half_and_the_masked_tail(self):
        # Equal logits establish a long run of unchanged maxima. Then let
        # just one half, and finally the last unmasked key, set a new high.
        q = torch.zeros((1, 4128, 32, 128), dtype=torch.bfloat16, device=self.device)
        q[..., 0] = 1
        pk = torch.zeros((1, 4143, 32, 128), dtype=q.dtype, device=q.device)
        k = torch.zeros_like(q)
        v = torch.randn_like(q)
        pv = torch.randn_like(pk)
        pk[:, 1600, ::2, 0] = 24
        pk[:, 1608, 1::2, 0] = 36
        k[:, -1, :, 0] = 48
        actual = self.wave.attention(q, k, v, pk, pv)
        expected = (
            F.scaled_dot_product_attention(q.transpose(1, 2), prefix.joined(pk, k), prefix.joined(pv, v))
            .transpose(1, 2)
            .flatten(2)
        )
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.contiguous().view(torch.int16)))

    @torch.inference_mode()
    def test_padded_and_aligned_attention_match_all_bits(self):
        def rand(n):
            return torch.randn((1, n, 32, 128), dtype=torch.bfloat16, device=self.device)

        q, k, v = [rand(4128) for _ in range(3)]
        for n, scale in ((4128, 1), (4129, 0), (4245, 1), (4245, 4), (4303, 2), (4368, 4), (4640, 1)):
            pk, pv = rand(n), rand(n)
            ref = (
                F.scaled_dot_product_attention(
                    (q * scale).transpose(1, 2),
                    prefix.joined(pk * scale, k * scale),
                    prefix.joined(pv, v),
                )
                .transpose(1, 2)
                .flatten(2)
            )
            for version, wave in (("Beta 8", self.beta8), ("Beta 9", self.wave)):
                with self.subTest(version=version, n=n, scale=scale):
                    actual = wave.attention(q * scale, k * scale, v, pk * scale, pv)
                    self.assertTrue(
                        torch.equal(ref.contiguous().view(torch.int16), actual.view(torch.int16))
                    )
        for bad in (q[:, 1:], q.float(), q.transpose(1, 2), q._neg_view()):
            with self.assertRaises(ValueError):
                self.wave.attention(bad, k, v, pk, pv)
        with self.assertRaises(ValueError):
            self.wave.attention(q, k, v, pk, pv[:, 1:])

    @torch.inference_mode()
    def test_q8_tiles_match_decoder_and_gemm(self):
        from extensions.qwen21.hip import HipDecoder

        decoder = HipDecoder(self.device)
        for shape in ((4096, 4096), (12288, 4096), (4096, 12288)):
            n, k = shape
            data = torch.randint(0, 256, (n * k // 32, 34), dtype=torch.uint8, device=self.device)
            data[:, :2] = torch.randn((data.shape[0], 1), device=self.device, dtype=torch.float16).view(
                torch.uint8
            )
            weight = decoder.decode(data, "Q8_0", shape, torch.bfloat16)
            result = self.wave.decode(data, shape)
            self.assertTrue(result.t().is_contiguous())
            self.assertTrue(torch.equal(result.view(torch.int16), weight.view(torch.int16)))
            x = torch.randn((1, 4640, k), device=self.device, dtype=torch.bfloat16)
            for rows in (9, 39, 512, 4096, 4111, 4128, 4201, 4254, 4640):
                self.assertTrue(
                    torch.equal(
                        F.linear(x[:, :rows], result).view(torch.int16),
                        F.linear(x[:, :rows], weight).view(torch.int16),
                    )
                )
            del x, weight, result
        for bad in (data[1:], data.t(), data.view(torch.int16)):
            with self.assertRaises(ValueError):
                self.wave.decode(bad, shape)
        with self.assertRaises(ValueError):
            self.wave.decode(data, (1, data.numel()))
