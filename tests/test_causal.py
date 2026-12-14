import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from extensions.qwen21 import causal as c
from extensions.qwen21 import encoder_gemm


class PrefixBoundaries(unittest.TestCase):
    def test_large_slot_checks_both_physical_ram_and_commit(self):
        with patch.object(c, "headroom") as counters:
            for value in (None, (1 << 30, 6 << 30), (6 << 30, 1 << 30)):
                counters.return_value = value
                self.assertFalse(c._space(1024))
            counters.return_value = (3 << 30, 1240 << 20)
            self.assertTrue(c._space(512))
            self.assertFalse(c._space(1024))
            counters.return_value = (3 << 30, 2 << 30)
            self.assertTrue(c._space(1024))
            self.assertFalse(c._space(0))

    def test_only_one_known_image_span_and_a_checked_length(self):
        for rows, spans, keep in [
            (1098, [(20, 1032)], 1024),
            (1150, [(12, 1024)], 1024),
            (615, [(20, 576)], 512),
            (1559, [(22, 1032)], 0),
            (576, [(20, 576)], 0),
            (1200, [(22, 1000)], 0),
            (1200, [(2, 576), (600, 576)], 0),
            (1100, [(100, 1032)], 0),
            (1200, [], 0),
        ]:
            self.assertEqual(c._keep(rows, spans), keep)
            self.assertEqual(keep % 256, 0)

    def test_state_needs_all_layers_and_exact_bytes(self):
        x = torch.tensor([1.0, 0.0])
        signature = (c._cpu(x),)
        full = c._State(signature, (None,) * (c.DEPTH - c.START), x, x)
        self.assertTrue(full.matches((x,)))
        x[1] = -0.0
        self.assertFalse(full.matches((x,)))
        self.assertFalse(full.matches((x.to(torch.float64),)))
        self.assertFalse(full.matches(()))
        self.assertFalse(c._State(signature, (), x, x).matches(signature))

    def test_original_mask_extent_and_query_offsets(self):
        q = torch.ones(1, 32, 3, 128)
        k = torch.ones(1, 8, 7, 128)
        mask = torch.zeros(1, 1, 7, 7)
        result = torch.randn(1, 7, 4096)
        fn = Mock(return_value=result)
        args = dict(skip_reshape=True, enable_gqa=True, mask=mask[:, :, 4:])
        out = c._attention(fn, mask, 4, q, k, k, 32, **args)
        expanded, key, value, heads = fn.call_args.args
        self.assertIs(fn.call_args.kwargs["mask"], mask)
        self.assertEqual((heads, expanded.shape), (32, (1, 32, 7, 128)))
        self.assertEqual(torch.count_nonzero(expanded[:, :, :4]), 0)
        self.assertTrue(torch.equal(expanded[:, :, 4:], q))
        self.assertTrue(torch.equal(key, k) and torch.equal(value, k))
        self.assertTrue(torch.equal(out, result[:, 4:]))
        with self.assertRaises(c._Retry):
            c._attention(fn, mask, 4, q, k, k, 16, **args)

    def test_no_replay_on_opt_out_or_nested_encode(self):
        invoke = Mock(return_value=10)
        with patch.dict(os.environ, Q21_RELOAD_CACHE="1", Q21_CAUSAL="0"):
            self.assertEqual(c.encode_positive(None, None, invoke), 10)
        with patch.dict(os.environ, Q21_RELOAD_CACHE="1", Q21_CAUSAL="1"):
            self.assertEqual(c.encode_positive(None, NS(accelerate=True, suffix=1), invoke), 10)
        self.assertEqual(invoke.call_count, 2)

    def test_projection_scope_restored_on_surprising_shape_or_interrupt(self):
        ops = NS(suffix=None)
        inputs = dict(
            x=torch.zeros(1, 6, 2),
            attention_mask=torch.zeros(1, 1, 6, 6),
            freqs_cis=[torch.zeros(1, 6, 4)],
            optimized_attention=None,
        )
        cache = (torch.zeros(1), torch.zeros(1))
        with self.assertRaises(c._Retry):
            c._suffix(ops, lambda **kw: (kw["x"], None), inputs, 4, cache)
        self.assertIsNone(ops.suffix)
        with self.assertRaises(KeyboardInterrupt):
            c._suffix(ops, Mock(side_effect=KeyboardInterrupt), inputs, 4, cache)
        self.assertIsNone(ops.suffix)

    def test_hook_scope_clean_on_failure_and_other_owner_preserved(self):
        class Layer:
            def forward(self):
                return 1

        layers = [Layer() for _ in range(c.DEPTH)]
        owner = Mock()

        def invoke():
            self.assertNotIn("forward", vars(layers[2]))
            self.assertIn("forward", vars(layers[3]))
            layers[17].forward = owner
            raise ValueError("cancel")

        with self.assertRaisesRegex(ValueError, "cancel"):
            c._Pass(None, None).run(layers, invoke)
        self.assertEqual([i for i, layer in enumerate(layers) if "forward" in vars(layer)], [17])
        self.assertIs(layers[17].forward, owner)

    def test_mismatch_restarts_the_entire_encode_without_wrappers(self):
        class Layer:
            def forward(self, **kwargs):
                return kwargs["x"].add_(1), None

        layers = [Layer() for _ in range(c.DEPTH)]
        model = NS(layers=layers, modules=lambda: iter(layers))
        tf = NS(model=model, visual=NS(deepstack_visual_indexes=[8, 16, 24]))
        enc = NS(transformer=tf, image_spans=[(22, 576)], layer="hidden", layer_idx=-1)
        clip = NS(cond_stage_model=NS(qwen3vl_8b=enc))
        verified = {("FP32", 1, 605, k, n, False) for n, k in encoder_gemm.TEXT}
        ops = NS(accelerate=True, suffix=None, layouts=NS(checked=verified))
        sig = (torch.zeros(1),)
        original = c._State(sig, (None,) * (c.DEPTH - c.START), torch.full((1, 512, 1), 4.0), None)
        entries = {"causal": original}
        wrapped = []

        def invoke():
            wrapped.append("forward" in vars(layers[3]))
            x = torch.zeros(1, 605, 1)
            for layer in layers:
                x, _ = layer.forward(
                    x=x,
                    attention_mask=None,
                    freqs_cis=None,
                    optimized_attention=None,
                    past_key_value=None,
                )
            return x

        with (
            patch.dict(os.environ, Q21_RELOAD_CACHE="1", Q21_CAUSAL="1"),
            patch.dict(sys.modules, {"comfy.text_encoders.llama": NS(TransformerBlock=Layer)}),
            patch.object(c, "_signature", return_value=sig),
            patch.object(c, "_space", return_value=True),
            patch.object(c.reload_cache, "current", return_value=entries),
            patch.object(c, "_suffix", return_value=torch.zeros(1, 93, 1)),
        ):
            result = c.encode_positive(clip, ops, invoke)
        self.assertEqual(wrapped, [True, False])
        self.assertTrue(torch.all(result == c.DEPTH))
        self.assertIs(entries["causal"], original)
        self.assertTrue(all("forward" not in vars(layer) for layer in layers))


@unittest.skipUnless(os.getenv("Q21_TEST_HIP") == "1", "requires Radeon")
class DeviceParity(unittest.TestCase):
    @torch.inference_mode()
    def test_causal_suffix_preserves_fp32_rotation(self):
        for rows, keep in ((605, 512), (641, 512), (1098, 1024), (1199, 1024), (1558, 1024)):
            for n, k in encoder_gemm.TEXT:
                x = torch.randn(1, rows, k, device="cuda")
                w = torch.randn(n, k, device="cuda")
                expected = encoder_gemm.linear(x, w, None)[:, keep:]
                tail = encoder_gemm.linear(x[:, keep:], w, None, full_rows=rows)
                self.assertTrue(c._same(expected, tail), (rows, n, k))
                with self.assertRaises(ValueError):
                    encoder_gemm.linear(x[:, keep - 1 :], w, None, full_rows=rows)
                del x, w, expected, tail
