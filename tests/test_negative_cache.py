import gc
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from uuid import uuid4
from weakref import ref

import torch

from extensions.qwen21 import negative_cache as nc


class Holder:
    pass


def sample():
    image = torch.ones(1, 2, 2, 3)
    embed = {"type": "image", "data": image, "original_type": "image"}
    tokens = {"qwen3vl_8b": [[(embed, 1.0), (21, 1.0)]], "keep_vision": False}
    clip = Holder()
    clip.use_clip_schedule = False
    clip.layer_idx = clip.apply_hooks_to_conds = None
    clip.tokenizer_options = {}
    tf = torch.nn.Module()
    tf.model = torch.nn.Identity()
    tf.visual = torch.nn.Identity()
    tf.eval()
    stage = clip.cond_stage_model = torch.nn.Module()
    stage.qwen3vl_8b = NS(transformer=tf, image_spans=[(11, 100)])
    stage.model_lowvram = False
    p = clip.patcher = Holder()
    p.model = stage
    p.load_device = torch.device("cuda:0")
    p.patches_uuid = stage.current_weight_patches_uuid = uuid4()
    p.patches = p.hook_patches = p.weight_wrapper_patches = p.injections = {}
    p.forced_hooks = p.current_hooks = None
    return clip, tokens


@patch.dict(os.environ, {"Q21_NEGATIVE_CACHE": "1", "Q21_VISION_CACHE": "1", "Q21_REFERENCE": "1"})
class NegativeCacheTests(unittest.TestCase):
    def setUp(self):
        self.clip, self.tokens = sample()
        self.calls = 0
        self.enterContext(patch.object(nc, "_runtime_ok", lambda clip: True))

    def encode(self):
        self.calls += 1
        return [[torch.ones(1, 2, 4096), {"image_slots": [1], "pooled_output": None}]]

    @torch.inference_mode()
    def run_cached(self):
        return nc.encode_negative(self.clip, self.tokens, self.encode)

    @torch.inference_mode()
    def test_direct_text_negatives_stay_on_the_same_loader(self):
        tokens = {"qwen3vl_8b": [[(81, 1.0)]], "keep_vision": True}
        stage = self.clip.cond_stage_model.qwen3vl_8b
        stage.image_spans = []
        stage.transformer.visual = None
        self.assertIsNone(nc._key(self.clip, {**tokens, "keep_vision": False}, text=True))
        calls = []

        def encode():
            calls.append(1)
            return [[torch.full((1, 9, 4096), float(len(calls))), {"pooled_output": None}]]

        def run():
            return nc.encode_negative(self.clip, tokens, encode, text=True)[0][0]

        with (
            patch.dict(os.environ, Q21_TEXT_NEGATIVE="1"),
            patch.object(nc.reload_cache, "current", side_effect=AssertionError),
        ):
            run().zero_()
            self.assertTrue(torch.all(run() == 1))
            tokens["qwen3vl_8b"][0][0] = (82, 1.0)
            self.assertTrue(torch.all(run() == 2))
            self.clip.patcher.patches_uuid = self.clip.cond_stage_model.current_weight_patches_uuid = (
                uuid4()
            )
            self.assertTrue(torch.all(run() == 3))
            with patch.dict(os.environ, Q21_TEXT_NEGATIVE="0"):
                self.assertTrue(torch.all(run() == 4))
            stage.image_spans = [(11, 100)]
            run()
            run()
            self.assertEqual(len(calls), 6)
            self.assertIsNone(nc._key(self.clip, self.tokens, text=True))
            self.assertIsNone(nc._copy(self.encode(), text=True))
            self.assertIsNone(nc._copy([[torch.zeros(1, 8, 4096), {"pooled_output": None}]], text=True))

    @torch.inference_mode()
    def test_cache_snapshots_before_latents_and_returns_independent_copies(self):
        for _ in range(3):
            result = self.run_cached()
            cond, meta = result[0]
            self.assertTrue(torch.equal(cond, torch.ones_like(cond)))
            self.assertEqual(meta, {"image_slots": [1], "pooled_output": None})
            cond.zero_()
            meta["image_slots"].clear()
            meta["reference_latents"] = [torch.zeros(1)]
        self.assertEqual(self.calls, 1)

    def test_full_negative_token_and_image_content(self):
        self.run_cached()
        self.tokens = sample()[1]
        self.run_cached()
        self.assertEqual(self.calls, 1)
        row = self.tokens["qwen3vl_8b"][0]
        row[1] = (22, 1.0)
        self.run_cached()
        row[0][0]["data"].view(torch.int32)[0, 1, 1, 1] += 1
        self.run_cached()
        row[0][0]["data"] = row[0][0]["data"].reshape(1, 1, 4, 3)
        self.run_cached()
        self.assertEqual(self.calls, 4)

    def test_model_revision_and_mutable_options(self):
        self.run_cached()
        p = self.clip.patcher
        stage = p.model
        tf = stage.qwen3vl_8b.transformer
        p.patches_uuid = stage.current_weight_patches_uuid = uuid4()
        self.run_cached()
        tf.visual = torch.nn.Identity().eval()
        self.run_cached()
        tf.model = torch.nn.Identity().eval()
        self.run_cached()
        self.assertEqual(self.calls, 4)
        for obj, name, value in (
            (self.clip, "layer_idx", 1),
            (self.clip, "apply_hooks_to_conds", object()),
            (self.clip, "use_clip_schedule", True),
            (p, "forced_hooks", object()),
            (p, "patches", {"custom": 1}),
            (tf, "training", True),
            (stage, "model_lowvram", True),
        ):
            with patch.object(obj, name, value):
                before = self.calls
                self.run_cached()
                self.run_cached()
                self.assertEqual(self.calls, before + 2)
        weak = ref(stage)
        del self.clip, p, stage, tf, obj
        gc.collect()
        self.assertIsNone(weak())

    def test_disabled_nonstock_and_ambiguous_inputs(self):
        self.run_cached()
        with patch.object(nc, "_runtime_ok", return_value=False):
            self.run_cached()
        nc.encode_negative(self.clip, self.tokens, self.encode)
        for name in ("Q21_NEGATIVE_CACHE", "Q21_VISION_CACHE", "Q21_REFERENCE"):
            with patch.dict(os.environ, {name: "0"}):
                self.run_cached()
        self.assertEqual(self.calls, 6)
        row = self.tokens["qwen3vl_8b"][0]
        for unsupported in (
            {"qwen3vl_8b": [row], "keep_vision": True},
            {"qwen3vl_8b": [row * 2], "keep_vision": False},
            {"qwen3vl_8b": [[row[0], (21, 0.2)]], "keep_vision": False},
            {**self.tokens, "extra": True},
        ):
            self.tokens = unsupported
            before = self.calls
            self.run_cached()
            self.run_cached()
            self.assertEqual(self.calls, before + 2)

    def test_only_known_unscheduled_cpu_output_is_reusable(self):
        cond, meta = self.encode()[0]
        for value in (
            [(cond, meta)],
            [[cond[:, :, ::2], meta]],
            [[cond.half(), meta]],
            [[cond, {**meta, "hooks": True}]],
            [[cond, {**meta, "pooled_output": cond}]],
            [[cond, {**meta, "image_slots": [1, 2]}]],
            [[cond, meta], [cond, meta]],
            [[torch.empty(1, 1025, 4096), meta]],
        ):
            with self.subTest(metadata=type(value)):
                self.assertIsNone(nc._copy(value))

    def test_changes_during_encode_prevent_publication(self):
        def changing():
            self.clip.cond_stage_model.qwen3vl_8b.image_spans = [(13, 100)]
            return self.encode()

        with torch.inference_mode():
            nc.encode_negative(self.clip, self.tokens, changing)
        self.clip.cond_stage_model.qwen3vl_8b.image_spans = [(11, 100)]
        self.run_cached()
        self.assertEqual(self.calls, 2)

    @torch.inference_mode()
    def test_cache_failure_falls_back_without_retrying_encoder_errors(self):
        with patch.object(nc, "_copy", side_effect=MemoryError):
            self.run_cached()
        self.run_cached()
        with patch.object(nc, "_copy", side_effect=RuntimeError):
            self.run_cached()
        self.assertEqual(self.calls, 3)
        self.tokens["qwen3vl_8b"][0][1] = (22, 1.0)
        with patch.object(self, "encode", side_effect=RuntimeError("encode")) as error:
            with self.assertRaisesRegex(RuntimeError, "encode"):
                self.run_cached()
            self.assertEqual(error.call_count, 1)
