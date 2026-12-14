import gc
from importlib.util import find_spec
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from uuid import uuid4
from weakref import ref

import torch

from extensions.qwen21 import negative_cache, reload_cache as rc, vision_cache
from extensions.qwen21.residency import can_restore_full, fit_encoder


class Holder:
    pass


class Transformer(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.calls = 0
        self.visual = torch.nn.Identity()
        self.model = torch.nn.Identity()
        self.register_buffer("scale", torch.tensor(float(value)))
        self.register_buffer("quant", torch.arange(32, dtype=torch.int8))
        self.eval()

    def preprocess_embed(self, embed, device):
        self.calls += 1
        image = embed["data"].flatten()
        return image, {"grid": torch.tensor([1, 2, 2]), "deepstack": [image] * 3}


def loaded(value=1):
    clip = Holder()
    clip.layer_idx = clip.apply_hooks_to_conds = None
    clip.tokenizer_options = {}
    clip.use_clip_schedule = False
    p = clip.patcher = Holder()
    m = p.model = clip.cond_stage_model = Holder()
    m.qwen3vl_8b = NS(transformer=Transformer(value), image_spans=[(2, 12)])
    m.model_lowvram = False
    p.load_device = torch.device("cpu")
    p.patches_uuid = m.current_weight_patches_uuid = uuid4()
    p.patches = p.hook_patches = p.weight_wrapper_patches = p.injections = {}
    p.forced_hooks = p.current_hooks = None
    return clip


@unittest.skipUnless(find_spec("blake3"), "optional BLAKE3 dependency")
@patch.dict(
    os.environ,
    {"Q21_REFERENCE": "1", "Q21_RELOAD_CACHE": "1", "Q21_VISION_CACHE": "1", "Q21_NEGATIVE_CACHE": "1"},
)
class ReloadTests(unittest.TestCase):
    def setUp(self):
        self.owner = Holder()
        self.enterContext(patch.object(negative_cache, "_runtime_ok", lambda clip: True))
        self.enterContext(torch.inference_mode())
        self.images = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 3)
        self.calls = 0

    def encode(self):
        self.calls += 1
        return [[torch.ones(1, 1, 4096), {"pooled_output": None, "image_slots": [1]}]]

    def run_one(self, clip, token=7, *, overlap=False):
        tf = clip.cond_stage_model.qwen3vl_8b.transformer
        embed = {"type": "image", "data": self.images, "original_type": "image"}
        tokens = {"qwen3vl_8b": [[(embed, 1.0), (token, 1.0)]], "keep_vision": False}
        with rc.share_results(clip, self.owner, {"image_1": self.images}, 1024, overlap=overlap):
            with vision_cache.cached_vision(clip, tokens):
                x, _ = tf.preprocess_embed(embed, device="cpu")
            cond = negative_cache.encode_negative(clip, tokens, self.encode)
            self.assertTrue(torch.equal(x, self.images.flatten()))
            self.assertEqual(cond[0][0].sum(), 4096)
            cond[0][0].zero_()
        return tf.calls, self.calls

    def test_reloaded_weights_match_without_retaining_the_old_model(self):
        clip = loaded()
        weak = ref(clip)
        self.assertEqual(self.run_one(clip), (1, 1))
        del clip
        gc.collect()
        self.assertIsNone(weak())
        self.assertEqual(self.run_one(loaded()), (0, 1))
        self.assertEqual(self.run_one(loaded(), token=8), (0, 2))
        self.images.view(torch.int32)[0, 0, 0, 0] += 1
        self.assertEqual(self.run_one(loaded(), token=8), (1, 3))

    def test_modified_weight_or_scale_and_different_owner_are_misses(self):
        self.run_one(loaded())
        self.assertEqual(self.run_one(loaded(2)), (1, 2))
        clip = loaded(2)
        clip.cond_stage_model.qwen3vl_8b.transformer.quant[-1] += 1
        self.assertEqual(self.run_one(clip), (1, 3))
        old = ref(self.owner)
        self.owner = Holder()
        gc.collect()
        self.assertIsNone(old())
        self.assertEqual(self.run_one(loaded(2)), (1, 4))

    def test_in_place_scale_change_invalidates_both_local_entries(self):
        clip = loaded()
        self.assertEqual(self.run_one(clip), (1, 1))
        self.assertEqual(self.run_one(clip), (1, 1))
        clip.cond_stage_model.qwen3vl_8b.transformer.scale.add_(1)
        self.assertEqual(self.run_one(clip), (2, 2))
        self.assertEqual(self.run_one(clip), (2, 2))

    def test_no_publication_on_cancel_or_revision_change(self):
        clip = loaded()
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with rc.share_results(clip, self.owner, {"image_1": self.images}, 1024):
                rc.current(clip)["negative"] = object()
                raise RuntimeError("cancel")
        self.assertIsNone(rc.current(clip))
        self.assertNotIn(self.owner, rc._slots)
        with rc.share_results(clip, self.owner, {"image_1": self.images}, 1024):
            clip.patcher.patches_uuid = uuid4()
            self.assertIsNone(rc.current(clip))
        self.assertNotIn(self.owner, rc._slots)

    def test_replay_hint_does_not_expose_results_before_verifying_weights(self):
        from threading import Event

        self.run_one(loaded())
        start, ready = Event(), Event()
        digest = rc.fingerprint

        def delayed(weights):
            start.set()
            if not ready.wait(3):
                raise RuntimeError("blocked before upload")
            return digest(weights)

        clip = loaded(2)
        with patch.object(rc, "fingerprint", side_effect=delayed):
            with rc.share_results(
                clip, self.owner, {"image_1": self.images}, 1024, overlap=True
            ) as hint:
                try:
                    self.assertTrue(start.wait(2))
                    self.assertEqual(hint, frozenset({"vision", "negative"}))
                    self.assertFalse(ready.is_set())
                finally:
                    ready.set()
                self.assertEqual(rc.current(clip), {})
        self.assertEqual(self.run_one(clip), (1, 2))

    def test_delayed_digest_failure_is_a_miss_even_with_a_warm_local_cache(self):
        clip = loaded()
        self.run_one(clip)
        original = rc._slots[self.owner]
        image = {"image_1": self.images}
        with patch.object(rc, "fingerprint", side_effect=OSError("unavailable")):
            with rc.share_results(clip, self.owner, image, 1024, overlap=True) as hint:
                self.assertIn("vision", hint)
                self.assertEqual(rc.current(clip), {})
                rc.current(clip)["vision"] = object()
        self.assertIs(rc._slots[self.owner], original)

    def test_parallel_replay_checks_negative_tokens_weights_and_image_contents(self):
        self.assertEqual(self.run_one(loaded(), overlap=True), (1, 1))
        self.assertEqual(self.run_one(loaded(), overlap=True), (0, 1))
        self.assertEqual(self.run_one(loaded(), token=8, overlap=True), (0, 2))
        clip = loaded()
        clip.cond_stage_model.qwen3vl_8b.transformer.quant[-1] += 1
        self.assertEqual(self.run_one(clip, token=8, overlap=True), (1, 3))
        self.images.view(torch.int32)[0, 0, 0, 0] += 1
        self.assertEqual(self.run_one(clip, token=8, overlap=True), (2, 4))

    def test_parallel_replay_cannot_publish_partial_results(self):
        self.run_one(loaded())
        original = rc._slots[self.owner]
        for reason in ("revision", "partial", "cancel"):
            clip = loaded()
            with self.subTest(reason=reason):
                try:
                    with rc.share_results(
                        clip, self.owner, {"image_1": self.images}, 1024, overlap=True
                    ):
                        rc.current(clip).clear()
                        rc.current(clip)["partial"] = object()
                        if reason == "cancel":
                            raise InterruptedError("cancelled")
                        if reason == "revision":
                            clip.patcher.patches_uuid = uuid4()
                        else:
                            clip.cond_stage_model.model_lowvram = True
                        self.assertIsNone(rc.current(clip))
                except InterruptedError:
                    self.assertEqual(reason, "cancel")
                self.assertIsNone(rc.current(clip))
                self.assertIs(rc._slots[self.owner], original)
                self.assertEqual(set(original[1]), {"negative", "vision"})

    def test_deferred_replay_reuses_only_after_a_successful_digest(self):
        self.run_one(loaded())
        clip = loaded()
        with rc.share_results(clip, self.owner, {"image_1": self.images}, 1024, overlap=True) as hint:
            self.assertIn("negative", hint)
            self.assertEqual(set(rc.current(clip)), {"vision", "negative"})
            self.assertIs(rc.current(clip), rc.current(clip))
        with rc.share_results(
            clip, self.owner, {"image_1": self.images + 1}, 1024, overlap=True
        ) as hint:
            self.assertFalse(hint)
            self.assertEqual(rc.current(clip), {})

    def test_skip_partial_training_disabled_and_unavailable_hash(self):
        self.run_one(loaded())
        clip = loaded()
        clip.cond_stage_model.model_lowvram = True
        self.assertEqual(self.run_one(clip), (1, 2))
        clip = loaded()
        clip.cond_stage_model.qwen3vl_8b.transformer.train()
        self.assertEqual(self.run_one(clip), (1, 3))
        with patch.dict(os.environ, {"Q21_RELOAD_CACHE": "0"}):
            self.assertEqual(self.run_one(loaded()), (1, 4))
        with patch.object(rc, "fingerprint", side_effect=ImportError):
            self.assertEqual(self.run_one(loaded()), (1, 5))


class BudgetTests(unittest.TestCase):
    def test_generated_classes_share_only_the_verified_empty_subclass(self):
        def make():
            class Qwen3VL_(Transformer):
                pass

            Qwen3VL_.__module__ = "comfy.text_encoders.qwen3vl"
            Qwen3VL_.__qualname__ = "_make_qwen3vl_model.<locals>.Qwen3VL_"
            Qwen3VL_.model_type = "qwen3vl_8b"
            return Qwen3VL_(1)

        with patch.dict(sys.modules, {"comfy.text_encoders.qwen3vl": NS(Qwen3VL=Transformer)}):
            a, b = make(), make()
            self.assertIsNot(type(a), type(b))
            self.assertEqual(rc._architecture(a), rc._architecture(b))
            type(b).forward = lambda self, x: x
            self.assertNotEqual(rc._architecture(a), rc._architecture(b))
            c = make()
            type(c).model_type = "other"
            self.assertNotEqual(rc._architecture(a), rc._architecture(c))

    def test_full_load_requires_tested_size_and_scratch_space(self):
        size = 8917 << 20
        self.assertTrue(can_restore_full(16 << 30, 4608 << 20, size))
        self.assertFalse(can_restore_full(16 << 30, (4608 << 20) + 1, size))
        self.assertFalse(can_restore_full(16 << 30, None, size))
        self.assertFalse(can_restore_full(16 << 30, 4000 << 20, 9300 << 20))

    def test_verified_vision_replay_has_a_separate_memory_floor(self):
        size = 8917 << 20
        for used, ok in ((4861, True), (5120, True), (5121, False)):
            self.assertEqual(can_restore_full(16 << 30, used << 20, size, replay=True), ok)
            self.assertFalse(can_restore_full(16 << 30, used << 20, size))
        self.assertFalse(can_restore_full(16 << 30, 5000 << 20, 9000 << 20, replay=True))
        with patch.dict(os.environ, Q21_FIT_Q8="0"):
            self.assertFalse(can_restore_full(16 << 30, 5000 << 20, size, replay=True))

    def test_compact_encoder_is_limited_to_known_geometry_and_budget(self):
        size = 8917 << 20
        for replay, floor in ((False, 10752), (True, 10560)):
            used = (16384 - floor) << 20
            self.assertTrue(fit_encoder(16 << 30, used, size, replay))
            self.assertFalse(fit_encoder(16 << 30, used + 1, size, replay))
            self.assertFalse(fit_encoder(16 << 30, None, size, replay))
            self.assertFalse(fit_encoder(16 << 30, used, 8918 << 20, replay))
            self.assertFalse(fit_encoder(24 << 30, used, size, replay))
            for switch in ("Q21_FIT_Q8", "Q21_COMPACT_Q8"):
                with patch.dict(os.environ, {switch: "0"}):
                    self.assertFalse(fit_encoder(16 << 30, used, size, replay))
