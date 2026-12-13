import gc
import os
import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import patch
from uuid import uuid4

import torch

from extensions.qwen21 import vision_cache


class Transformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Identity()
        self.calls = 0

    def preprocess_embed(self, embed, device):
        self.calls += 1
        x = self.visual(embed["data"].reshape(-1, 3).to(device, dtype=torch.bfloat16))
        stack = [x + i for i in range(getattr(self, "levels", 3))]
        return x, {"grid": torch.tensor([[1, 2, 2]]), "deepstack": stack}


def fixture():
    tf = Transformer()
    model = torch.nn.Module()
    model.qwen3vl_8b = NS(transformer=tf)
    return NS(cond_stage_model=model, patcher=NS(patches_uuid=uuid4())), tf


def tokens(image, prompt=10):
    return {"qwen3vl_8b": [[(prompt, 1.0), ({"type": "image", "data": image}, 1.0)]]}


@patch.dict(os.environ, {"Q21_VISION_CACHE": "1"})
class VisionCacheTests(unittest.TestCase):
    def setUp(self):
        self.clip, self.tf = fixture()
        self.image = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 4).movedim(1, -1)

    @torch.inference_mode()
    def encode(self, image, prompt=10, device="cpu"):
        batch = tokens(image, prompt)
        with vision_cache.cached_vision(self.clip, batch):
            return self.tf.preprocess_embed(batch["qwen3vl_8b"][0][1][0], device=device)

    def test_new_prompt_and_copy_hit_without_aliasing(self):
        with self.assertLogs("qwen21", level="INFO") as log:
            x, extra = self.encode(self.image)
            with torch.inference_mode():
                x.zero_()
                extra["grid"].zero_()
                extra["deepstack"][2].zero_()
            y, info = self.encode(self.image.clone(), 11)
            with torch.inference_mode():
                info["deepstack"][0].zero_()
            z, more = self.encode(self.image, 12)
            self.assertEqual(self.tf.calls, 1)
        self.assertTrue(any("miss" in s for s in log.output))
        self.assertTrue(any("hit" in s for s in log.output))
        expected = self.image.reshape(-1, 3).bfloat16()
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        torch.testing.assert_close(z, expected, atol=0, rtol=0)
        self.assertEqual(info["grid"].tolist(), [[1, 2, 2]])
        self.assertEqual(len(more["deepstack"]), 3)
        for i in range(3):
            torch.testing.assert_close(more["deepstack"][i], expected + i, atol=0, rtol=0)
        self.assertNotIn("preprocess_embed", vars(self.tf))

    def test_full_content_shape_dtype_device_and_single_entry(self):
        image = self.image.contiguous()
        changed = image.clone()
        changed.view(torch.int32)[0, -1, -1, -1] += 1
        for item in (image, changed, image, image.reshape(1, 4, 2, 3), image.double()):
            self.encode(item)
        self.encode(image.double(), device="cpu:0")
        self.assertEqual(self.tf.calls, 6)

    def test_patches_model_and_visual_must_match(self):
        self.encode(self.image)
        self.clip.patcher.patches_uuid = uuid4()
        self.encode(self.image)
        self.tf.visual = torch.nn.Identity()
        self.encode(self.image)
        model = torch.nn.Module()
        model.qwen3vl_8b = NS(transformer=self.tf)
        self.clip.cond_stage_model = model
        self.encode(self.image)
        self.assertEqual(self.tf.calls, 4)

    def test_cache_memory_failure_recomputes(self):
        with patch.object(vision_cache, "_snapshot", side_effect=MemoryError):
            a, _ = self.encode(self.image)
        b, _ = self.encode(self.image)
        with patch.object(vision_cache, "_restore", side_effect=torch.OutOfMemoryError):
            c, _ = self.encode(self.image)
        self.assertTrue(torch.equal(a, b) and torch.equal(b, c))
        self.assertEqual(self.tf.calls, 3)

    @torch.inference_mode()
    def test_bypass_ambiguous_tokens_disabled_and_existing_override(self):
        batch = tokens(self.image)
        duplicate = {"qwen3vl_8b": batch["qwen3vl_8b"] * 2}
        for invalid in ({}, {"qwen3vl_8b": [None]}, duplicate, tokens(self.image.repeat(2, 1, 1, 1))):
            with vision_cache.cached_vision(self.clip, invalid):
                self.assertNotIn("preprocess_embed", vars(self.tf))
        with patch.dict(os.environ, {"Q21_VISION_CACHE": "0"}):
            self.encode(self.image)
            self.encode(self.image)
        self.assertEqual(self.tf.calls, 2)
        override = self.tf.preprocess_embed
        self.tf.preprocess_embed = override
        with vision_cache.cached_vision(self.clip, batch):
            self.assertIs(self.tf.preprocess_embed, override)

    def test_training_and_unrecognized_deepstack_are_never_cached(self):
        with vision_cache.cached_vision(self.clip, tokens(self.image)):
            self.assertNotIn("preprocess_embed", vars(self.tf))
        self.tf.levels = 2
        self.encode(self.image)
        self.encode(self.image)
        self.assertEqual(self.tf.calls, 2)

    @torch.inference_mode()
    def test_unrelated_image_during_encode_does_not_override_entry(self):
        self.encode(self.image)
        other = self.image + 1
        with vision_cache.cached_vision(self.clip, tokens(self.image)):
            x, _ = self.tf.preprocess_embed({"type": "image", "data": other}, device="cpu")
        torch.testing.assert_close(x, other.reshape(-1, 3).bfloat16(), atol=0, rtol=0)
        self.encode(self.image)
        self.assertEqual(self.tf.calls, 2)

    @torch.inference_mode()
    def test_cancel_does_not_publish_or_leave_wrapper(self):
        batch = tokens(self.image)
        visual = self.tf.visual
        with self.assertRaises(KeyboardInterrupt), vision_cache.cached_vision(self.clip, batch):
            self.tf.preprocess_embed(batch["qwen3vl_8b"][0][1][0], device="cpu")
            raise KeyboardInterrupt
        self.assertNotIn("preprocess_embed", vars(self.tf))
        self.assertIs(self.tf.visual, visual)
        self.encode(self.image)
        self.assertEqual(self.tf.calls, 2)

    def test_bounded_storage_and_model_lifetime(self):
        with patch.object(vision_cache, "MAX_BYTES", 100):
            self.encode(self.image)
            self.encode(self.image)
        self.assertEqual(self.tf.calls, 2)
        self.encode(self.image)
        refs = [weakref.ref(obj) for obj in (self.clip.cond_stage_model, self.tf, self.image)]
        self.clip = self.tf = self.image = None
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
