import gc
import os
import unittest
from unittest.mock import patch
from uuid import uuid4
from weakref import ref

import torch

from extensions.qwen21 import latent_cache as lc


class Patcher:
    def __init__(self, model, device):
        self.model = model
        self.load_device = device
        self.patches_uuid = uuid4()
        self.patches = {}
        self.object_patches = {}
        self.hook_patches = {}
        self.forced_hooks = self.current_hooks = None
        self.weight_wrapper_patches = {}
        self.injections = {}
        self.callbacks = {"on_load": []}
        self.wrappers = {"encode": []}


class VAE:
    latent_dim = 2
    latent_channels = 64
    downscale_ratio = 16
    output_channels = 4
    extra_1d_channel = format_encoded = None
    handles_tiling = False
    crop_input = True
    pad_channel_value = 1.0
    output_device = torch.device("cpu")
    vae_dtype = torch.bfloat16
    device = torch.device("cuda:0")  # Metadata only. All tensors stay on the CPU.

    def __init__(self):
        self.first_stage_model = torch.nn.Sequential(torch.nn.Identity()).eval()
        self.patcher = Patcher(self.first_stage_model, self.device)
        self.process_input = lambda x: x * 2 - 1
        self.events = []
        self.mode = "full"

    def vae_output_dtype(self):
        return torch.float32

    def encode(self, pixels):
        self.events.append("encode")
        if self.mode == "error":
            raise RuntimeError("encoder failed")
        if self.mode == "tiled":
            return self.encode_tiled_(pixels)
        if self.mode == "revision":
            self.patcher.patches_uuid = uuid4()
        result = torch.ones((1, 64, pixels.shape[1] // 16, pixels.shape[2] // 16))
        if self.mode == "half":
            return result.half()
        if self.mode == "shape":
            return result[:, :32]
        if self.mode == "strided":
            return result.transpose(2, 3).contiguous().transpose(2, 3)
        return result

    def encode_tiled_(self, pixels):
        self.events.append("tiled")
        return torch.zeros((1, 64, pixels.shape[1] // 16, pixels.shape[2] // 16))


@patch.dict(os.environ, {"Q21_LATENT_CACHE": "1", "Q21_REFERENCE": "1"})
class LatentCacheTests(unittest.TestCase):
    def setUp(self):
        self.vae = VAE()
        self.pixels = torch.zeros(1, 32, 64, 4)
        self.enterContext(patch.object(lc, "_stock", lambda vae: True))

    @torch.inference_mode()
    def encode(self, pixels=None):
        image = self.pixels if pixels is None else pixels
        return lc.reference_vae(self.vae, {"image_1": image}).encode(image)

    @torch.inference_mode()
    def test_snapshot_and_hits_are_independent_copies(self):
        for _ in range(3):
            result = self.encode(self.pixels.clone())
            self.assertTrue(torch.equal(result, torch.ones(1, 64, 2, 4)))
            result.zero_()
        self.assertEqual(self.vae.events, ["encode"])

    def test_identity_includes_transparent_rgb_alpha_shape_and_stride(self):
        self.encode()
        self.pixels[0, -1, -1, 0] = 0.5  # Still fully transparent.
        self.encode()
        self.pixels[0, -1, -1, 3] = 1
        self.encode()
        reshaped = self.pixels.reshape(1, 64, 32, 4)
        self.assertEqual(self.encode(reshaped).shape, (1, 64, 4, 2))
        strided = reshaped.transpose(1, 2).contiguous().transpose(1, 2)
        self.encode(strided)
        self.encode(strided)
        self.assertEqual(self.vae.events, ["encode"] * 5)
        self.encode(self.pixels)  # Only the most recent input survives.
        self.assertEqual(len(self.vae.events), 6)

    def test_model_revision_identity_and_input_transform(self):
        self.encode()
        self.vae.patcher.patches_uuid = uuid4()
        self.encode()
        self.vae.first_stage_model = self.vae.patcher.model = torch.nn.Identity().eval()
        self.encode()
        self.vae.process_input = lambda x: x
        self.encode()
        self.encode()
        self.assertEqual(len(self.vae.events), 4)

    def test_revision_changed_during_encode_is_not_saved(self):
        self.vae.mode = "revision"
        self.encode()
        self.vae.mode = "full"
        self.encode()
        self.encode()
        self.assertEqual(len(self.vae.events), 2)

    def test_rgb_to_rgba_padding_changes_do_not_reuse_latents(self):
        self.encode(self.pixels[..., :3])
        self.vae.pad_channel_value = 0.0
        self.encode(self.pixels[..., :3])
        self.assertEqual(len(self.vae.events), 2)

    def test_hooks_and_patches_bypass_even_a_populated_entry(self):
        self.encode()
        layer = self.vae.first_stage_model[0]
        with layer.register_forward_hook(lambda *args: None):
            self.encode()
        with layer.register_forward_pre_hook(lambda *args: None):
            self.encode()
        p = self.vae.patcher
        p.patches["custom"] = object()
        self.encode()
        p.patches.clear()
        p.callbacks["on_load"].append(object())
        self.encode()
        p.callbacks["on_load"].clear()
        layer.train()
        self.encode()
        self.assertEqual(len(self.vae.events), 6)

    def test_disabled_and_multiple_images_return_the_original_vae(self):
        images = {"image_1": self.pixels}
        for name in ("Q21_LATENT_CACHE", "Q21_REFERENCE"):
            with patch.dict(os.environ, {name: "0"}):
                self.assertIs(lc.reference_vae(self.vae, images), self.vae)
        self.assertIs(lc.reference_vae(self.vae, {}), self.vae)
        images["image_2"] = self.pixels
        self.assertIs(lc.reference_vae(self.vae, images), self.vae)

    def test_unsupported_runtime_and_image_inputs(self):
        self.encode()
        with patch.object(lc, "_stock", lambda vae: False):
            self.encode()
        lc.reference_vae(self.vae, [self.pixels]).encode(self.pixels)
        self.assertEqual(len(self.vae.events), 3)
        for image in (self.pixels.half(), self.pixels[:, :31], self.pixels.repeat(2, 1, 1, 1)):
            with self.subTest(shape=image.shape, dtype=image.dtype):
                before = len(self.vae.events)
                self.encode(image)
                self.encode(image)
                self.assertEqual(len(self.vae.events), before + 2)

    def test_tiled_retry_is_returned_but_never_reused(self):
        self.vae.mode = "tiled"
        self.assertEqual(self.encode().count_nonzero().item(), 0)
        self.vae.mode = "full"
        self.assertTrue(torch.equal(self.encode(), torch.ones(1, 64, 2, 4)))
        self.encode()
        self.assertEqual(self.vae.events, ["encode", "tiled", "encode"])

    def test_unexpected_outputs_are_never_stored(self):
        for mode in ("half", "shape", "strided"):
            with self.subTest(mode=mode):
                self.vae.mode = mode
                self.encode()
                self.assertNotIn(self.vae, lc._entries)

    def test_cache_failure_falls_back_and_encoder_error_is_not_retried(self):
        with patch.object(lc, "_stock", side_effect=MemoryError):
            self.encode()
        self.vae.mode = "error"
        with self.assertRaisesRegex(RuntimeError, "encoder failed"):
            self.encode()
        self.assertEqual(self.vae.events, ["encode", "encode"])
        self.assertNotIn(self.vae, lc._entries)

    def test_entry_does_not_keep_the_vae_model_or_input_alive(self):
        self.encode(self.pixels[..., :3])
        vae = ref(self.vae)
        model = ref(self.vae.first_stage_model)
        pixels = ref(self.pixels)
        latent = ref(lc._entries[self.vae][1])
        del self.vae, self.pixels
        gc.collect()
        self.assertIsNone(vae())
        self.assertIsNone(model())
        self.assertIsNone(pixels())
        self.assertIsNone(latent())
