import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from extensions.qwen21 import staging


def fixture():
    def branch():
        return NS(state_dict=lambda: {"weight": NS(nbytes=512)})

    class QuantizedTensor:
        def __init__(self, device):
            self.device = NS(type=device)
            self._qdata = NS(nbytes=1024, device=self.device)
            self.requires_grad = False

    layer = NS(_parameters={"weight": QuantizedTensor("cpu")}, quant_format="int8_tensorwise")
    lm = NS(lm_head=branch(), modules=lambda: [layer])
    tf = NS(visual=branch(), model=lm)
    model = NS(qwen3vl_8b=NS(transformer=tf), model_lowvram=False)
    clip = NS(cond_stage_model=model, patcher=NS(model_size=lambda: 2048))
    return clip, tf, layer


class StagingTests(unittest.TestCase):
    @patch.object(staging, "_supported", return_value=True)
    @patch.dict(os.environ, Q21_CLIP_REUSE="1", Q21_MAPPED_CLIP="1", Q21_READ_AHEAD="0")
    def test_low_memory_keeps_only_mapped_text_weights(self, *_):
        uc = "qwen-image-2.1-UC-Q8_0.gguf"
        for name, has_images, mapped, expected in (
            (uc, False, True, True),
            (uc, False, False, False),
            (uc, True, True, True),
            (None, False, True, False),
        ):
            clip, tf, layer = fixture()
            cpu = layer._parameters["weight"]
            gpu = type(cpu)("cuda")
            with (
                patch(
                    "importlib.metadata.version",
                    side_effect=lambda name: "2.9.1+rocm7.2.1" if name == "torch" else "0.2.37",
                ),
                patch("psutil.virtual_memory", return_value=NS(available=2 << 30)),
                patch(
                    "extensions.qwen21.win_memory.mapped_pages",
                    return_value=lambda t: mapped and t is cpu._qdata,
                ),
                staging.fast_clip(clip, has_images, weight_name=name),
            ):
                layer._parameters["weight"] = gpu
            self.assertIs(layer._parameters["weight"], cpu if expected else gpu)

    @patch.dict(os.environ, {"Q21_CLIP_REUSE": "1"})
    def test_reuse_requires_known_dependencies(self):
        with (
            patch("importlib.metadata.version", return_value="unknown"),
            patch("psutil.virtual_memory", return_value=NS(available=16 << 30)),
        ):
            self.assertFalse(staging._can_reuse())

    @patch.object(staging, "_supported", return_value=True)
    @patch.dict(os.environ, {"Q21_UPLOAD_HINT": "1", "Q21_READ_AHEAD": "1"})
    @patch("torch.__version__", "2.9.1+rocm7.2.1")
    def test_async_hint_only_on_verified_runtime(self, *_):
        clip, tf, _ = fixture()
        name = "qwen-image-2.1-UC-Q4_K_M.gguf"
        with (
            patch("extensions.qwen21.prefetch.upload_hint") as hint,
            patch("extensions.qwen21.prefetch.request") as direct,
        ):
            with staging.fast_clip(clip, True):
                hint.assert_called_once_with(
                    clip.cond_stage_model, True, label="Encoder", parallel=False
                )
                direct.assert_not_called()
            with staging.fast_clip(clip, False, weight_name=name):
                self.assertEqual(hint.call_count, 2)
                direct.assert_not_called()
            with (
                patch.dict(os.environ, {"Q21_TEXT_UPLOAD": "0"}),
                staging.fast_clip(clip, False, weight_name=name),
            ):
                direct.assert_called_once()
            with patch.dict(os.environ, {"Q21_READ_AHEAD": "0"}), staging.fast_clip(clip, True):
                self.assertEqual(hint.call_count, 2)
                self.assertEqual(direct.call_count, 1)

            with patch("torch.__version__", "other"), staging.fast_clip(clip, True):
                self.assertEqual(hint.call_count, 2)
                self.assertEqual(direct.call_count, 2)
            hint.return_value.__enter__.return_value = False
            with staging.fast_clip(clip, False, weight_name=name):
                self.assertEqual(direct.call_count, 3)

    @patch.object(staging, "_supported", return_value=True)
    @patch("torch.__version__", "2.9.1+rocm7.2.1")
    def test_q8_text_hint_only_for_direct_uc(self, *_):
        clip, _, _ = fixture()
        with (
            patch("extensions.qwen21.prefetch.upload_hint") as hint,
            patch("extensions.qwen21.prefetch.request") as direct,
        ):
            uc = "qwen-image-2.1-UC-Q8_0.gguf"
            for name in ("qwen-image-2.1-step90000-Q8_0.gguf", None):
                with staging.fast_clip(clip, False, weight_name=name):
                    hint.assert_not_called()
            with (
                patch.dict(os.environ, Q21_Q8_UPLOAD="0"),
                staging.fast_clip(clip, False, weight_name=uc),
            ):
                hint.assert_not_called()
            self.assertEqual(direct.call_count, 3)
            with staging.fast_clip(clip, False, weight_name=uc):
                hint.assert_called_once_with(clip.cond_stage_model, True, label="Encoder", parallel=True)

    def test_unsupported_is_unchanged(self):
        clip, tf, _ = fixture()
        with staging.fast_clip(clip, False):
            self.assertIsNotNone(tf.visual)
            self.assertIsNotNone(tf.model.lm_head)

    @patch.object(staging, "_supported", return_value=True)
    @patch.object(staging, "_can_reuse", return_value=True)
    def test_text_only_restores_even_on_cancel(self, *_):
        clip, tf, layer = fixture()
        head, visual, old = tf.model.lm_head, tf.visual, layer._parameters["weight"]
        with self.assertRaises(KeyboardInterrupt):
            with staging.fast_clip(clip, False):
                self.assertIsNone(tf.model.lm_head)
                self.assertIsNone(tf.visual)
                layer._parameters["weight"] = type(old)("cuda")
                raise KeyboardInterrupt
        self.assertIs(tf.model.lm_head, head)
        self.assertIs(tf.visual, visual)
        self.assertIs(layer._parameters["weight"], old)

    @patch.object(staging, "_supported", return_value=True)
    @patch.dict(os.environ, {"Q21_CLIP_REUSE": "0"})
    def test_reference_keeps_vision_and_reuse_can_be_disabled(self, *_):
        clip, tf, layer = fixture()
        visual = tf.visual
        gpu = type(layer._parameters["weight"])("cuda")
        with staging.fast_clip(clip, True):
            self.assertIs(tf.visual, visual)
            self.assertIsNone(tf.model.lm_head)
            layer._parameters["weight"] = gpu
        self.assertIs(layer._parameters["weight"], gpu)
        self.assertIsNotNone(tf.model.lm_head)

    @patch.object(staging, "_supported", return_value=True)
    @patch.object(staging, "_can_reuse", return_value=True)
    def test_partial_load_uses_standard_unload(self, *_):
        clip, tf, layer = fixture()
        gpu = type(layer._parameters["weight"])("cuda")
        with staging.fast_clip(clip, False):
            clip.cond_stage_model.model_lowvram = True
            layer._parameters["weight"] = gpu
        self.assertIs(layer._parameters["weight"], gpu)
        self.assertIsNotNone(tf.visual)

    @patch.object(staging, "_supported", return_value=True)
    @patch.object(staging, "_can_reuse", return_value=True)
    def test_other_quantization_uses_standard_unload(self, *_):
        clip, _, layer = fixture()
        layer.quant_format = "unexpected_format"
        gpu = type(layer._parameters["weight"])("cuda")
        with staging.fast_clip(clip, False):
            layer._parameters["weight"] = gpu
        self.assertIs(layer._parameters["weight"], gpu)
