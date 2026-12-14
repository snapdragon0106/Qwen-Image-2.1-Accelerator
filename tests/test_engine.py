import copy
import unittest
from types import SimpleNamespace
from extensions.qwen21.engine import ConditioningClip, direct_cfg, execution_graph, scoped_weights


def graph():
    return {
        "u": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-2.1-UC-Q4_K_M.gguf"}},
        "c": {"class_type": "CLIPLoader", "inputs": {"type": "qwen_image"}},
        "t": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {"clip": ["c", 0], "prompt": "tea", "negative_prompt": ""},
        },
        "s": {
            "class_type": "KSampler",
            "inputs": {
                "cfg": 1,
                "model": ["u", 0],
                "positive": ["t", 0],
                "negative": ["t", 1],
                "latent_image": ["t", 2],
                "sampler_name": "euler",
                "scheduler": "simple",
            },
        },
    }


class EngineTest(unittest.TestCase):
    def test_region_edit_is_scoped_to_direct_uc_q8_and_plain_pixels(self):
        g = graph()
        g["t"]["inputs"]["images.image_1"] = ["crop", 0]
        g["crop"] = {"class_type": "ImageCrop", "inputs": {"image": ["resize", 0]}}
        g["resize"] = {"class_type": "ImageScale", "inputs": {"image": ["src", 0]}}
        g["src"] = {"class_type": "LoadImage", "inputs": {}}
        self.assertIsNone(direct_cfg(g))
        g["u"]["inputs"]["unet_name"] = "qwen-image-2.1-UC-Q8_0.gguf"
        g["s"]["inputs"]["cfg"] = 4
        self.assertEqual(direct_cfg(g), 4)
        g["crop"]["inputs"]["image"] = ["src", 0]
        self.assertIsNone(direct_cfg(g))
        g["crop"]["inputs"]["image"] = ["resize", 1]
        self.assertIsNone(direct_cfg(g))

    def test_wider_portrait_allows_only_a_single_padded_image_path(self):
        g = graph()
        g["u"]["inputs"]["unet_name"] = "qwen-image-2.1-UC-Q8_0.gguf"
        g["s"]["inputs"]["cfg"] = 4
        g["t"]["inputs"]["images.image_1"] = ["crop", 0]
        g["crop"] = {"class_type": "ImageCrop", "inputs": {"image": ["scale", 0]}}
        g["scale"] = {"class_type": "ImageScale", "inputs": {"image": ["src", 0]}}
        g["src"] = {"class_type": "LoadImage", "inputs": {}}
        g["canvas"] = {"class_type": "EmptyImage", "inputs": {}}
        self.assertIsNone(direct_cfg(g))
        g["pad"] = {"class_type": "ImagePadForOutpaint", "inputs": {"image": ["scale", 0]}}
        self.assertIsNone(direct_cfg(g))
        g["crop"]["inputs"]["image"] = ["pad", 1]
        self.assertIsNone(direct_cfg(g))
        g["crop"]["inputs"]["image"] = ["pad", 0]
        self.assertEqual(direct_cfg(g), 4)
        g["pad2"] = g["pad"]
        self.assertIsNone(direct_cfg(g))

    def test_release_reference_vae_before_positive_only(self):
        order = []
        clip = SimpleNamespace(encode_from_tokens_scheduled=lambda t: order.append(t) or [t])
        wrapper = ConditioningClip(
            clip, before_encode=lambda: order.append("release"), positive_only=True
        )
        self.assertEqual(wrapper.encode_from_tokens_scheduled("prompt"), ["prompt"])
        self.assertEqual(wrapper.encode_from_tokens_scheduled("negative"), ["prompt"])
        self.assertEqual(order, ["release", "prompt"])

    def test_release_only_active_reference_model(self):
        from extensions.qwen21.staging import release_vae

        device = SimpleNamespace(type="cuda")
        clip = SimpleNamespace(patcher=SimpleNamespace(load_device=device))
        released = []
        mm = SimpleNamespace(unload_model_and_clones=released.append)
        patcher = SimpleNamespace(
            load_device=device, offload_device=SimpleNamespace(type="cpu"), loaded_size=lambda: 1
        )
        vae = SimpleNamespace(patcher=patcher)
        release_vae(mm, clip, vae)
        self.assertEqual(released, [patcher])
        patcher.loaded_size = lambda: 0
        release_vae(mm, clip, vae)
        release_vae(mm, clip, None)
        self.assertEqual(released, [patcher])

    def test_stage_only_own_models(self):
        from extensions.qwen21.engine import stage_models

        unloaded = []
        gpu = SimpleNamespace(type="cuda")
        dit = type("QwenImage21Transformer2DModel", (), {})()
        previous = SimpleNamespace(model=SimpleNamespace(diffusion_model=dit), load_device=gpu)
        other = SimpleNamespace(model=object(), load_device=gpu)
        clip = SimpleNamespace(patcher=SimpleNamespace(load_device=gpu))
        mm = SimpleNamespace(
            get_total_memory=lambda _: 16 * 1024**3,
            loaded_models=lambda: [previous, other],
            unload_model_and_clones=unloaded.append,
        )
        with stage_models(mm, clip):
            self.assertEqual(unloaded, [previous])
        self.assertEqual(unloaded, [previous, clip.patcher])
        mm.get_total_memory = lambda _: 24 * 1024**3
        with stage_models(mm, clip):
            pass
        self.assertEqual(len(unloaded), 2)

    def test_known_graph(self):
        g = graph()
        self.assertEqual(direct_cfg(g), 1)
        g["t"]["inputs"]["images.image_1"] = ["8", 0]
        g["8"] = {"class_type": "LoadImage", "inputs": {"image": "ref.png"}}
        self.assertEqual(direct_cfg(g), 1)

    def test_guidance_is_not_rounded_or_read_from_a_link(self):
        g = graph()
        for cfg in (0, 1.01, 4.0, 7.5):
            g["s"]["inputs"]["cfg"] = cfg
            self.assertEqual(direct_cfg(g), cfg)
        for cfg in (float("nan"), float("inf"), True, -1, "4", ["dynamic", 0]):
            g["s"]["inputs"]["cfg"] = cfg
            self.assertIsNone(direct_cfg(g))

    def test_missing_outputs_cannot_silently_drop_other_consumers(self):
        g = graph()
        g["other"] = {"class_type": "Other", "inputs": {"data": ["t", 1]}}
        for outputs in (None, [], ["missing", "s"], ["s", "other"]):
            self.assertIsNone(direct_cfg(execution_graph(g, outputs)))

    def test_preserve_other_graphs(self):
        for key, value in [
            ("cfg", ["x", 0]),
            ("negative", ["t", 0]),
            ("model", ["a", 0]),
            ("sampler_name", "heun"),
        ]:
            g = graph()
            g["s"]["inputs"][key] = value
            self.assertIsNone(direct_cfg(g))
        g = graph()
        g["x"] = copy.deepcopy(g["s"])
        self.assertIsNone(direct_cfg(g))
        g["x"] = {"class_type": "PreviewImage", "inputs": {"images": ["t", 1]}}
        self.assertIsNone(direct_cfg(g))
        self.assertIsNone(direct_cfg({}))

    def test_positive_pass_once(self):
        calls = []
        clip = ConditioningClip(
            SimpleNamespace(
                tokenize=lambda x, **kw: calls.append(x) or x,
                encode_from_tokens_scheduled=lambda x: calls.append(x) or [x],
            ),
            positive_only=True,
        )
        positive = clip.encode_from_tokens_scheduled(clip.tokenize("tea", images=[]))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize("", images=[]))
        self.assertEqual(positive, ["tea"])
        self.assertEqual(negative, positive)
        self.assertEqual(calls, ["tea", "tea"])

    def test_cleanup_after_interruption(self):
        class Layer:
            weight = SimpleNamespace(tensor_type=SimpleNamespace(name="Q4_K"))
            dequant_dtype = None

            def get_weight(self, tensor, dtype):
                return "standard"

        layer = Layer()
        model = SimpleNamespace(modules=lambda: [layer])
        with self.assertRaises(KeyboardInterrupt):
            with scoped_weights(model, lambda module, fn, t, dt: "fast"):
                self.assertEqual(layer.get_weight(None, None), "fast")
                raise KeyboardInterrupt
        self.assertNotIn("get_weight", vars(layer))
        self.assertEqual(layer.get_weight(None, None), "standard")
