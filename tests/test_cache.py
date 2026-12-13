"""Exercise the graph boundary without loading a second ComfyUI server."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from extensions.qwen21 import engine
from test_engine import graph


class GraphCacheTests(unittest.TestCase):
    def test_cfg4_stages_both_prompts_and_ignores_unused_nodes(self):
        calls = []
        clip = SimpleNamespace(
            tokenize=lambda text, **kw: text,
            encode_from_tokens_scheduled=lambda text: calls.append(text) or [text],
            patcher=SimpleNamespace(load_device=SimpleNamespace(type="cuda")),
        )
        mm = SimpleNamespace(
            get_total_memory=lambda _: 16 * 1024**3,
            loaded_models=lambda: [],
            unload_model_and_clones=lambda p: calls.append("unload"),
        )

        class Encoder:
            fingerprint_inputs = None

            @classmethod
            def execute(cls, clip, prompt, negative_prompt, **kwargs):
                return [
                    clip.encode_from_tokens_scheduled(clip.tokenize(t))
                    for t in (prompt, negative_prompt)
                ]

        mappings = {engine.ENCODE: Encoder}

        class Executor:
            def execute(self, workflow, prompt_id, extra_data, execute_outputs):
                return mappings[engine.ENCODE].execute(clip, "green", "blue")

        modules = {
            "nodes": SimpleNamespace(NODE_CLASS_MAPPINGS=mappings, common_ksampler=lambda m: m),
            "execution": SimpleNamespace(PromptExecutor=Executor),
            "comfy": SimpleNamespace(model_management=mm),
            "comfy.model_management": mm,
        }
        g = graph()
        g["s"]["inputs"]["cfg"] = 4.0
        g["d"] = {"class_type": "VAEDecode", "inputs": {"samples": ["s", 0]}}
        g["save"] = {"class_type": "SaveImage", "inputs": {"images": ["d", 0]}}
        g["adv"] = {"class_type": "SaveImageAdvanced", "inputs": {"images": ["save", 0]}}
        g["unused"] = {"class_type": "ImagePadForOutpaint", "inputs": {}}
        g["empty"] = {"class_type": "EmptyLatentImage", "inputs": {}}
        with (
            patch.dict(sys.modules, modules),
            patch.object(engine, "known_cfg_path", return_value=True),
            patch("extensions.qwen21.layout.supported", return_value=True),
            patch.dict(engine.os.environ, {"Q21_KEEP_NEGATIVE": "0", "Q21_FAST_CLIP": "0"}),
        ):
            engine.install()
            run = Executor()
            self.assertEqual(run.execute(g, "id", {}, ["save", "adv"]), [["green"], ["blue"]])
            self.assertEqual(calls, ["green", "blue", "unload"])
            calls.clear()
            g["s"]["inputs"]["cfg"] = 1
            self.assertEqual(run.execute(g, "id", {}, ["adv"]), [["green"], ["green"]])
            self.assertEqual(calls, ["green", "unload"])
            calls.clear()
            g["unsafe"] = {"class_type": "Other", "inputs": {"data": ["t", 1]}}
            self.assertEqual(run.execute(g, "id", {}, ["adv", "unsafe"]), [["green"], ["blue"]])
            self.assertEqual(calls, ["green", "blue"])

    def test_cache_boundary_and_error_cleanup(self):
        class Encoder:
            @classmethod
            def fingerprint_inputs(cls, **kwargs):
                raise NotImplementedError

        mappings = {engine.ENCODE: Encoder}

        class Executor:
            def execute(self, workflow, fail=False):
                if fail:
                    raise RuntimeError("interrupted")
                if "is_changed" in workflow["t"]:
                    return workflow["t"]["is_changed"][0]
                return mappings[engine.ENCODE].fingerprint_inputs()

        modules = {
            "nodes": SimpleNamespace(NODE_CLASS_MAPPINGS=mappings, common_ksampler=lambda m: m),
            "execution": SimpleNamespace(PromptExecutor=Executor),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(engine, "known_cfg_path", return_value=True),
            patch.dict(engine.os.environ, {"Q21_KEEP_NEGATIVE": "0"}),
        ):
            engine.install()
            engine.install()
            run = Executor()
            workflow = graph()
            self.assertEqual(run.execute(workflow), "positive")
            with self.assertRaises(RuntimeError):
                run.execute(workflow, fail=True)
            self.assertIsNone(engine.DIRECT_CFG.get())
            workflow["s"]["inputs"]["cfg"] = 2
            workflow["t"]["is_changed"] = ["positive"]
            self.assertEqual(run.execute(workflow), "both")
            self.assertEqual(workflow["t"]["is_changed"], ["positive"])
            self.assertEqual(run.execute(graph()), "positive")
            self.assertIsNone(engine.DIRECT_CFG.get())

    def test_unknown_encoder_stays_original(self):
        class Unknown:
            fingerprint_inputs = None

        entries = {engine.ENCODE: Unknown}
        modules = {
            "nodes": SimpleNamespace(NODE_CLASS_MAPPINGS=entries, common_ksampler=lambda m: m),
            "execution": SimpleNamespace(),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(engine, "known_cfg_path", return_value=False),
        ):
            engine.install()
            self.assertIs(entries[engine.ENCODE], Unknown)
