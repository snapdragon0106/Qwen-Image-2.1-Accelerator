"""Exercise the graph boundary without loading a second ComfyUI server."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from extensions.qwen21 import engine
from test_engine import graph


class GraphCacheTests(unittest.TestCase):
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
            self.assertFalse(engine.POSITIVE_ONLY.get())
            workflow["s"]["inputs"]["cfg"] = 2
            self.assertEqual(run.execute(workflow), "both")
            self.assertEqual(run.execute(graph()), "positive")
            self.assertFalse(engine.POSITIVE_ONLY.get())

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
