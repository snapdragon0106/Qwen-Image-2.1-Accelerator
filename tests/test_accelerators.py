import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from extensions.qwen21 import engine
from extensions.qwen21.portable import PortableDecoder
from test_portable import samples
import launch


def runtime(cuda=False, xpu=False, hip=False):
    def api(enabled):
        return NS(is_available=lambda: enabled)

    return NS(cuda=api(cuda), xpu=api(xpu), version=NS(hip="7" if hip else None))


class AcceleratorTests(unittest.TestCase):
    def test_runtime_detection(self):
        for expected, rt in [
            ("cpu", runtime()),
            ("cuda", runtime(cuda=True)),
            ("rocm", runtime(cuda=True, hip=True)),
            ("xpu", runtime(xpu=True)),
            ("xpu", runtime(xpu=True, cuda=True)),
        ]:
            self.assertEqual(launch.detect(rt), expected)
        self.assertEqual(launch.detect(NS(cuda=runtime().cuda)), "cpu")

    def test_mismatch_never_silently_becomes_cpu_or_rocm(self):
        for requested, detected in [("cuda", "rocm"), ("xpu", "cpu"), ("cuda", "xpu"), ("rocm", "cuda")]:
            with self.assertRaises(ValueError):
                launch.resolve(requested, detected, "auto")
        with self.assertRaises(ValueError):
            launch.resolve("xpu", "xpu", "hip")
        self.assertEqual(launch.resolve("auto", "cuda", "auto"), "portable")
        self.assertEqual(launch.resolve("auto", "xpu", "auto"), "portable")
        self.assertEqual(launch.resolve("auto", "rocm", "auto"), "auto")

    def test_intel_stages_only_on_small_devices(self):
        patcher = NS(load_device=NS(type="xpu"))
        unloaded = []
        mm = NS(
            get_total_memory=lambda _: 12 << 30,
            loaded_models=lambda: [],
            unload_model_and_clones=unloaded.append,
        )
        with (
            patch.dict("os.environ", Q21_BACKEND="portable"),
            engine.stage_models(mm, NS(patcher=patcher)),
        ):
            pass
        self.assertEqual(unloaded, [patcher])

    def test_tiled_decode_preserves_all_bits(self):
        for kind in ("Q4_K", "Q6_K"):
            data = samples(kind, 17)
            for dt in [torch.float16, torch.bfloat16, torch.float32]:
                ref = PortableDecoder("cpu").decode(data, kind, (17, 16, 16), dt)
                tiled = PortableDecoder("cpu", block_limit=5)
                with patch.object(
                    tiled,
                    "_q4" if kind == "Q4_K" else "_q6",
                    wraps=tiled._q4 if kind == "Q4_K" else tiled._q6,
                ) as fn:
                    y = tiled.decode(data, kind, (17, 16, 16), dt)
                    self.assertEqual(fn.call_count, 4)
                    self.assertTrue(torch.equal(ref.view(torch.uint8), y.view(torch.uint8)))
