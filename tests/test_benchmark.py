import unittest
from unittest.mock import patch
from tools import benchmark
from tools.benchmark import verify_run


class BenchmarkTests(unittest.TestCase):
    def test_uncached_configuration_is_scoped_to_child(self):
        with patch.dict("os.environ", {"Q21_VISION_CACHE": "1"}):
            self.assertEqual(benchmark.environment("hip", uncached=True)["Q21_VISION_CACHE"], "0")
            self.assertEqual(benchmark.environment("hip")["Q21_VISION_CACHE"], "1")

    def test_bf16_alone_or_mixed_with_selected_backend(self):
        mixed = "[Q21] 5950 accelerated calls via ['BF16Decoder', 'HipDecoder']\n"
        pure = "[Q21] 5950 accelerated calls via ['BF16Decoder']\n"
        verify_run(mixed * 2, "hip")
        verify_run(pure * 2, "hip", bf16_only=True)
        verify_run(mixed + pure, "hip", bf16_only=[False, True])
        with self.assertRaises(RuntimeError):
            verify_run(pure + mixed, "hip", bf16_only=[False, True])
        for log, mode in [(mixed, "portable"), (pure, "hip"), (pure, "portable")]:
            with self.assertRaises(RuntimeError):
                verify_run(log * 2, mode)

    def test_reference_baseline_leaves_previous_optimizations_on(self):
        with patch.dict("os.environ", {"Q21_REFERENCE": "1", "Q21_FAST_CLIP": "1", "Q21_LAYOUT": "1"}):
            baseline = benchmark.environment("hip-no-ref")
            current = benchmark.environment("hip")
            self.assertEqual(baseline["Q21_REFERENCE"], "0")
            for key in ("Q21_BACKEND", "Q21_FAST_CLIP", "Q21_LAYOUT"):
                self.assertEqual(baseline[key], current[key])
            self.assertEqual(current["Q21_REFERENCE"], "1")
        hip = "[Q21] 5950 accelerated calls via ['HipDecoder']\n" * 2
        verify_run(hip + "[Q21] CLIP omitted", "hip-no-ref")
        for msg in (
            "Verified reference patch projection",
            "Verified layout ('reference',",
            "Vision cache hit",
        ):
            with self.assertRaises(RuntimeError):
                verify_run(hip + "[Q21] " + msg, "hip-no-ref")

    def test_reference_series_checks_every_job(self):
        hip = "[Q21] 5950 accelerated calls via ['HipDecoder']\n"
        verify_run(hip * 3, "hip", 3)
        for log in (hip * 2, hip * 3 + "[Q21] Reference patch mismatch, using original"):
            with self.assertRaises(RuntimeError):
                verify_run(log, "hip", 3)

    def test_baseline_disables_only_new_paths_in_child(self):
        with patch.dict("os.environ", {"Q21_LAYOUT": "1", "Q21_FAST_CLIP": "1"}):
            old = benchmark.environment("hip-base")
            new = benchmark.environment("hip")
            self.assertEqual(old["Q21_BACKEND"], "hip")
            self.assertEqual(new["Q21_BACKEND"], "hip")
            for key in ("Q21_LAYOUT", "Q21_FAST_CLIP"):
                self.assertEqual(old[key], "0")
                self.assertEqual(new[key], "1")

    def test_requires_both_runs_on_expected_backend(self):
        hip = "[Q21] 5949 accelerated calls via ['HipDecoder']\n"
        portable = "[Q21] 5949 accelerated calls via ['PortableDecoder']\n"
        verify_run(hip * 2, "hip")
        verify_run(hip * 2, "hip-base")
        verify_run(portable * 2, "portable")
        verify_run("plain", "stock")
        for text, mode in [
            (hip, "hip"),
            (hip + portable, "portable"),
            (hip, "stock"),
            (hip + hip + "[Q21] Q4_K verification failed", "hip"),
            (hip + hip + "[Q21] Layout mismatch KV", "hip"),
            (hip + hip + "[Q21] Verified layout", "hip-base"),
            (hip + hip + "[Q21] Layout ('GEMM',) unavailable: test", "hip"),
            (hip.replace("5949", "0") * 2, "hip"),
        ]:
            with self.assertRaises(RuntimeError):
                verify_run(text, mode)
