import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from extensions.qwen21 import hip


class PreparationTests(TestCase):
    def setUp(self):
        hip._cached.cache_clear()
        self.addCleanup(hip._cached.cache_clear)

    def test_cache_distinguishes_source_and_keeps_no_files(self):
        first = object()
        second = object()
        with patch.object(hip, "_build", side_effect=[first, second]) as builder:
            self.assertIs(hip._cached("gfx1200", "wave.hip", b"original"), first)
            self.assertIs(hip._cached("gfx1200", "wave.hip", b"original"), first)
            self.assertIs(hip._cached("gfx1200", "wave.hip", b"revised"), second)
            self.assertEqual(builder.call_count, 2)

    def test_cancelled_encode_joins_worker_and_reuses_native_compiler_result(self):
        # Construct paths outside the OS mock so this also runs on Linux.
        path = Path(hip.__file__)
        with (
            patch.object(hip, "Path", return_value=path),
            patch.object(hip.os, "name", "nt"),
            patch.object(hip.torch, "__version__", "2.9.1+rocm7.2.1"),
            patch.dict(os.environ, {"Q21_PREPARE_HIP": "1"}),
            patch.object(hip, "_build", side_effect=lambda _arch, _name, src: src) as builder,
        ):
            with self.assertRaises(KeyboardInterrupt), hip.prepare(True):
                raise KeyboardInterrupt()
            self.assertEqual(builder.call_count, len(hip._PROMPT_KERNELS))
            with hip.prepare(True):
                for name in hip._PROMPT_KERNELS:
                    self.assertEqual(hip._compile("gfx1200", name), path.with_name(name).read_bytes())
            self.assertEqual(builder.call_count, len(hip._PROMPT_KERNELS))

    def test_preparation_failure_is_optional_and_does_not_poison_the_cache(self):
        with patch.object(hip, "_compile", side_effect=RuntimeError("compiler unavailable")) as compile_:
            hip._prepare()
            self.assertEqual(compile_.call_count, 1)
            self.assertEqual(hip._cached.cache_info().currsize, 0)
        with patch.object(hip, "_build", side_effect=[ValueError, b"module"]):
            with self.assertRaises(ValueError):
                hip._cached("gfx1200", "wave.hip", b"x")
            self.assertEqual(hip._cached("gfx1200", "wave.hip", b"x"), b"module")

    def test_opt_out_and_other_runtimes_never_start_a_worker(self):
        with (
            patch.object(hip, "Thread") as create,
            patch.object(hip.os, "name", "nt"),
            patch.object(hip.torch, "__version__", "2.9.1+rocm7.2.1"),
        ):
            with patch.dict(os.environ, {"Q21_PREPARE_HIP": "0"}), hip.prepare(True):
                create.assert_not_called()
            with hip.prepare(False):
                create.assert_not_called()
            with patch.object(hip.torch, "__version__", "other"), hip.prepare(True):
                create.assert_not_called()
            with patch.object(hip.os, "name", "posix"), hip.prepare(True):
                create.assert_not_called()
