import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import torch

from extensions.qwen21 import residency as r


class HostMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = NS(
            RAM_CACHE_HEADROOM=3 * r.GIB,
            extra_ram_release=Mock(return_value=1),
            extra_ram_release_callback=Mock(),
        )
        self.available = Mock(return_value=3927 * 2**20)
        comfy = NS(
            memory_management=self.memory, system_memory=NS(virtual_memory_available=self.available)
        )
        self.enterContext(patch.dict(sys.modules, {"comfy": comfy}))
        self.enterContext(patch.dict(os.environ, Q21_RAM_RETRY="1"))
        self.enterContext(patch("extensions.qwen21.prefix.verified_module"))
        self.gc = self.enterContext(patch("gc.collect"))

    def test_low_ram_rechecks_actual_available_bytes_after_release(self):
        size = 4278 * 2**20
        target = size + 3 * r.GIB
        self.available.side_effect = [3927 * 2**20, 4 * r.GIB, target]
        self.assertTrue(r.host_ready(size))
        self.assertEqual(
            self.memory.extra_ram_release.call_args_list,
            [call(target, free_active=False), call(target, free_active=True)],
        )
        self.gc.assert_called_once()

    def test_use_inactive_entries_first_and_keep_active_cache_if_possible(self):
        self.available.side_effect = [3 * r.GIB, 8 * r.GIB]
        self.assertTrue(r.host_ready(4 * r.GIB))
        self.memory.extra_ram_release.assert_called_once_with(7 * r.GIB, free_active=False)

    def test_no_evict_when_ready_or_disabled(self):
        self.available.return_value = 7 * r.GIB
        self.assertTrue(r.host_ready(4 * r.GIB))
        with patch.dict(os.environ, Q21_RAM_RETRY="0"):
            self.available.return_value = 3 * r.GIB
            self.assertFalse(r.host_ready(4 * r.GIB))
        self.memory.extra_ram_release.assert_not_called()

    def test_released_count_does_not_override_real_shortfall(self):
        self.memory.extra_ram_release.return_value = 20 * r.GIB
        self.assertFalse(r.host_ready(4 * r.GIB))
        self.assertEqual(self.memory.extra_ram_release.call_count, 2)

    def test_uc_requests_upload_headroom_without_changing_host_safety_floor(self):
        self.available.return_value = 8 * r.GIB
        self.assertTrue(r.host_ready(4 * r.GIB, direct_uc=True))
        self.assertEqual(
            self.memory.extra_ram_release.call_args_list,
            [call(12 * r.GIB, free_active=False), call(12 * r.GIB, free_active=True)],
        )
        self.memory.extra_ram_release.reset_mock()
        with patch.dict(os.environ, Q21_UPLOAD_HEADROOM="0"):
            self.assertTrue(r.host_ready(4 * r.GIB, direct_uc=True))
        self.memory.extra_ram_release.assert_not_called()
        self.available.return_value = 7 * r.GIB - 1
        self.assertFalse(r.host_ready(4 * r.GIB, direct_uc=True))

    def test_no_reclamation_if_comfy_cache_disabled(self):
        self.memory.extra_ram_release_callback = None
        self.assertFalse(r.host_ready(4 * r.GIB))
        self.memory.extra_ram_release.assert_not_called()
        self.gc.assert_not_called()

    def test_accounts_for_comfy_reserve_and_unverified_runtime(self):
        memory = NS(RAM_CACHE_HEADROOM=6 * r.GIB)
        system = NS(virtual_memory_available=lambda: 8 * r.GIB)
        comfy = NS(memory_management=memory, system_memory=system)
        with (
            patch.dict(sys.modules, {"comfy": comfy}),
            patch("extensions.qwen21.prefix.verified_module") as verified,
        ):
            self.assertTrue(r.host_ready(4 * r.GIB))
            self.assertFalse(r.host_ready(4 * r.GIB + 1))
            memory.RAM_CACHE_HEADROOM = 0
            self.assertFalse(r.host_ready(5 * r.GIB + 1))
            verified.return_value = None
            self.assertFalse(r.host_ready(4 * r.GIB))


class HostPrefixTests(unittest.TestCase):
    def setUp(self):
        weight = NS(tensor_type=NS(name="Q8_0"))
        block = NS(attn=NS(to_q=NS(weight=weight)))
        self.net = NS(transformer_blocks=[block] * 32, inner_dim=4096)
        self.options = {}
        self.model = NS(
            model=NS(diffusion_model=self.net, get_dtype_inference=lambda: torch.bfloat16),
            model_options={"transformer_options": self.options},
        )
        self.ref = NS(shape=(1, 64, 86, 48))
        self.pos = [[NS(shape=(1, 111, 4096)), {"reference_latents": [self.ref]}]]
        self.neg = [[NS(shape=(1, 117, 4096)), {"reference_latents": [self.ref]}]]
        self.args = (20261017, 25, 4, "euler", "simple", self.pos, self.neg, {"samples": self.ref})
        self.limit = 3 * r.GIB
        env = patch.dict(
            os.environ,
            Q21_HOST_PREFIX="1",
            Q21_RESIDENT_GIB="auto",
            Q21_PREFIX="1",
            Q21_REFERENCE="1",
            Q21_HOST_WEIGHTS="1",
        )
        env.start()
        self.addCleanup(env.stop)
        check = patch.object(r, "host_ready", return_value=True)
        self.ready = check.start()
        self.addCleanup(check.stop)

    def run_budget(self):
        return r.sampling_budget(self.model, self.limit, self.args)

    def test_scoped_native_full_precision_and_exact_bytes(self):
        with self.assertRaises(InterruptedError), self.run_budget() as budget:
            self.assertEqual(budget, 5 * r.GIB)
            self.assertEqual(self.options["qwen_image21_cache"], {"device": "cpu", "dtype": "default"})
            self.ready.assert_called_once_with(4242 * 2**20, direct_uc=False)
            raise InterruptedError
        self.assertEqual(self.options, {})

    def test_low_ram_or_unknown_runtime_keeps_original(self):
        self.ready.return_value = False
        self.assert_inactive()
        self.ready.side_effect = OSError("counter")
        self.assert_inactive()

    def assert_inactive(self):
        before = self.options.copy()
        with self.run_budget() as budget:
            self.assertEqual(budget, self.limit)
            self.assertEqual(before, self.options)

    def test_preserves_user_settings(self):
        for key, value in (
            ("Q21_HOST_PREFIX", "0"),
            ("Q21_RESIDENT_GIB", "2"),
            ("Q21_REFERENCE", "0"),
            ("Q21_PREFIX", "0"),
        ):
            with patch.dict(os.environ, {key: value}):
                self.assert_inactive()
        for key in ("qwen_image21_cache", "optimized_attention_override"):
            self.options[key] = {}
            self.assert_inactive()
            self.options.clear()
        with self.run_budget():
            self.options["qwen_image21_cache"] = custom = {"device": "off"}
        self.assertIs(self.options["qwen_image21_cache"], custom)

    def test_avoid_precision_and_batching_changes(self):
        with patch.object(self.model.model, "get_dtype_inference", return_value=torch.float32):
            self.assert_inactive()
        with patch.object(self.neg[0][0], "shape", self.pos[0][0].shape):
            self.assert_inactive()

    def test_budget_bounds_under_external_memory_pressure(self):
        for old, expected in ((2, 4), (2.5, 4.5), (3, 5), (5.25, 7.25), (5.75, 7.5)):
            self.limit = int(old * r.GIB)
            with self.run_budget() as budget:
                self.assertEqual(budget, int(expected * r.GIB))

    def test_only_direct_uc_can_take_last_few_mib_from_host_prefix_scratch(self):
        # 4.9 GiB of desktop allocations used to evict the last Q8 layers.
        for before, after in ((7228, 7368), (6984, 7368), (6472, 7368), (6471, 6471), (7480, 7480)):
            self.limit = (before - 2048) << 20
            with r.sampling_budget(self.model, self.limit, self.args, direct_uc=True) as budget:
                self.assertEqual(budget, after << 20)
                self.assertGreaterEqual(self.limit + (6 << 30) - budget, 3200 << 20)
            with patch.dict(os.environ, Q21_COMPACT_Q8="0"):
                with r.sampling_budget(self.model, self.limit, self.args, direct_uc=True) as budget:
                    self.assertEqual(budget, (after if before >= 6984 else before) << 20)
            with self.run_budget() as budget:
                self.assertEqual(budget, before << 20)
            with patch.dict(os.environ, Q21_FIT_Q8="0"):
                with r.sampling_budget(self.model, self.limit, self.args, direct_uc=True) as budget:
                    self.assertEqual(budget, before << 20)
            self.assertEqual(self.options, {})

    def test_direct_uc_does_not_borrow_space_when_ram_or_fallback_disallows_it(self):
        self.limit = 5140 << 20
        with patch.object(r, "host_ready", return_value=False):
            with r.sampling_budget(self.model, self.limit, self.args, direct_uc=True) as budget:
                self.assertEqual(budget, self.limit)
                self.assertEqual(self.options, {})
        with patch.dict(os.environ, Q21_HOST_WEIGHTS="0"):
            with r.sampling_budget(self.model, self.limit, self.args, direct_uc=True) as budget:
                self.assertEqual(budget, 4608 << 20)

    def test_near_two_gib_keeps_four_gib_scratch_and_requires_ram(self):
        for mib in (1536, 2042, 2047):
            self.limit = mib << 20
            with self.run_budget() as budget:
                self.assertEqual(budget, self.limit + 2 * r.GIB)
                self.assertEqual(self.options["qwen_image21_cache"]["device"], "cpu")
            with patch.dict(os.environ, Q21_HOST_PRESSURE="0"):
                self.assert_inactive()
            with patch.object(r, "host_ready", return_value=False):
                self.assert_inactive()
        self.limit = (1536 << 20) - 1
        self.assert_inactive()

    def test_legacy_cap_keeps_host_cache_and_respects_low_budget(self):
        with patch.dict(os.environ, Q21_HOST_WEIGHTS="0"):
            for limit, expected in ((2, 4), (5.75, 4.5)):
                self.limit = int(limit * r.GIB)
                with self.run_budget() as budget:
                    self.assertEqual(budget, int(expected * r.GIB))
                    self.assertEqual(self.options["qwen_image21_cache"]["device"], "cpu")

    def test_only_profiled_single_reference_and_standard_q8(self):
        for limit in (None, r.GIB, 6 * r.GIB):
            self.limit = limit
            self.assert_inactive()
        self.limit = 3 * r.GIB
        for args in ((), self.args[:2] + (1,) + self.args[3:], self.args[:-1] + ({},)):
            with patch.object(self, "args", args):
                self.assert_inactive()
        for shape in ((2, 64, 86, 48), (1, 64, 48, 48), (1, 64, 128, 128)):
            with patch.object(self.ref, "shape", shape):
                self.assert_inactive()
        with patch.object(self.net.transformer_blocks[0].attn.to_q.weight.tensor_type, "name", "Q4_K"):
            self.assert_inactive()
        with patch.object(self.pos[0][0], "shape", (1, 513, 4096)):
            self.assert_inactive()
        self.neg[0][1]["reference_latents"].append(self.ref)
        self.assert_inactive()

    def test_disable_gpu_prefix_keeps_beta6_placement(self):
        self.limit = int(5.5 * r.GIB)
        with (
            patch.dict(os.environ, Q21_GPU_PREFIX="0"),
            patch("extensions.qwen21.window.tiered_prefix", side_effect=AssertionError),
            self.run_budget() as budget,
        ):
            self.assertEqual(budget, 7680 << 20)
            self.assertEqual(self.options["qwen_image21_cache"]["device"], "cpu")
