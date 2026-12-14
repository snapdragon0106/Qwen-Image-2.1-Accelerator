import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from extensions.qwen21.residency import GIB, choose_limit, limit_weights


class Patcher:
    def __init__(self):
        self.current = 0
        self.load_device = SimpleNamespace(type="cuda")
        self.requests = []

    def loaded_size(self):
        return self.current

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        self.requests.append((device_to, extra_memory, force_patch_weights))
        self.current += extra_memory
        return extra_memory


class ResidencyTests(unittest.TestCase):
    def test_guided_encoder_keeps_room_for_image_and_temporary_buffers(self):
        from extensions.qwen21.residency import encoder_limit

        self.assertEqual(encoder_limit(16 * GIB, 7 * GIB), 5 * GIB)
        self.assertEqual(encoder_limit(16 * GIB, 5 * GIB), 7 * GIB)
        with patch.dict(os.environ, Q21_ENCODER_HEADROOM="0"):
            self.assertEqual(encoder_limit(16 * GIB, 7 * GIB), 6 * GIB)
        self.assertEqual(encoder_limit(16 * GIB, 12 * GIB), 4 * GIB)
        for total, external in ((16 * GIB, None), (16 * GIB, 4 * GIB), (24 * GIB, 7 * GIB)):
            self.assertIsNone(encoder_limit(total, external))

    def test_two_reference_conditions_leave_room_for_second_prefix(self):
        args = ("auto", 16 * GIB, 7 * GIB, True)
        self.assertEqual(choose_limit(*args, external=6 * GIB, guided=True), 4 * GIB)
        self.assertIsNone(choose_limit(*args, external=6 * GIB, guided=True, reference=False))
        self.assertEqual(choose_limit("6", *args[1:], external=6 * GIB, guided=True), 6 * GIB)

    def test_allow_for_existing_vram_pressure_and_scratch_space(self):
        size = int(7.2 * GIB)
        self.assertIsNone(choose_limit("auto", 16 * GIB, size, True, external=GIB))
        self.assertEqual(choose_limit("auto", 16 * GIB, size, True, external=6 * GIB), int(6.5 * GIB))
        self.assertIsNone(choose_limit("auto", 16 * GIB, size, True, external=6 * GIB, reference=False))
        self.assertEqual(choose_limit("auto", 16 * GIB, size, True, external=7 * GIB), int(5.5 * GIB))
        self.assertIsNone(choose_limit("auto", 16 * GIB, 4 * GIB, True, external=5 * GIB))
        self.assertEqual(choose_limit("auto", 16 * GIB, size, True, external=12 * GIB), GIB)
        self.assertIsNone(choose_limit("auto", 16 * GIB, size, False, external=5 * GIB))

    def test_bound_only_large_models_on_profiled_cards(self):
        self.assertEqual(choose_limit("auto", 16 * GIB, 13 * GIB, True), 8704 * 2**20)
        self.assertIsNone(choose_limit("auto", 16 * GIB, 7 * GIB, True))
        self.assertIsNone(choose_limit("auto", 16 * GIB, 13 * GIB, False))
        self.assertIsNone(choose_limit("auto", 24 * GIB, 13 * GIB, True))
        self.assertIsNone(choose_limit("0", 16 * GIB, 13 * GIB, True))
        self.assertEqual(choose_limit("6.25", 16 * GIB, 7 * GIB, False), int(6.25 * GIB))
        for bad in ("-1", "NaN", "inf", "bad", "0.000000000001"):
            with self.assertRaises(ValueError):
                choose_limit(bad, 16 * GIB, 13 * GIB, True)

    def test_limit_incremental_requests_keep_unloads_and_restore_on_error(self):
        p = Patcher()
        device = p.load_device
        with self.assertRaises(InterruptedError), limit_weights(p, 100):
            self.assertEqual(p.partially_load(device, 60), 60)
            self.assertEqual(p.partially_load(device, 1000, force_patch_weights=True), 40)
            self.assertEqual(p.requests[-1], (device, 40, True))
            self.assertEqual(p.partially_load(device, -20), -20)
            p.current = 112
            self.assertEqual(p.partially_load(device, 10), -12)
            raise InterruptedError
        self.assertNotIn("partially_load", vars(p))
        self.assertEqual(p.partially_load(device, 150), 150)

    def test_no_override_of_custom_loader_or_other_device(self):
        p = Patcher()
        with limit_weights(p, 100):
            self.assertEqual(p.partially_load("another", 300), 300)
        p.partially_load = custom = lambda device, extra_memory: 600
        with limit_weights(p, 100):
            self.assertIs(p.partially_load, custom)
        self.assertIs(p.partially_load, custom)
