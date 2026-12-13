import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
from extensions.qwen21 import residency as r
from extensions.qwen21.window import TieredCache, tiered_prefix


class Store:
    def __init__(self):
        self.slots = [{"blocks": {}, "params": {}} for _ in range(2)]
        self.slot = self.slots[0]
        self.pending = {}

    def put(self, i, t):
        self.slot["blocks"][i] = t.clone()
        self.slot["params"][i] = None

    def take(self, i):
        if i not in self.pending:
            self.prefetch(i)
        return self.pending.pop(i)

    def prefetch(self, i):
        self.pending[i] = self.slot["blocks"][i]


class PrefixWindowTests(unittest.TestCase):
    def test_bytes_reserved_for_two_slots(self):
        # Never consume the last 1.5 GiB or keep more than 10 layers per slot.
        self.assertEqual(r.local_layers(68 << 20, 1 << 30), 0)
        self.assertEqual(r.local_layers(68 << 20, (1536 + 135) << 20), 0)
        self.assertEqual(r.local_layers(68 << 20, (1536 + 136) << 20), 1)
        self.assertEqual(r.local_layers(68 << 20, (1536 + 1224) << 20), 9)
        self.assertEqual(r.local_layers(68 << 20, 10 << 30), 10)

    def test_missing_budget_falls_back(self):
        self.assertEqual(r.local_layers(0, 10 << 30), 0)
        self.assertEqual(r.local_layers(68 << 20, None), 0)

    def test_slots_have_separate_packed_storage_and_are_released(self):
        base = Store()
        refs = []
        for index in (0, 1):
            base.slot = base.slots[index]
            proxy = TieredCache(base, 2, torch.device("cpu"))
            for i in range(3):
                proxy.put(i, torch.full((12,), index * 10 + i, dtype=torch.bfloat16))
            tensors = base.slot["blocks"]
            ptrs = [t.untyped_storage().data_ptr() for t in tensors.values()]
            self.assertEqual(ptrs[0], ptrs[1])
            self.assertNotEqual(ptrs[1], ptrs[2])
            refs.append(weakref.ref(tensors[0]))
        for index in (1, 0):
            base.slot = base.slots[index]
            for i in range(3):
                base.prefetch(i)
                self.assertTrue((base.take(i) == index * 10 + i).all())
        del tensors, proxy
        base.slot = None
        base.slots.clear()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_allocation_failure_uses_native_storage(self):
        base = Store()
        proxy = TieredCache(base, 2, torch.device("cpu"))
        t = torch.arange(12, dtype=torch.bfloat16)
        with patch.object(torch, "empty", side_effect=torch.OutOfMemoryError):
            proxy.put(0, t)
        self.assertIsNot(proxy.take(0), t)
        self.assertTrue(torch.equal(proxy.take(0), t))

    def test_selection_unwinds_on_cancel(self):
        class Net:
            def select_prefix_cache(self, *args):
                return None, False

        net = Net()
        patcher = SimpleNamespace(model=SimpleNamespace(diffusion_model=net))
        with patch("extensions.qwen21.window._runtime_ok", return_value=True):
            with self.assertRaises(InterruptedError), tiered_prefix(patcher):
                self.assertEqual(net.select_prefix_cache(None, 0, None, {}), (None, False))
                raise InterruptedError
        self.assertNotIn("select_prefix_cache", vars(net))

    def test_unsupported_data_keeps_native_storage(self):
        base = Store()
        proxy = TieredCache(base, 1, torch.device("cpu"))
        t = torch.arange(12, dtype=torch.bfloat16)
        for v in (t.float(), t[::2]):
            proxy.put(0, v)
            self.assertIsNot(proxy.take(0), v)

    def test_cache_selection_respects_capacity_and_native_slots(self):
        base = Store()
        base.store_device = torch.device("cpu")
        base.dtype = "default"
        gpu = torch.device("cuda:0")

        class Net:
            def select_prefix_cache(self, key, size, device, options):
                return base, key == "hit"

        net = Net()
        patcher = SimpleNamespace(
            model=SimpleNamespace(diffusion_model=net),
            load_device=gpu,
            loaded_size=lambda: 7368 << 20,
        )

        def select(key="new", device=gpu):
            return net.select_prefix_cache(key, 2 << 30, device, {})[0]

        with (
            patch("extensions.qwen21.window._runtime_ok", return_value=True),
            patch("extensions.qwen21.window.dedicated_usage", return_value=12 << 30) as used,
            patch.object(
                torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=16 << 30)
            ),
        ):
            with tiered_prefix(patcher):
                self.assertIs(select("hit"), base)
                self.assertIs(select(device=torch.device("cuda:1")), base)
                base.dtype = "int8"
                self.assertIs(select(), base)
                base.dtype = "default"
                base.slot["blocks"][0] = torch.ones(1)
                self.assertIs(select(), base)
                base.slot["blocks"].clear()
                self.assertIsInstance(select(), TieredCache)
            for unavailable in (0, None, 15 << 30):
                used.return_value = unavailable
                with tiered_prefix(patcher):
                    self.assertIs(select(), base)
            used.return_value = 12 << 30
            patcher.loaded_size = lambda: 4500 << 20
            with tiered_prefix(patcher):
                self.assertIs(select(), base)
