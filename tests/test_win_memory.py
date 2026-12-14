import ctypes as ct
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from extensions.qwen21 import win_memory as wm


class DedicatedUsageTests(unittest.TestCase):
    def setUp(self):
        self.pdh = Mock()
        self.pdh.PdhOpenQueryW.return_value = 0
        self.pdh.PdhAddEnglishCounterW.return_value = 0
        self.pdh.PdhCollectQueryData.return_value = 0
        self.enterContext(patch.object(wm.sys, "platform", "win32"))
        self.dll = self.enterContext(patch.object(ct, "WinDLL", create=True, return_value=self.pdh))

    @unittest.skipUnless(ct.sizeof(ct.c_void_p) == 8, "64-bit Windows ABI")
    def test_mapped_check_only_covers_live_committed_regions(self):
        def query(address, region, size):
            self.assertEqual(size, 48)
            data = region._obj
            data.base, data.size = address & ~4095, 4096
            data.state = 0x1000 if address < 12288 else 0x2000
            data.kind = 0x20000 if 8192 <= address < 12288 else 0x40000
            return size

        self.pdh.VirtualQuery.side_effect = query
        mapped = wm.mapped_pages()

        def item(address, size=512):
            return NS(
                device=NS(type="cpu"), is_contiguous=lambda: True, nbytes=size, data_ptr=lambda: address
            )

        self.assertTrue(mapped(item(4096)))
        self.assertTrue(mapped(item(7680)))
        self.pdh.VirtualQuery.assert_called_once()
        self.assertFalse(mapped(item(7681)))
        self.assertFalse(mapped(item(8192)))
        self.assertFalse(mapped(item(12288)))
        self.assertFalse(mapped(item(0)))
        self.assertFalse(mapped(item(4096, 0)))
        self.pdh.VirtualQuery.side_effect = OSError("not available")
        self.assertFalse(mapped(item(16384)))

    def values(self, *samples):
        def read(counter, flags, size, count, buffer):
            if buffer is None:
                size._obj.value = ct.sizeof(wm._Item) * len(samples) + 32
                return 0x800007D2  # PDH_MORE_DATA
            count._obj.value = len(samples)
            items = ct.cast(buffer, ct.POINTER(wm._Item))
            for i, (status, value) in enumerate(samples):
                items[i].value.status = status
                items[i].value.large = value
            return 0

        self.pdh.PdhGetFormattedCounterArrayW.side_effect = read
        return wm.dedicated_usage()

    def test_largest_valid_adapter_in_bytes(self):
        self.assertEqual(self.values((0, 100), (1, 13 << 30), (0, 42), (2, 16 << 30)), 13 << 30)
        self.assertEqual(
            self.pdh.PdhAddEnglishCounterW.call_args.args[1], r"\GPU Adapter Memory(*)\Dedicated Usage"
        )
        self.pdh.PdhCloseQuery.assert_called_once()

    def test_zero_differs_from_missing_or_invalid_data(self):
        self.assertEqual(self.values((0, 0)), 0)
        self.assertIsNone(self.values())
        self.assertIsNone(self.values((0, -1), (0xC0000BC6, 123)))

    def test_counter_unavailable_closes_query(self):
        self.pdh.PdhAddEnglishCounterW.return_value = 1
        self.assertIsNone(wm.dedicated_usage())
        self.pdh.PdhCloseQuery.assert_called_once()

    def test_failed_collection_does_not_read_stale_data(self):
        self.pdh.PdhCollectQueryData.return_value = 1
        self.assertIsNone(wm.dedicated_usage())
        self.pdh.PdhGetFormattedCounterArrayW.assert_not_called()
        self.pdh.PdhCloseQuery.assert_called_once()

    def test_failed_array_read_closes_query(self):
        self.pdh.PdhGetFormattedCounterArrayW.return_value = 0xC0000BC6
        self.assertIsNone(wm.dedicated_usage())
        self.pdh.PdhCloseQuery.assert_called_once()

    def test_failed_open_never_closes_invalid_query(self):
        self.pdh.PdhOpenQueryW.return_value = 1
        self.assertIsNone(wm.dedicated_usage())
        self.pdh.PdhCloseQuery.assert_not_called()

    def test_platform_and_dll_fallbacks(self):
        with patch.object(wm.sys, "platform", "linux"):
            self.assertIsNone(wm.dedicated_usage())
            self.dll.assert_not_called()
        self.dll.side_effect = OSError("PDH unavailable")
        self.assertIsNone(wm.dedicated_usage())
