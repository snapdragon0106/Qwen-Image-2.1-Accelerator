import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from extensions.qwen21.streaming import PrefixTransfers, Reader, host_ready
from extensions.qwen21.window import MAX_BLOCK_BYTES, tiered_prefix


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self.available = Mock(return_value=5 << 30)
        comfy = NS(
            memory_management=NS(RAM_CACHE_HEADROOM=4 << 30),
            system_memory=NS(virtual_memory_available=self.available),
            model_prefetch=NS(pause_malloc_graph=nullcontext),
        )
        self.enterContext(patch.dict(sys.modules, {"comfy": comfy}))
        self.compute, self.copy = Mock(), Mock()
        self.enterContext(patch.object(torch.cuda, "current_stream", return_value=self.compute))
        self.enterContext(patch.object(torch.cuda, "Stream", return_value=self.copy))
        self.enterContext(patch.object(torch.cuda, "stream", return_value=nullcontext()))
        # Exercise the actual buffer copies and event ordering entirely on CPU.
        empty = torch.empty
        self.alloc = self.enterContext(
            patch.object(
                torch, "empty", side_effect=lambda shape, dtype, **kw: empty(shape, dtype=dtype)
            )
        )
        self.transfers = PrefixTransfers(self.device, 64)
        self.cache = Mock(_pending={}, slot={"blocks": {}, "params": {}})
        self.reader = self.transfers.reader(self.cache)

    def test_low_ram_and_pin_failure_do_not_enqueue_transfers(self):
        self.available.return_value = (3 << 30) - 1
        self.assertFalse(host_ready())
        self.assertIsNone(self.transfers.upload(2, torch.ones(4)))
        self.alloc.assert_not_called()
        self.available.return_value += 1
        self.alloc.side_effect = RuntimeError("cannot pin")
        other = PrefixTransfers(self.device, 64)
        self.assertIsNone(other.upload(2, torch.ones(4)))
        self.assertFalse(other.active)
        self.copy.synchronize.assert_called_once()
        self.copy.record_event.assert_not_called()

    def test_reuse_waits_for_host_and_gpu_and_close_drains_inflight_copy(self):
        a, b, c = Mock(), Mock(), Mock()
        self.copy.record_event.side_effect = [a, b, c]
        src = torch.arange(8, dtype=self.dtype)
        buf, _ = self.transfers.upload(10, src)
        other, _ = self.transfers.upload(11, src + 1)
        self.assertFalse(a.synchronize.called)
        reused, _ = self.transfers.upload(12, src[:4] + 2)
        self.assertEqual(buf.data_ptr(), reused.data_ptr())
        self.assertNotEqual(buf.data_ptr(), other.data_ptr())
        self.assertTrue(torch.equal(other, src + 1))
        self.assertTrue(torch.equal(reused, src[:4] + 2))
        a.synchronize.assert_called_once()
        self.assertEqual(self.copy.wait_stream.call_count, 3)
        self.assertEqual(self.alloc.call_count, 2)
        self.transfers.close()
        self.copy.synchronize.assert_called_once()
        self.assertIsNone(self.transfers.host)
        self.assertIsNone(self.transfers.gpu)

    def pending(self, source, output):
        self.cache.slot["blocks"][10] = source
        event = Mock()
        self.reader.pending = (10, source, (output, event))
        self.transfers.consumer = self.compute
        return event

    def test_take_checks_exact_bytes_including_nan_and_signed_zero(self):
        src = torch.tensor([0.0, float("nan")], dtype=self.dtype).reshape(1, 1, 2)
        result = src.clone()
        event = self.pending(src, result)
        self.assertIs(self.reader.take(10, self.device, self.dtype, 1), result)
        self.compute.wait_event.assert_called_once_with(event)
        self.cache.take.assert_not_called()
        src = src[:, :, :1]
        self.pending(src, -src)
        self.assertIs(self.reader.take(10, self.device, self.dtype, 1), self.cache.take.return_value)
        self.assertFalse(self.transfers.active)

    def test_changed_slot_or_native_pending_does_not_consume_private_result(self):
        src = torch.ones(1, dtype=self.dtype)
        self.pending(src, src)
        self.cache.slot = {"blocks": {10: src}, "params": {}}
        self.reader.take(10, self.device, self.dtype, 1)
        self.reader = self.transfers.reader(self.cache)
        self.pending(src, src)
        self.cache._pending[10] = (src, None)
        self.reader.take(10, self.device, self.dtype, 1)
        self.assertEqual(self.cache.take.call_count, 2)
        self.compute.wait_event.assert_not_called()

    def test_only_supported_host_blocks_use_private_prefetch(self):
        # Empty virtual allocation. No physical data is read by the mock uploader.
        with patch.object(self.transfers, "upload", return_value=(None, None)) as upload:
            self.transfers.capacity = MAX_BLOCK_BYTES
            self.cache.slot["blocks"][10] = torch.empty((1, 2, 4128, 32, 128), dtype=self.dtype)
            self.cache.slot["params"][10] = None
            self.reader.prefetch(32, self.device, self.dtype)
            self.reader.prefetch(10, self.device, torch.float16)
            self.reader.prefetch(10, self.device, self.dtype)
            upload.assert_called_once()
            self.assertEqual(self.cache.prefetch.call_count, 2)
            self.assertEqual(self.reader.pending[0], 10)

    def test_sampler_scope_opt_out_and_interruption(self):
        self.cache.store_device = torch.device("cpu")
        self.cache.dtype = "default"
        self.cache.slots = [self.cache.slot]
        cache = self.cache

        class Net:
            def select_prefix_cache(self, key, size, device, options):
                return cache, key == "hit"

        net = Net()
        patcher = NS(
            model=NS(diffusion_model=net), load_device=self.device, loaded_size=lambda: 7368 << 20
        )
        with (
            patch("extensions.qwen21.window._runtime_ok", return_value=True),
            patch("extensions.qwen21.window.dedicated_usage", return_value=12 << 30),
            patch.object(torch.cuda, "get_device_properties", return_value=NS(total_memory=16 << 30)),
        ):
            for enabled in ("0", "1"):
                with (
                    patch.dict(os.environ, Q21_STREAM=enabled),
                    self.assertRaises(InterruptedError),
                    tiered_prefix(patcher),
                ):
                    net.select_prefix_cache("new", 1 << 30, self.device, {})
                    reader, _ = net.select_prefix_cache("hit", 1 << 30, self.device, {})
                    if enabled == "1":
                        self.assertIsInstance(reader, Reader)
                        reader.transfers.stream = self.copy
                    else:
                        self.assertIs(reader, self.cache)
                    raise InterruptedError
                self.assertNotIn("select_prefix_cache", vars(net))
        self.copy.synchronize.assert_called_once()

    def test_partially_resident_weights_can_stream_without_placing_layers(self):
        cache = self.cache
        cache.store_device = torch.device("cpu")
        cache.dtype = "default"
        cache.slots = [cache.slot]

        class Net:
            def select_prefix_cache(self, key, size, device, options):
                return cache, key == "hit"

        net = Net()
        patcher = NS(model=NS(diffusion_model=net), load_device=self.device, loaded_size=lambda: 4 << 30)
        floor = (2304 << 20) + 2 * MAX_BLOCK_BYTES
        with (
            patch("extensions.qwen21.window._runtime_ok", return_value=True),
            patch("extensions.qwen21.window.dedicated_usage") as used,
            patch.object(torch.cuda, "get_device_properties", return_value=NS(total_memory=16 << 30)),
        ):
            for free, enabled, expected in (
                (floor, "1", True),
                (floor - 1, "1", False),
                (floor, "0", False),
            ):
                used.return_value = (16 << 30) - free
                with (
                    patch.dict(os.environ, Q21_HOST_STREAM=enabled),
                    tiered_prefix(patcher, allow_layers=False),
                ):
                    self.assertIs(net.select_prefix_cache("new", 1 << 30, self.device, {})[0], cache)
                    reader, _ = net.select_prefix_cache("hit", 1 << 30, self.device, {})
                    self.assertEqual(isinstance(reader, Reader), expected)
