import unittest
from threading import Event
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from extensions.qwen21 import prefetch


class PrefetchTests(unittest.TestCase):
    def test_each_range_requested_once_even_for_partial_batch(self):
        spans = [(i, 100) for i in range(19)]
        with patch.object(prefetch, "_send") as send:
            prefetch._send_batches(spans, True)
            groups = [c.args[0] for c in send.call_args_list]
            self.assertCountEqual(groups, [spans[:8], spans[8:16], spans[16:]])
            send.reset_mock()
            with patch.dict(prefetch.os.environ, Q21_IO_BATCH="0"):
                prefetch._send_batches(spans, True)
            send.assert_called_once_with(spans)

    def test_file_hint_uses_mapping_without_writing(self):
        from pathlib import Path

        p = Path(__file__)
        before = p.read_bytes()
        with patch.object(prefetch, "_send") as send:
            prefetch._warm_file(p)
            self.assertEqual(send.call_count, 1)
            address, size = send.call_args.args[0][0]
            self.assertTrue(address)
            self.assertEqual(size, len(before))
        self.assertEqual(p.read_bytes(), before)

    def test_unrelated_or_disabled_file_hint_never_starts_worker(self):
        with patch.object(prefetch, "Thread") as worker:
            for name in (None, "different.gguf", "../qwen-image-2.1-UC-Q8_0.gguf"):
                with prefetch.warm_weight(name):
                    pass
            with patch.dict(prefetch.os.environ, {"Q21_FILE_HINT": "0"}):
                with prefetch.warm_weight("qwen-image-2.1-UC-Q8_0.gguf"):
                    pass
            worker.assert_not_called()

    def test_only_large_cpu_storages_once(self):
        data = torch.empty(2**20, dtype=torch.uint8)
        tiny = torch.zeros(100, dtype=torch.uint8)
        remote = torch.empty(2**22, dtype=torch.uint8, device="meta")
        tensors = [NS(_qdata=data), data[100:], tiny, remote]
        self.assertEqual(prefetch.ranges(tensors), [(data.data_ptr(), data.nbytes)])

    def test_upload_overlaps_but_waits_for_worker_on_exit(self):
        data = torch.empty(2**20, dtype=torch.uint8)
        model = NS(parameters=lambda: [data])
        started, release, finished = Event(), Event(), Event()

        def send(spans):
            started.set()
            release.wait(5)
            finished.set()

        with patch.object(prefetch, "_send", side_effect=send) as hint:
            with self.assertRaisesRegex(ValueError, "cancel"):
                with prefetch.upload_hint(model, True, available=10 << 30) as started_worker:
                    self.assertTrue(started_worker)
                    self.assertFalse(prefetch.file_hint_ready(12 << 30, 7 << 30))
                    self.assertTrue(prefetch.file_hint_ready(13 << 30, 7 << 30))
                    self.assertTrue(started.wait(3))
                    self.assertFalse(finished.is_set())
                    release.set()
                    raise ValueError("cancel")
            self.assertTrue(finished.is_set())
            self.assertTrue(prefetch.file_hint_ready(10 << 30, 7 << 30))
            self.assertFalse(prefetch.file_hint_ready((10 << 30) - 1, 7 << 30))
            hint.assert_called_once_with([(data.data_ptr(), data.nbytes)])

    def test_skipped_upload_does_not_keep_weights_alive(self):
        from weakref import ref
        import gc

        weights = [torch.empty(2**20, dtype=torch.uint8)]
        storage = ref(weights[0].untyped_storage())
        model = NS(parameters=lambda: iter(weights))
        with prefetch.upload_hint(model, True, available=0) as started_worker:
            self.assertFalse(started_worker)
            weights.clear()
            gc.collect()
            self.assertTrue(storage() is None)

    def test_upload_disabled_and_under_pressure(self):
        data = torch.empty(2**20, dtype=torch.uint8)
        model = NS(parameters=lambda: [data])
        with patch.object(prefetch, "_send") as hint:
            for enabled, free in ((False, 10 << 30), (True, 0)):
                with prefetch.upload_hint(model, enabled, available=free):
                    pass
            hint.assert_not_called()

    def test_page_views_are_bounded_and_read_only(self):
        data = torch.arange(8195, dtype=torch.int32).to(torch.uint8)
        storage = data.untyped_storage()
        resizable = storage.resizable()
        view = prefetch._pages(storage)
        self.assertEqual(storage.resizable(), resizable)
        self.assertFalse(view.flags.writeable)
        self.assertEqual(view.strides, (4096,))
        self.assertEqual(view.tolist(), data[::4096].tolist())
        self.assertEqual(len(prefetch._pages(torch.empty(4096, dtype=torch.uint8).untyped_storage())), 1)

    def test_skip_under_pressure(self):
        weight = torch.empty(2**20, dtype=torch.uint8)
        model = NS(parameters=lambda: [weight])
        with patch.object(prefetch, "_send") as send:
            prefetch.request(model, available=0)
            send.assert_not_called()
            send.side_effect = OSError("not supported")
            prefetch.request(model, available=10 << 30)
            send.assert_called_once()
