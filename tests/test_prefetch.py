import unittest
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
from extensions.qwen21 import prefetch


class PrefetchTests(unittest.TestCase):
    def test_only_large_cpu_storages_once(self):
        data = torch.empty(2**20, dtype=torch.uint8)
        tiny = torch.zeros(100, dtype=torch.uint8)
        remote = torch.empty(2**22, dtype=torch.uint8, device="meta")
        tensors = [NS(_qdata=data), data[100:], tiny, remote]
        self.assertEqual(prefetch.ranges(tensors), [(data.data_ptr(), data.nbytes)])

    def test_skip_under_pressure(self):
        weight = torch.empty(2**20, dtype=torch.uint8)
        model = NS(parameters=lambda: [weight])
        with patch.object(prefetch, "_send") as send:
            prefetch.request(model, available=0)
            send.assert_not_called()
            send.side_effect = OSError("not supported")
            prefetch.request(model, available=10 << 30)
            send.assert_called_once()
