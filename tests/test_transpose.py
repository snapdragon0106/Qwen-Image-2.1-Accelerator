import os
import unittest
from unittest.mock import Mock, patch

import torch

from extensions.qwen21.hip import BLOCK_BYTES, HipDecoder


class TransposeTests(unittest.TestCase):
    def setUp(self):
        self.decoder = HipDecoder.__new__(HipDecoder)
        self.decoder.device = torch.device("cpu")
        self.decoder.kernels = {"Q4_K": 1, "Q6_K": 2}
        self.decoder.transposed_kernels = {"Q4_K": 3, "Q6_K": 4}
        self.decoder.launch = Mock(return_value=0)

    def test_grid_and_stride(self):
        with patch("torch.cuda.device"), patch("torch.cuda.current_stream"):
            for kind in ("Q4_K", "Q6_K"):
                size = BLOCK_BYTES[kind]
                data = torch.empty(64 * 3 * size, dtype=torch.uint8)
                result = self.decoder.decode_transposed(data, kind, (64, 768), torch.bfloat16)
                self.assertEqual(result.shape, (64, 768))
                self.assertEqual(result.stride(), (1, 64))
                self.assertEqual(
                    self.decoder.launch.call_args.args[:5],
                    (self.decoder.transposed_kernels[kind], 12, 2, 1, 256),
                )
                original = self.decoder.decode(data, kind, (64, 768), torch.bfloat16)
                self.assertTrue(original.is_contiguous())
                self.assertEqual(
                    self.decoder.launch.call_args.args[:5], (self.decoder.kernels[kind], 192, 1, 1, 256)
                )

    def test_reject_partial_tiles_and_malformed_data(self):
        data = torch.empty(64 * 144, dtype=torch.uint8)
        for shape in [(16, 1024), (128, 128), (16384,), (32, 2, 256), (64, 512), (-64, -256)]:
            with self.assertRaises(ValueError):
                self.decoder.decode_transposed(data, "Q4_K", shape, torch.bfloat16)
        self.decoder.launch.assert_not_called()

    @unittest.skipUnless(os.environ.get("Q21_TEST_HIP") == "1", "requires ROCm GPU")
    def test_bit_exact_on_device(self):
        device = torch.device("cuda", torch.cuda.current_device())
        decoder = HipDecoder(device)
        generator = torch.Generator().manual_seed(152)
        for kind in ("Q4_K", "Q6_K"):
            size = BLOCK_BYTES[kind]
            data = torch.randint(256, (64 * 3, size), dtype=torch.uint8, generator=generator)
            # Finite FP16 scales, including one negative scale.
            if kind == "Q4_K":
                data[:, :4] = torch.tensor([0, 0x30, 0, 0xB0], dtype=torch.uint8)
            else:
                data[:, -2:] = torch.tensor([0, 0x30], dtype=torch.uint8)
            args = data.to(device), kind, (64, 768), torch.bfloat16
            expected = decoder.decode(*args)
            actual = decoder.decode_transposed(*args)
            self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
