import importlib.util
import os
import struct
import unittest
from unittest.mock import Mock, patch

import torch

from extensions.qwen21.hip import HipDecoder
from extensions.qwen21.portable import PortableDecoder


def packed_q8(count):
    data = torch.randint(
        256, (count, 34), dtype=torch.uint8, generator=torch.Generator().manual_seed(152)
    )
    scales = torch.linspace(-0.2, 0.2, count, dtype=torch.float16)
    scales[:4] = torch.tensor([0.0, -0.0, 2**-24, -(2**-24)], dtype=torch.float16)
    data[:, :2] = scales.view(torch.uint8).view(count, 2)
    data[:, 2:6] = torch.tensor([0, 127, 128, 255], dtype=torch.uint8)
    return data


class Q8Tests(unittest.TestCase):
    def test_signed_values_and_fp16_rounding(self):
        data = packed_q8(257)
        values = []
        for row in data.tolist():
            scale, *codes = struct.unpack("<e32b", bytes(row))
            values.append([scale * code for code in codes])
        expected = torch.tensor(values, dtype=torch.float16)
        for limit in (5, 1024):
            decoder = PortableDecoder("cpu", block_limit=limit)
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                result = decoder.decode(data, "Q8_0", (257, 32), dtype)
                self.assertTrue(
                    torch.equal(result.view(torch.uint8), expected.to(dtype).view(torch.uint8))
                )

    @unittest.skipUnless(os.environ.get("QWEN_GGUF_DEQUANT"), "requires ComfyUI-GGUF")
    def test_installed_reference(self):
        spec = importlib.util.spec_from_file_location("gguf_reference", os.environ["QWEN_GGUF_DEQUANT"])
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        data = packed_q8(257)
        expected = reference.dequantize(data, reference.gguf.GGMLQuantizationType.Q8_0, (257, 32))
        result = PortableDecoder("cpu").decode(data, "Q8_0", (257, 32), torch.float16)
        self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))

    def test_shape_and_launch(self):
        decoder = HipDecoder.__new__(HipDecoder)
        decoder.device = torch.device("cpu")
        decoder.kernels = {"Q8_0": 1}
        decoder.transposed_kernels = {"Q8_0": 2}
        decoder.launch = Mock(return_value=0)
        data = packed_q8(257)
        for target in (decoder, PortableDecoder("cpu")):
            with self.assertRaises(ValueError):
                target.decode(data, "Q8_0", (257, 256), torch.bfloat16)
            with self.assertRaises(ValueError):
                target.decode(data.flatten()[:-1], "Q8_0", (257, 32), torch.bfloat16)
        with self.assertRaises(ValueError):
            decoder.decode_transposed(data[:64], "Q8_0", (64, 32), torch.bfloat16)
        decoder.launch.assert_not_called()
        with patch("torch.cuda.device"), patch("torch.cuda.current_stream"):
            result = decoder.decode(data, "Q8_0", (257, 32), torch.bfloat16)
            self.assertTrue(result.is_contiguous())
            self.assertEqual(decoder.launch.call_args.args[:5], (1, 33, 1, 1, 256))
            result = decoder.decode_transposed(data[:256], "Q8_0", (64, 128), torch.bfloat16)
            self.assertEqual(result.stride(), (1, 64))
            self.assertEqual(decoder.launch.call_args.args[:5], (2, 2, 2, 1, 256))

    @unittest.skipUnless(os.environ.get("Q21_TEST_HIP") == "1", "requires ROCm GPU")
    def test_bit_exact_on_device(self):
        device = torch.device("cuda", torch.cuda.current_device())
        decoder = HipDecoder(device)
        for shape in ((257, 32), (64, 768)):
            data = packed_q8(shape[0] * shape[1] // 32)
            expected = PortableDecoder("cpu").decode(data, "Q8_0", shape, torch.bfloat16)
            args = data.to(device), "Q8_0", shape, torch.bfloat16
            result = decoder.decode(*args)
            self.assertTrue(torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16)))
            if shape[1] == 768:
                result = decoder.decode_transposed(*args)
                self.assertTrue(torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16)))
