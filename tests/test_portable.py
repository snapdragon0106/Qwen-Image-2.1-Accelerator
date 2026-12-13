"""Check portable unpacking on CPU, including signed zero and FP16 rounding."""

import importlib.util
import os
from pathlib import Path
import struct
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extensions.qwen21.portable import PortableDecoder


def samples(kind, n):
    rng = torch.Generator().manual_seed(245)
    width = 144 if kind == "Q4_K" else 210
    data = torch.randint(256, (n, width), dtype=torch.uint8, generator=rng)
    columns = slice(0, 4) if kind == "Q4_K" else slice(208, 210)
    scales = data[:, columns].view(torch.float16)
    scales.copy_(torch.rand(scales.shape, generator=rng) / 10)
    scales[0] = -0.0
    scales[1] = 2**-24
    return data


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def scalar(block, kind, i):
    if kind == "Q4_K":
        d, dm = struct.unpack_from("<ee", block)
        group, lane = divmod(i, 32)
        offset = group % 4
        a, b, c = (block[pos + offset] for pos in (4, 8, 12))
        if group < 4:
            scale, minimum = a & 63, b & 63
        else:
            scale, minimum = (a >> 6) * 16 + (c & 15), (b >> 6) * 16 + (c >> 4)
        packed = block[16 + group // 2 * 32 + lane]
        q = (packed >> ((group % 2) * 4)) & 15
        return half(half(half(d * scale) * q) - half(dm * minimum))
    (d,) = struct.unpack_from("<e", block, 208)
    (scale,) = struct.unpack_from("b", block, 192 + i // 16)
    chunk, lane = divmod(i, 128)
    low = (block[64 * chunk + lane % 64] >> (4 * (lane // 64))) & 15
    high = (block[128 + 32 * chunk + lane % 32] >> (2 * (lane // 32))) & 3
    return half(half(d * scale) * (low + high * 16 - 32))


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.decoder = PortableDecoder(torch.device("cpu"))

    def check_decoded(self, data, kind, expected):
        original = data.clone()
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(kind=kind, dtype=dtype):
                actual = self.decoder.decode(data, kind, expected.shape, dtype)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(
                    torch.equal(actual.view(torch.uint8), expected.to(dtype).view(torch.uint8))
                )
                self.assertTrue(torch.equal(data, original))

    def test_reference_values(self):
        for kind in ("Q4_K", "Q6_K"):
            data = samples(kind, 13)
            values = [scalar(bytes(row), kind, i) for row in data.tolist() for i in range(256)]
            self.check_decoded(data, kind, torch.tensor(values, dtype=torch.float16).view(13, 256))

    def test_reject_bad_input(self):
        data = samples("Q4_K", 2)
        for bad, name, shape in (
            (data, "Q5_K", (512,)),
            (data, "Q4_K", (256,)),
            (data.T, "Q4_K", (512,)),
            (data.float(), "Q4_K", (512,)),
            (data.flatten()[:-1], "Q4_K", (512,)),
        ):
            with self.assertRaises(ValueError):
                self.decoder.decode(bad, name, shape, torch.bfloat16)

    @unittest.skipUnless(
        os.environ.get("QWEN_GGUF_DEQUANT"),
        "Set QWEN_GGUF_DEQUANT to ComfyUI-GGUF/dequant.py",
    )
    def test_installed_gguf(self):
        import gguf

        spec = importlib.util.spec_from_file_location("reference", os.environ["QWEN_GGUF_DEQUANT"])
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        for kind in ("Q4_K", "Q6_K"):
            data = samples(kind, 257)
            expected = ref.dequantize(data, gguf.GGMLQuantizationType[kind], (257, 16, 16))
            self.check_decoded(data, kind, expected)


if __name__ == "__main__":
    unittest.main()
