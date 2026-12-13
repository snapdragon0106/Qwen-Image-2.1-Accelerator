"""Pure PyTorch decoding with reusable device shifts and FP16 intermediates."""

import math

import torch

BLOCK_BYTES = {"Q4_K": 144, "Q6_K": 210, "Q8_0": 34}
BLOCK_VALUES = {"Q4_K": 256, "Q6_K": 256, "Q8_0": 32}


class PortableDecoder:
    def __init__(self, device, block_limit=32768):
        if block_limit < 1:
            raise ValueError("block_limit must be positive")
        self.block_limit = block_limit
        shifts = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.uint8)
        self.device = shifts.device
        self.pairs = shifts.view(1, 1, 4, 1)
        self.nibbles = self.pairs[:, :, ::2, :]

    def decode(self, data, kind, shape, dtype):
        if (
            data.device != self.device
            or data.dtype != torch.uint8
            or kind not in BLOCK_BYTES
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not data.is_contiguous()
            or data.storage_offset() % 2
        ):
            raise ValueError("Unsupported decoder input")
        n, tail = divmod(data.numel(), BLOCK_BYTES[kind])
        width = BLOCK_VALUES[kind]
        if tail or not n or math.prod(shape) != n * width:
            raise ValueError("GGUF block size / output shape mismatch")
        blocks = data.view(n, BLOCK_BYTES[kind])
        if kind == "Q8_0":
            unpack = self._q8
        else:
            unpack = self._q4 if kind == "Q4_K" else self._q6
        if n <= self.block_limit:
            return unpack(blocks).view(shape).to(dtype)
        # Independent super-blocks. Limit temporary GPU allocations to one
        # tile, even when a whole projection must be materialized in FP32.
        result = torch.empty((n, width), dtype=dtype, device=data.device)
        for start in range(0, n, self.block_limit):
            tile = slice(start, start + self.block_limit)
            result[tile].copy_(unpack(blocks[tile]).view(-1, width))
        return result.view(shape)

    def _q4(self, blocks):
        n = blocks.shape[0]
        # Unpack the scale and minimum fields in parallel. For groups 4..7,
        # two bits come from groups 0..3 and four from the final shared bytes.
        fields = blocks[:, 4:12].view(n, 2, 4)
        tails = blocks[:, None, 12:16] >> self.nibbles[0]
        tails.bitwise_and_(15).bitwise_or_((fields >> 6) << 4)
        factors = torch.cat((fields & 63, tails), dim=2)
        bases = blocks[:, :4].view(torch.float16).unsqueeze(-1)
        scale, minimum = (bases * factors).unbind(1)
        packed = blocks[:, 16:].view(n, 4, 1, 32)
        q = (packed >> self.nibbles).bitwise_and_(15).view(n, 8, 32)
        # Keep subtraction as a separate operation after the rounded FP16 product.
        return (scale.unsqueeze(-1) * q).sub_(minimum.unsqueeze(-1))

    def _q6(self, blocks):
        n = blocks.shape[0]
        base = blocks[:, 208:].view(torch.float16)
        scales = blocks[:, 192:208].view(torch.int8)
        low = blocks[:, :128].view(n, 2, 1, 64) >> self.nibbles
        high = blocks[:, 128:192].view(n, 2, 1, 32) >> self.pairs
        high.bitwise_and_(3).bitwise_left_shift_(4)
        q = low.view(n, 2, 4, 32).bitwise_and_(15).bitwise_or_(high)
        signed = q.view(torch.int8).sub_(32).view(n, 16, 16)
        return (base * scales).unsqueeze(-1) * signed

    def _q8(self, blocks):
        scale = blocks[:, :2].view(torch.float16)
        return scale * blocks[:, 2:].view(torch.int8)
