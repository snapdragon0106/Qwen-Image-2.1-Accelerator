"""Pure PyTorch decoding with reusable device shifts and FP16 intermediates."""

import math

import torch

BLOCK_BYTES = {"Q4_K": 144, "Q6_K": 210}


class PortableDecoder:
    def __init__(self, device):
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
        if tail or not n or math.prod(shape) != n * 256:
            raise ValueError("GGUF block size / output shape mismatch")
        blocks = data.view(n, BLOCK_BYTES[kind])
        result = self._q4(blocks) if kind == "Q4_K" else self._q6(blocks)
        return result.view(shape).to(dtype)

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
