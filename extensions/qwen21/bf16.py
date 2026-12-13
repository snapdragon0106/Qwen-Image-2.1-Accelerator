"""Read unpatched GGUF BF16 weights directly, without an FP32 staging buffer."""

import math
import sys

import torch


class BF16Decoder:
    def __init__(self, device):
        self.device = torch.device(device)

    def decode(self, data, kind, shape, dtype):
        if (
            sys.byteorder != "little"
            or kind != "BF16"
            or data.device != self.device
            or data.dtype != torch.uint8
            or dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or not data.is_contiguous()
            or data.storage_offset() % 2
            or not shape
            or any(n <= 0 for n in shape)
            or data.numel() != 2 * math.prod(shape)
        ):
            raise ValueError("Unsupported GGUF BF16 storage")
        # Callers use the view only as a read-only weight in inference mode.
        return data.view(-1).view(torch.bfloat16).view(shape).to(dtype)
