"""Exercise packed weight decoding on the selected hardware without model files."""

import torch

from .bf16 import BF16Decoder
from .portable import BLOCK_BYTES, BLOCK_VALUES, PortableDecoder


@torch.inference_mode()
def probe(runtime, backend):
    kind = "cuda" if runtime == "rocm" else runtime
    device = torch.device(kind)
    if kind != "cpu":
        api = getattr(torch, kind)
        device = torch.device(kind, api.current_device())
        print(f"[Q21] {device}: {api.get_device_name(device)}")
    if runtime == "rocm" and backend != "portable":
        from .hip import HipDecoder

        decoder = HipDecoder(device)
    else:
        decoder = PortableDecoder(device, block_limit=64)
    reference = PortableDecoder("cpu")
    rng = torch.Generator().manual_seed(1234)
    for fmt, width in BLOCK_BYTES.items():
        data = torch.randint(256, (257, width), generator=rng, dtype=torch.uint8)
        columns = {"Q4_K": slice(0, 4), "Q6_K": slice(208, 210), "Q8_0": slice(0, 2)}[fmt]
        scales = data[:, columns].view(torch.float16)
        scales.copy_(torch.rand(scales.shape, generator=rng) * 0.05)
        scales[0] = -0.0
        scales[1] = 2**-24
        shape = (257, BLOCK_VALUES[fmt])
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            impl = (
                decoder
                if dtype == torch.bfloat16 or isinstance(decoder, PortableDecoder)
                else PortableDecoder(device, block_limit=64)
            )
            expected = reference.decode(data, fmt, shape, dtype)
            actual = impl.decode(data.to(device), fmt, shape, dtype).cpu()
            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                raise RuntimeError(f"Decoder mismatch: {fmt} {dtype} on {device}")
            print(f"[Q21] {type(impl).__name__} {fmt} {dtype}: exact")

    weights = torch.randn((257, 32), generator=rng).bfloat16()
    weights[0, :2] = torch.tensor([-0.0, 2**-24], dtype=torch.bfloat16)
    data = weights.view(torch.uint8).to(device)
    impl = BF16Decoder(data.device)
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        actual = impl.decode(data, "BF16", weights.shape, dtype).cpu()
        if not torch.equal(actual.view(torch.uint8), weights.to(dtype).view(torch.uint8)):
            raise RuntimeError(f"Decoder mismatch: BF16 {dtype} on {device}")
        print(f"[Q21] BF16Decoder BF16 {dtype}: exact")
