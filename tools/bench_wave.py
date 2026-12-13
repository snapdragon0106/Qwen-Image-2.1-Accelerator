"""Optional synthetic gfx1200 benchmarks. No ComfyUI, model or image files needed."""

import ctypes as ct
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extensions.qwen21 import hip, layout
from extensions.qwen21.blocks import Kernels
from extensions.qwen21.wave import Wave


def compare(label, baseline, candidate, repeats=8):
    left, right = baseline(), candidate()
    if (
        left.dtype != torch.bfloat16
        or right.dtype != left.dtype
        or left.shape != right.shape
        or not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    ):
        raise ValueError(f"{label}: output mismatch")
    del left, right
    times = [[], []]
    calls = (baseline, candidate)
    for cycle in range(repeats):
        for i in (0, 1) if cycle % 2 == 0 else (1, 0):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(4):
                calls[i]()
            torch.cuda.synchronize()
            times[i].append((time.perf_counter() - start) * 250)
    a, b = map(statistics.median, times)
    print(f"{label}: exact BF16, baseline {a:.3f} ms, candidate {b:.3f} ms", flush=True)


def tail_probe(program, device):
    """Time the last 32 rows alone, then include the first 4096 rows."""
    code = hip._compile("gfx1200", "gemm_probe.hip")
    module, fn = hip.PTR(), hip.PTR()
    load = hip._bind(program.hip, "hipModuleLoadData", hip.P_PTR, hip.PTR)
    hip._check(load(ct.byref(module), code), "hipModuleLoadData")
    lookup = hip._bind(program.hip, "hipModuleGetFunction", hip.P_PTR, hip.PTR, hip.CSTR)
    hip._check(lookup(ct.byref(fn), module, b"tail32"), "hipModuleGetFunction")
    x = torch.randn(4128, 4096, device=device, dtype=torch.bfloat16)
    w = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    wt = w.t().contiguous()
    out = torch.empty_like(x)

    def tail():
        program._run(fn, 64, 1, 128, x[4096:], w, out[4096:])
        return out[4096:]

    def hybrid():
        torch.mm(x[:4096], wt, out=out[:4096])
        tail()
        return out

    # Assume both weight orders are already available, favoring the hybrid.
    compare("32-row projection only", lambda: torch.mm(x[4096:], wt), tail)
    compare("full projection vs hybrid (two weight layouts)", lambda: torch.mm(x, wt), hybrid)


@torch.inference_mode()
def main():
    device = torch.device("cuda", torch.cuda.current_device())
    if not layout.supported(device):
        raise SystemExit("Requires the supported Windows gfx1200 PyTorch ROCm environment")
    torch.manual_seed(801)
    wave = Wave(device)
    tail_probe(wave, device)
    decoder = hip.HipDecoder(device)
    for shape in ((4096, 4096), (12288, 4096), (4096, 12288)):
        n, k = shape
        data = torch.randint(0, 256, (n * k // 32, 34), dtype=torch.uint8, device=device)
        data[:, :2] = torch.randn((data.shape[0], 1), dtype=torch.float16, device=device).view(
            torch.uint8
        )
        x = torch.randn(1, 4128, k, device=device, dtype=torch.bfloat16)
        unpack = decoder.decode_transposed if n == k else decoder.decode
        compare(
            f"Q8_0 decode and GEMM {n}x{k}",
            lambda: F.linear(x, unpack(data, "Q8_0", shape, torch.bfloat16)),
            lambda: F.linear(x, wave.decode(data, shape)),
        )
    blocks = Kernels(device)

    def rand(rows):
        return torch.randn(1, rows, 32, 128, device=device, dtype=torch.bfloat16)

    query, key, value = rand(4128), rand(4128), rand(4128)
    for rows in (4368, 4245, 4303):
        pk, pv = rand(rows), rand(rows)

        def previous():
            return (
                F.scaled_dot_product_attention(
                    query.transpose(1, 2), blocks.join(pk, key), blocks.join(pv, value)
                )
                .transpose(1, 2)
                .flatten(2)
            )

        compare(
            f"attention including packing {rows}",
            previous,
            lambda: wave.attention(query, key, value, pk, pv),
        )


if __name__ == "__main__":
    main()
