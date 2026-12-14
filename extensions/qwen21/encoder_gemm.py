"""FP32 Qwen3-VL linears on the checked Windows ROCm build."""

import ctypes as ct
from functools import lru_cache

import torch

from .hip import CSTR, P_PTR, PTR, UINT, _bind, _check, _compile, _library
from .wave import Wave

TEXT = {(4096, 4096), (12288, 4096), (4096, 12288), (1024, 4096)}
VISION = {(1152, 1152), (3456, 1152), (4304, 1152), (1152, 4304)}


def supports(x, w):
    return (
        len(w) == 2
        and len(x) in (2, 3)
        and (len(x) == 2 or x[0] == 1)
        and x[-1] == w[1]
        # Empty negative prompts with a single portrait can fall below 1070.
        # ReferenceOps compares these shorter sequences with native F.linear.
        and (
            (1024 <= x[-2] <= 1558 and tuple(w) in TEXT)
            or (x[-2] in (4096, 4128) and tuple(w) in VISION)
        )
    )


class EncoderProgram:
    _run = Wave._run

    def __init__(self, device):
        self.device = device
        with torch.cuda.device(device):
            if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1200":
                raise ValueError("Unsupported encoder device")
            self.hip = _library("amdhip64")
            code = _compile("gfx1200", "encoder_gemm.hip")
            self.module = PTR()
            load = _bind(self.hip, "hipModuleLoadData", P_PTR, PTR)
            _check(load(ct.byref(self.module), code), "hipModuleLoadData")
            lookup = _bind(self.hip, "hipModuleGetFunction", P_PTR, PTR, CSTR)
            self.pack, self.narrow, self.wide = PTR(), PTR(), PTR()
            for ptr, name in ((self.pack, b"pack"), (self.narrow, b"narrow"), (self.wide, b"wide")):
                _check(lookup(ct.byref(ptr), self.module, name), "hipModuleGetFunction")
            self.launch = _bind(self.hip, "hipModuleLaunchKernel", PTR, *([UINT] * 7), PTR, P_PTR, P_PTR)

    def _multiply(self, x, w, bias):
        m = x.shape[-2]
        n, k = w.shape
        with torch.cuda.device(self.device):
            blocks = (n + 127) // 128
            packed = x.new_empty((blocks, k, 128))
            out = x.new_empty((*x.shape[:-1], n))
            self._run(self.pack, (k + 31) // 32, blocks * 4, 256, w, packed, n, k)
            # Both variants cover groups of 8 rows at offsets of 256.
            if k == 12288 or n == 4304:
                kernel, rows, groups = self.wide, 16, 2
            else:
                kernel, rows, groups = self.narrow, 24, 1
            grid = ((m + rows * 32 - 1) // (rows * 32)) * 32
            self._run(kernel, grid, blocks // groups, 32, x, packed, out, m, n, k)
            if bias is not None:
                out.add_(bias)
            return out


@lru_cache(maxsize=None)
def program(device):
    return EncoderProgram(device)


def linear(x, w, bias):
    def valid(t):
        return (
            type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.device == x.device
            and t.dtype == torch.float32
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 16 == 0
        )

    if not (
        torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and x.is_cuda
        and valid(x)
        and valid(w)
        and supports(x.shape, w.shape)
        and (bias is None or (valid(bias) and bias.shape == (w.shape[0],)))
    ):
        raise ValueError("Unsupported encoder projection")
    try:
        kernel = program(x.device)
    except (AttributeError, ImportError, OSError, TypeError) as exc:
        raise RuntimeError("FP32 encoder kernel unavailable") from exc
    return kernel._multiply(x, w, bias)
