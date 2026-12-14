"""FP32 Qwen3-VL linears on the checked Windows ROCm build."""

import ctypes as ct
from functools import lru_cache

import torch
import torch.nn.functional as F

from .hip import CSTR, P_PTR, PTR, UINT, _bind, _check, _compile, _library
from .wave import Wave

TEXT = {(4096, 4096), (12288, 4096), (4096, 12288), (1024, 4096)}
VISION = {(1152, 1152), (3456, 1152), (4304, 1152), (1152, 4304)}


def _plan(n, k, m=None):
    # Short causal tails need enough independent waves to fill the GPU.
    # The row order only depends on row % 256, never on the group count.
    rows, groups = (16, 2) if (n, k) in {(4096, 12288), (1024, 4096)} else (8, 3)
    if m is not None and (n, k) in TEXT:
        if m <= 128 or (m <= 256 and n <= 4096):
            rows, groups = 8, 1
        elif m <= 384 and n == 12288:
            rows, groups = 16, 2
        elif m >= 1024 and k == 12288:
            rows, groups = 8, 4
    width = 128 * groups
    # pack() zero-fills the final group. multiply() guards the final store.
    return rows, groups, ((n + width - 1) // width) * groups


def supports(x, w):
    return (
        len(w) == 2
        and len(x) in (2, 3)
        and (len(x) == 2 or x[0] == 1)
        and x[-1] == w[1]
        # One 768px or 1024px reference. The native library changes its
        # reduction order at other sizes. ReferenceOps still checks each shape.
        and (
            ((600 <= x[-2] <= 768 or 1024 <= x[-2] <= 1558) and tuple(w) in TEXT)
            or (x[-2] in (2304, 4096, 4128) and tuple(w) in VISION)
        )
    )


def supports_prompt(x, w):
    """Only bias-free prompt linears, separate from a rotated image suffix."""
    if not (len(x) == 3 and x[0] == 1 and tuple(w) in TEXT and x[-1] == w[1] and 16 <= x[1] < 512):
        return False
    # For already narrow outputs, splitting would just duplicate the native call.
    return x[1] > 64 or w[0] > (2048 if x[1] <= 32 else 1024)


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
            self.pack, self.convrot, self.vision_down = PTR(), PTR(), PTR()
            self.prompt4, self.prompt8 = PTR(), PTR()
            _check(lookup(ct.byref(self.prompt4), self.module, b"prompt4"), "hipModuleGetFunction")
            _check(lookup(ct.byref(self.prompt8), self.module, b"prompt8"), "hipModuleGetFunction")
            self.groups = {i: PTR() for i in range(1, 5)}
            for ptr, name in zip(
                (self.pack, self.convrot, self.vision_down, *self.groups.values()),
                (b"pack", b"convrot", b"vision_down", b"single", b"pair", b"triple", b"wide"),
                strict=True,
            ):
                _check(lookup(ct.byref(ptr), self.module, name), "hipModuleGetFunction")
            self.launch = _bind(self.hip, "hipModuleLaunchKernel", PTR, *([UINT] * 7), PTR, P_PTR, P_PTR)

    def _multiply(self, x, w, bias, *, prompt=False):
        m = x.shape[-2]
        n, k = w.shape
        with torch.cuda.device(self.device):
            rows, groups, blocks = _plan(n, k, m)
            if prompt and m > 128:
                # All supported text widths are multiples of 256. Tile whole
                # output channels while preserving the native K traversal.
                rows, groups = (8, 2) if n == 4096 else (4, 1)
                blocks = n // 128
                kernel = self.prompt8 if rows == 8 else self.prompt4
                grid = (m + rows - 1) // rows
            else:
                kernel = self.vision_down if (n, k) == (1152, 4304) else self.groups[groups]
                grid = ((m + rows * 32 - 1) // (rows * 32)) * 32
            packed = x.new_empty((blocks, k, 128))
            out = x.new_empty((*x.shape[:-1], n))
            self._run(self.pack, (k + 31) // 32, blocks * 4, 256, w, packed, n, k)
            self._run(kernel, grid, blocks // groups, 32, x, packed, out, m, n, k)
            if bias is not None:
                out.add_(bias)
            return out


@lru_cache(maxsize=None)
def program(device):
    return EncoderProgram(device)


def restore(q, scale):
    """Restore an existing 256-wide int8 encoder weight without requantizing."""
    if not (
        torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and type(q) is torch.Tensor
        and q.is_cuda
        and q.dtype == torch.int8
        and tuple(q.shape) in TEXT
        and type(scale) is torch.Tensor
        and scale.dtype == torch.float32
        and scale.shape == (q.shape[0], 1)
        and scale.device == q.device
        and all(t.is_contiguous() and not t.is_neg() and t.data_ptr() % 4 == 0 for t in (q, scale))
    ):
        raise ValueError("Unsupported encoder weight")
    try:
        ops = program(q.device)
    except (AttributeError, ImportError, OSError, TypeError) as exc:
        raise RuntimeError("ConvRot kernel unavailable") from exc
    with torch.cuda.device(q.device):
        n, k = q.shape
        out = torch.empty_like(q, dtype=torch.float32)
        ops._run(ops.convrot, k // 512, n, 128, q, scale, out, k)
        return out


def patches(x, weight, bias):
    """Batch the independent Conv3D columns without transposing the reduction order."""
    if not (
        torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and x.is_cuda
        and x.ndim == 5
        and x.shape[0] in (2304, 4096, 4128)
        and x.shape[1:] == (3, 2, 16, 16)
        and weight.shape == (1152, 3, 2, 16, 16)
        and bias.shape == (1152,)
        and all(
            type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.is_contiguous()
            and not t.is_neg()
            and t.device == x.device
            and t.dtype == torch.float32
            and t.data_ptr() % 16 == 0
            for t in (x, weight, bias)
        )
    ):
        raise ValueError("Unsupported vision patches")
    try:
        kernel = program(x.device)
    except (AttributeError, ImportError, OSError, TypeError) as exc:
        raise RuntimeError("Patch projection unavailable") from exc
    # Each 8-channel output group has its own FP32 start offset. Keep the
    # weight on the left and add bias only after the final FMA, as in addmm_.
    out = kernel._multiply(weight.flatten(1), x.flatten(1), None)
    return out.t().contiguous().add_(bias).view(len(x), 1152, 1, 1, 1)


def linear(x, w, bias, *, full_rows=None, prompt=False):
    def valid(t):
        return (
            type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.device == x.device
            and t.dtype == torch.float32
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 16 == 0
        )

    def valid_shape():
        if prompt:
            return full_rows is None and bias is None and supports_prompt(x.shape, w.shape)
        if full_rows is None:
            return supports(x.shape, w.shape)
        # The omitted rows must be whole FP32 rotation periods. A short
        # standalone F.linear has a different reduction order.
        return (
            x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] > 0
            and full_rows - x.shape[1] in (512, 1024)
            and bias is None
            and tuple(w.shape) in TEXT
            and supports((1, full_rows, x.shape[2]), w.shape)
        )

    if not (
        torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and x.is_cuda
        and valid(x)
        and valid(w)
        and valid_shape()
        and (bias is None or (valid(bias) and bias.shape == (w.shape[0],)))
    ):
        raise ValueError("Unsupported encoder projection")
    if prompt and x.shape[1] <= 64:
        # Split output channels only. The native short-row reduction differs
        # from our image kernel. Do not split K or round partial sums.
        width = 2048 if x.shape[1] <= 32 else 1024
        return torch.cat([F.linear(x, part) for part in w.split(width)], dim=-1)
    try:
        kernel = program(x.device)
    except (AttributeError, ImportError, OSError, TypeError) as exc:
        raise RuntimeError("FP32 encoder kernel unavailable") from exc
    return kernel._multiply(x, w, bias, prompt=prompt)
