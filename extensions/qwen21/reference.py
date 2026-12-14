"""Exact FP32 schedules scoped to one validated Qwen3-VL encode on gfx1200."""

from contextlib import contextmanager
import logging
import os

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from . import encoder_gemm
from .layout import Layouts
from .vision_cache import cached_vision

LOG = logging.getLogger("qwen21")
LINEARS = {(4096, 4096), (12288, 4096), (4096, 12288)}


def project(x, weight, bias):
    # Each input is already a single patch. Keep the native one-column
    # addmm reduction (including its bias) but initialize all columns at once.
    count = x.shape[0]
    w = weight.flatten(1)
    y = bias.expand(count, -1).clone()
    for dst, src in zip(y.unsqueeze(-1).unbind(), x.flatten(1).unsqueeze(-1).unbind()):
        dst.addmm_(w, src)
    return y.view(count, -1, 1, 1, 1)


def guarded_project(x, weight, bias, original):
    out = None
    if os.getenv("Q21_PATCH_GEMM", "1") == "1" and os.getenv("Q21_ENCODER_GEMM", "1") == "1":
        try:
            out = encoder_gemm.patches(x, weight, bias)
        except (RuntimeError, ValueError):
            LOG.debug("[Q21] Using individual patch projections")
    try:
        batched = out is not None
        if not batched:
            out = project(x, weight, bias)
        indices = torch.arange(8, device=x.device) * (len(x) - 1) // 7
        sample = original(x.index_select(0, indices))
        if torch.equal(
            out.index_select(0, indices).view(torch.uint8), sample.contiguous().view(torch.uint8)
        ):
            LOG.info(
                "[Q21] Verified reference patch projection, %d patches, batched=%s", len(x), batched
            )
            return out
        LOG.warning("[Q21] Reference patch mismatch, using original")
    except (RuntimeError, ValueError) as err:
        LOG.warning("[Q21] Reference patch unavailable: %s", err)
    return original(x)


def tiled(x, weight):
    # Split independent output channels, never the contraction dimension.
    # On gfx1200, a 512-wide GEMM changes FP32 rounding at 576 and 705–768
    # combined vision/text rows. Keep the per-shape byte check for every path.
    rows = x.shape[1]
    # Larger references (1070–1558 rows) need 512 again. A width of
    # 128 or 256 produced different low bits on all tested shapes there.
    width = 1024 if rows == 576 else 128 if 705 <= rows <= 768 else 512
    return torch.cat([F.linear(x, block) for block in weight.split(width)], dim=-1)


def _fp32(t):
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.device.type == "cuda"
        and t.dtype == torch.float32
        and t.is_contiguous()
    )


class ReferenceOps(TorchFunctionMode):
    """Thread-local dispatch after ComfyUI has cast/dequantized the weights."""

    def __init__(self, *, prompt=False):
        self.layouts = Layouts()
        self.prompt = prompt
        self.accelerate = os.getenv("Q21_ENCODER_GEMM", "1") == "1"
        self.convrot = None
        if self.accelerate and os.getenv("Q21_CONVROT", "1") == "1":
            self.convrot = getattr(torch.ops.comfy_kitchen, "dequantize_int8_convrot_weight_dtype", None)
        self.suffix = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            self.convrot is not None
            and func is self.convrot
            and not kwargs
            and len(args) == 4
            and type(args[2]) is int
            and type(args[3]) is int
            and args[2:] == (256, 0)
            and type(args[0]) is torch.Tensor
            and tuple(args[0].shape) in encoder_gemm.TEXT
        ):
            return self.layouts.checked_call(
                ("ConvRot FP32", *args[0].shape),
                lambda: encoder_gemm.restore(*args[:2]),
                lambda: func(*args),
            )
        if self.prompt:
            if (
                self.accelerate
                and func is F.linear
                and not kwargs
                and (len(args) == 2 or (len(args) == 3 and args[2] is None))
                and _fp32(args[0])
                and _fp32(args[1])
                and encoder_gemm.supports_prompt(args[0].shape, args[1].shape)
            ):
                x, weight = args[:2]
                return self.layouts.checked_call(
                    ("Prompt FP32", x.shape[1], *weight.shape),
                    lambda: encoder_gemm.linear(x, weight, None, prompt=True),
                    lambda: func(*args),
                )
            return func(*args, **kwargs)
        if func is F.conv3d and len(args) == 7 and not kwargs:
            x, weight, bias, stride, padding, dilation, groups = args
            if (
                stride == (2, 16, 16)
                and padding == (0, 0, 0)
                and dilation == (1, 1, 1)
                and groups == 1
                and all(_fp32(t) for t in (x, weight, bias))
                and x.shape[1:] == (3, 2, 16, 16)
                # A 1024 target rounded to 768 x 1376 has 48 x 86 patches.
                and 8 <= x.shape[0] <= 4128
                and weight.shape == (1152, 3, 2, 16, 16)
                and bias.shape == (1152,)
                and not torch.backends.cudnn.enabled
            ):
                return guarded_project(x, weight, bias, lambda z: func(z, *args[1:]))
        elif func is F.linear and len(args) in (2, 3) and not kwargs:
            x, weight = args[:2]
            if self.suffix is not None:
                return self.suffix(x, weight, args[2] if len(args) == 3 else None)
            if (
                self.accelerate
                and _fp32(x)
                and _fp32(weight)
                and encoder_gemm.supports(x.shape, weight.shape)
            ):
                bias = args[2] if len(args) == 3 else None
                return self.layouts.checked_call(
                    ("FP32", *x.shape, weight.shape[0], bias is not None),
                    lambda: encoder_gemm.linear(x, weight, bias),
                    lambda: self.previous(x, weight, bias),
                )
            return self.previous(x, weight, args[2] if len(args) == 3 else None)
        return func(*args, **kwargs)

    def previous(self, x, weight, bias):
        if (
            bias is None
            and _fp32(x)
            and _fp32(weight)
            and x.ndim == 3
            and x.shape[0] == 1
            and (576 <= x.shape[1] <= 768 or 1070 <= x.shape[1] <= 1558)
            and tuple(weight.shape) in LINEARS
            and x.shape[-1] == weight.shape[1]
        ):
            key = ("reference", x.shape[1], *weight.shape)
            return self.layouts.checked_call(
                key, lambda: tiled(x, weight), lambda: F.linear(x, weight, bias)
            )
        return F.linear(x, weight, bias)


@contextmanager
def prompt_ops():
    """The caller has checked the UC Q8_0 graph and the gfx1200 CLIP path."""
    if (
        os.getenv("Q21_PROMPT_GEMM", "1") != "1"
        or os.getenv("Q21_ENCODER_GEMM", "1") != "1"
        or torch.__version__ != "2.9.1+rocm7.2.1"
        or not torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
    ):
        yield
        return
    with ReferenceOps(prompt=True) as ops:
        yield ops


@contextmanager
def reference_ops(clip, tokens):
    """Caller already checked the model, device, source hashes and graph in fast_clip."""
    if (
        os.getenv("Q21_REFERENCE") == "0"
        or torch.__version__ != "2.9.1+rocm7.2.1"
        or not torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
    ):
        yield
        return
    ops = ReferenceOps()
    with cached_vision(clip, tokens), ops:
        yield ops
