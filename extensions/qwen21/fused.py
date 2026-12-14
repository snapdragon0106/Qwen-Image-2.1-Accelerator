"""Radeon projections and per-head RMS/RoPE matching the native BF16 path."""

import ctypes as ct
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch

from .hip import CSTR, P_PTR, PTR, UINT, _bind, _check, _compile, _library
from .wave import Wave

OPS_HASH = "e8d8e964305edb03e87fbfd4247e987a8ed8b49ff1d41a91a4266a384fd784b9"


@lru_cache(maxsize=8)
def _known(cls):
    try:
        source = Path(cls.forward_ggml_cast_weights.__code__.co_filename)
        return (
            cls.__qualname__ == "GGMLOps.Linear"
            and sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == OPS_HASH
        )
    except (AttributeError, OSError, TypeError):
        return False


def _unpatched(layer, layouts, x, shape=(12288, 4096)):
    if not (
        _known(type(layer))
        and not layer.training
        and not layer._forward_pre_hooks
        and not layer._forward_hooks
        and "forward" not in vars(layer)
        and "cast_bias_weight" not in vars(layer)
        and getattr(layer.forward_ggml_cast_weights, "func", None) == layouts.linear
        and layer.bias is None
        and layer.dequant_dtype is None
        and not getattr(layer, "weight_function", None)
    ):
        return False
    operand, original = layer.forward_ggml_cast_weights.args
    if (
        operand is not layer
        or getattr(original, "__self__", None) is not layer
        or getattr(original, "__func__", None) is not type(layer).forward_ggml_cast_weights
    ):
        return False
    w = layer.weight
    return (
        type(w).__name__ == "GGMLTensor"
        and w.device == x.device
        and w.dtype == torch.uint8
        and getattr(getattr(w, "tensor_type", None), "name", None) == "Q8_0"
        and not getattr(w, "patches", None)
        and w.is_contiguous()
        and w.data_ptr() % 2 == 0
        and tuple(w.shape) == shape
    )


def eligible(module, layouts, x):
    if (
        layouts.prefix_base is None
        or not layouts.wave_gemm
        or layouts.wave is None
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or os.getenv("Q21_FUSED_FFN", "1") != "1"
        or torch.nn.modules.module._global_forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
    ):
        return False
    try:
        return _unpatched(module.gate_layer, layouts, x) and _unpatched(module.proj, layouts, x)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False


class Operators:
    _run = Wave._run

    def __init__(self, device):
        self.device = device
        self.hip = _library("amdhip64")
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            if arch != "gfx1200":
                raise ValueError("Unsupported paired projection architecture")
            code = _compile(arch, "fused.hip")
            self.module = PTR()
            load = _bind(self.hip, "hipModuleLoadData", P_PTR, PTR)
            _check(load(ct.byref(self.module), code), "hipModuleLoadData")
            lookup = _bind(self.hip, "hipModuleGetFunction", P_PTR, PTR, CSTR)
            self.inputs, self.weights, self.gated, self.small, self.rope = (
                PTR(),
                PTR(),
                PTR(),
                PTR(),
                PTR(),
            )
            self.qkv_weights, self.qkv_mul, self.qkv_small = PTR(), PTR(), PTR()
            for ptr, name in (
                (self.qkv_weights, b"unpack_qkv"),
                (self.qkv_mul, b"project_qkv"),
                (self.qkv_small, b"project_qkv_small"),
                (self.inputs, b"pack_inputs"),
                (self.weights, b"unpack_weights"),
                (self.gated, b"fused_gate"),
                (self.small, b"fused_gate_small"),
                (self.rope, b"rotate_all"),
            ):
                _check(lookup(ct.byref(ptr), self.module, name), "hipModuleGetFunction")
            self.launch = _bind(self.hip, "hipModuleLaunchKernel", PTR, *([UINT] * 7), PTR, P_PTR, P_PTR)

    def product(self, x, first, second, table):
        m = x.shape[1]
        if not (
            m in (2304, 4096, 4128)
            and x.shape == (1, m, 4096)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.data_ptr() % 16 == 0
            and table.numel() == 65536
            and table.dtype == torch.bfloat16
            and table.is_contiguous()
            and table.data_ptr() % 2 == 0
            and all(
                type(t) is torch.Tensor and t.device == self.device and not t.is_neg()
                for t in (x, first, second, table)
            )
            and all(
                t.dtype == torch.uint8
                and t.numel() == 12288 * 128 * 34
                and t.is_contiguous()
                and t.data_ptr() % 2 == 0
                for t in (first, second)
            )
        ):
            raise ValueError("Unsupported fused FFN input")
        with torch.cuda.device(self.device):
            groups = (m + 63) // 64
            acts = x.new_empty((groups, 256, 4, 2, 16, 8))
            packed = x.new_empty((384, 256, 4, 2, 16, 8))
            out = x.new_empty((1, m, 12288))
            self._run(self.inputs, 128, groups, 256, x, acts, m)
            self._run(self.weights, 128, 384, 256, first, second, packed)
            if m == 2304:
                self._run(self.small, 192, groups // 2, 128, acts, packed, table, out, m)
            else:
                self._run(self.gated, 96, groups, 128, acts, packed, table, out, m)
            return out

    def triple(self, x, q, k, v):
        if not (
            x.ndim == 3
            and x.shape[1] in (2304, 4096, 4128)
            and x.shape == (1, x.shape[1], 4096)
            and x.dtype == torch.bfloat16
            and x.data_ptr() % 16 == 0
            and all(
                type(t) is torch.Tensor
                and t.device == self.device
                and not t.is_neg()
                and not t.is_conj()
                and t.is_contiguous()
                for t in (x, q, k, v)
            )
            and all(
                t.dtype == torch.uint8 and t.numel() == 4096 * 128 * 34 and t.data_ptr() % 2 == 0
                for t in (q, k, v)
            )
        ):
            raise ValueError("Unsupported square projection input")
        with torch.cuda.device(self.device):
            m = x.shape[1]
            groups = (m + 63) // 64
            acts = x.new_empty((groups, 256, 4, 2, 16, 8))
            weights = x.new_empty((192, 256, 4, 2, 16, 8))
            out = x.new_empty((3, 1, m, 4096))
            self._run(self.inputs, 128, groups, 256, x, acts, m)
            self._run(self.qkv_weights, 128, 192, 256, q, k, v, weights)
            if m == 2304:
                self._run(self.qkv_small, 96, groups // 2, 128, acts, weights, out, m)
            else:
                self._run(self.qkv_mul, 48, groups, 128, acts, weights, out, m)
            return out.unbind(0)

    def rotate(self, q, k, pe, qs, ks):
        # Resident RMS weights arrive as nn.Parameter on the direct GGUF
        # graph. Accept only ordinary parameters, never a tensor subclass.
        if type(qs) is torch.nn.Parameter:
            qs = qs.detach()
        if type(ks) is torch.nn.Parameter:
            ks = ks.detach()
        if not (
            all(
                type(t) is torch.Tensor
                and t.device == self.device
                and t.is_contiguous()
                and not t.is_neg()
                and not t.is_conj()
                for t in (q, k, qs, ks, pe)
            )
            and all(t.dtype == torch.bfloat16 and t.data_ptr() % 4 == 0 for t in (q, k, qs, ks))
            and pe.dtype == torch.float32
            and pe.data_ptr() % 16 == 0
            and q.ndim == 4
            and 2304 <= q.shape[1] <= 4640
            and q.shape == k.shape == (1, q.shape[1], 32, 128)
            and qs.shape == ks.shape == (128,)
            and pe.shape == (1, q.shape[1], 1, 64, 2, 2)
        ):
            raise ValueError("Unsupported rotary embedding input")
        with torch.cuda.device(self.device):
            left, right = torch.empty_like(q), torch.empty_like(k)
            self._run(self.rope, q.shape[1] * 4, 1, 256, q, k, pe, qs, ks, left, right)
            return left, right


@lru_cache(maxsize=1)
def program(device):
    try:
        return Operators(device)
    except (AttributeError, ImportError, OSError, TypeError) as exc:
        raise RuntimeError("Fused projection unavailable") from exc


def run(module, layouts, x):
    first = module.gate_layer.weight.as_subclass(torch.Tensor)
    second = module.proj.weight.as_subclass(torch.Tensor)
    return program(x.device).product(x, first, second, layouts.blocks.table)


@contextmanager
def tune_rope(module, net, layouts):
    """Intercept only calls made directly by the verified Qwen attention module."""
    if layouts.prefix_base is None or os.getenv("Q21_WAVE_ROPE", "1") != "1":
        yield
        return
    try:
        kitchen = module.comfy.quant_ops.ck
        original = kitchen.rms_rope
        forward = module.Attention.forward.__code__
        supported = (
            original.__module__ == "comfy_kitchen"
            and original.__code__.co_filename == kitchen.__file__
            and forward.co_filename == module.__file__
            and all(type(b.attn) is module.Attention for b in net.transformer_blocks)
        )
        owners = {id(b.attn) for b in net.transformer_blocks}
    except (AttributeError, TypeError):
        supported = False
    if not supported:
        yield
        return

    def rotate(*args, **kwargs):
        if (
            len(args) == 6
            and not kwargs
            and sys._getframe(1).f_code is forward
            and id(sys._getframe(1).f_locals.get("self")) in owners
            and type(args[-1]) is float
            and args[-1] == 1.0e-6
            and type(args[0]) is torch.Tensor
            and args[0].is_cuda
            and args[0].ndim == 4
            and args[0].shape[1] == layouts.image_tokens
            and torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("cuda")
            and not module.comfy.model_management.in_training
        ):
            return layouts.checked_call(
                ("RMS/RoPE", args[0].shape[1]),
                lambda: program(args[0].device).rotate(*args[:-1]),
                lambda: original(*args),
            )
        return original(*args, **kwargs)

    kitchen.rms_rope = rotate
    try:
        yield
    finally:
        if kitchen.rms_rope is rotate:
            kitchen.rms_rope = original


class _Triple:
    """The verified unpatched attention calls to_q, to_k and to_v with the same input."""

    def __init__(self, layouts, net):
        self.layouts = layouts
        self.groups = {
            block.attn.to_q: (block.attn.to_q, block.attn.to_k, block.attn.to_v)
            for block in net.transformer_blocks
        }
        self.pending = None

    def __call__(self, layer, original, x):
        layouts = self.layouts
        data = self.pending
        self.pending = None
        if data is not None:
            source, others, outputs = data
            if source is x and others[0] is layer:
                if len(others) > 1:
                    self.pending = source, others[1:], outputs[1:]
                return outputs[0]
        group = self.groups.get(layer)
        if not group or (
            type(x) is not torch.Tensor
            or layouts.wave is None
            or x.shape != (1, layouts.image_tokens, 4096)
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled("cuda")
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
        ):
            return layouts.separate(layer, original, x)
        key = ("Q8 combined QKV", layouts.image_tokens)
        if key in layouts.disabled:
            return layouts.separate(layer, original, x)
        try:
            valid = all(_unpatched(p, layouts, x, (4096, 4096)) for p in group)
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
            valid = False
        if not valid:
            return layouts.separate(layer, original, x)

        def accelerated():
            weights = [p.weight.as_subclass(torch.Tensor) for p in group]
            return program(x.device).triple(x, *weights)

        def separate():
            return tuple(layouts.separate(p, p.forward_ggml_cast_weights.args[1], x) for p in group)

        q, k, v = layouts.checked_call(key, accelerated, separate)
        self.pending = x, group[1:], (k, v)
        return q


@contextmanager
def tune_projections(module, net, layouts):
    route = None
    if (
        layouts.prefix_base is not None
        and layouts.wave_gemm
        and layouts.image_tokens in (2304, 4096, 4128)
        and layouts.transpose
        and os.getenv("Q21_QKV", "1") == "1"
    ):
        try:
            if module.Attention.forward.__code__.co_filename == module.__file__ and all(
                type(b.attn) is module.Attention
                and "forward" not in vars(b.attn)
                and not b.attn.training
                and b.attn.heads == 32
                for b in net.transformer_blocks
            ):
                route = _Triple(layouts, net)
        except (AttributeError, TypeError):
            pass
    if route is None:
        yield
        return
    try:
        layouts.projections = route
        yield
    finally:
        route.pending = None
        if layouts.projections is route:
            layouts.projections = None
