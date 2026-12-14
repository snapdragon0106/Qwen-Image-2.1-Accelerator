"""Checked Radeon operators for Q8_0 sampling."""

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache, partial
import logging
import os

import torch
import torch.nn.functional as F

from .hip import CSTR, P_PTR, PTR, UINT, _bind, _check, _compile, _library
from .prefix import verified_module

LOG = logging.getLogger("qwen21")
GATE_SHAPES = ((1, 4096, 12288), (1, 4128, 12288))


class _Program:
    def __init__(self, device):
        self.device = device
        self.hip = _library("amdhip64")
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            code = _compile(arch, "blocks.hip")
            self.module = PTR()
            load = _bind(self.hip, "hipModuleLoadData", P_PTR, PTR)
            _check(load(ct.byref(self.module), code), "hipModuleLoadData")
            lookup = _bind(self.hip, "hipModuleGetFunction", P_PTR, PTR, CSTR)
            self.combine, self.product = PTR(), PTR()
            for ptr, name in ((self.combine, b"join_tokens"), (self.product, b"silu_product")):
                _check(lookup(ct.byref(ptr), self.module, name), "hipModuleGetFunction")
            self.launch = _bind(
                self.hip,
                "hipModuleLaunchKernel",
                PTR,
                UINT,
                UINT,
                UINT,
                UINT,
                UINT,
                UINT,
                UINT,
                PTR,
                P_PTR,
                P_PTR,
            )


@lru_cache(maxsize=None)
def _program(device):
    return _Program(device)


class Kernels:
    def __init__(self, device):
        self.device = device
        self.program = _program(device)
        # The HIP code can be shared. The table belongs to this sample and stream.
        codes = torch.arange(65536, device=device, dtype=torch.int32).short()
        self.table = F.silu(codes.view(torch.bfloat16))

    def _valid(self, t):
        return (
            type(t) is torch.Tensor
            and t.device == self.device
            and t.dtype is torch.bfloat16
            and not t.is_neg()
            and t.is_contiguous()
            and t.data_ptr() % 8 == 0
        )

    def _run(self, kernel, result, *args):
        # The two supported geometries always cover whole 256-thread groups.
        params = [PTR(t.data_ptr()) if isinstance(t, torch.Tensor) else UINT(t) for t in args]
        pointers = (PTR * len(params))(*(ct.addressof(a) for a in params))
        stream = torch.cuda.current_stream(self.device)
        status = self.program.launch(
            kernel, result.numel() // 1024, 1, 1, 256, 1, 1, 0, stream.cuda_stream, pointers, None
        )
        _check(status, "hipModuleLaunchKernel")
        return result

    def join(self, prefix, current):
        if not (
            self._valid(prefix)
            and self._valid(current)
            and current.shape == (1, 4128, 32, 128)
            and prefix.ndim == 4
            and prefix.shape[0] == 1
            and prefix.shape[2:] == (32, 128)
            and 4128 <= prefix.shape[1] <= 4640
        ):
            raise ValueError("Unsupported K/V layout")
        count = prefix.shape[1]
        with torch.cuda.device(self.device):
            result = current.new_empty((1, 32, count + 4128, 128))
            return self._run(self.program.combine, result, prefix, current, result, count)

    def gate(self, gate, up):
        if not (self._valid(gate) and self._valid(up) and gate.shape == up.shape in GATE_SHAPES):
            raise ValueError("Unsupported SwiGLU layout")
        with torch.cuda.device(self.device):
            result = torch.empty_like(gate)
            return self._run(self.program.product, result, gate, up, self.table, result)


def _forward(layouts, module, original, x):
    if not (
        type(x) is torch.Tensor
        and x.shape == (1, layouts.image_tokens, 4096)
        and x.is_cuda
        and x.dtype is torch.bfloat16
        and torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
    ):
        return original(x)
    return module.out(_product(layouts, module.gate_layer(x), module.proj(x)))


def _product(layouts, gate, up):
    return layouts.checked_call(
        ("SwiGLU", *gate.shape),
        lambda: layouts.blocks.gate(gate, up),
        lambda: F.silu(gate) * up,
    )


@contextmanager
def attach(layouts, modules, kernels):
    installed = []
    layouts.blocks = kernels
    try:
        for module in modules:
            forward = partial(_forward, layouts, module, module.forward)
            module.forward = forward
            installed.append((module, forward))
        yield
    finally:
        for module, forward in installed:
            if vars(module).get("forward") is forward:
                del module.forward
        layouts.blocks = None


@contextmanager
def tune_blocks(model, layouts, enabled):
    if not enabled or not layouts or os.getenv("Q21_BLOCKS", "1") != "1":
        yield
        return
    q = verified_module()
    try:
        net = model.model.diffusion_model
        if q is None or type(net) is not q.QwenImage21Transformer2DModel:
            kernels = None
        else:
            modules = [block.img_mlp for block in net.transformer_blocks]
            if not all(
                type(m) is q.SwiGLUFeedForward
                and not m.fused
                and "forward" not in vars(m)
                and m.forward.__code__.co_filename == q.__file__
                for m in modules
            ):
                modules = []
            kernels = Kernels(model.load_device)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        LOG.warning("[Q21] Using native block operations: %s", exc)
        kernels = None
    if kernels is None:
        yield
    else:
        from .wave import load_wave

        with attach(layouts, modules, kernels):
            layouts.wave = load_wave(model.load_device)
            try:
                yield
            finally:
                layouts.wave = None
