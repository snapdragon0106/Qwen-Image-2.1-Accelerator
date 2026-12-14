"""Strictly scoped BF16 attention and Q8_0 matrix layouts for RDNA 4."""

import ctypes as ct
from functools import lru_cache
import logging
import os

import torch

from .hip import CSTR, P_PTR, PTR, UINT, _bind, _check, _compile, _library
from .prefix import reference_geometry

LOG = logging.getLogger("qwen21")
PROJECTIONS = {(4096, 4096), (12288, 4096), (4096, 12288)}


def _vector_enabled():
    return os.getenv("Q21_VECTOR", "1") == "1"


class Wave:
    def __init__(self, device, *, vector=None):
        self.device = device
        self.vector = _vector_enabled() if vector is None else vector
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            if arch != "gfx1200":
                raise ValueError("Unsupported WMMA architecture")
            self.hip = _library("amdhip64")
            code = _compile(arch, "wave.hip")
            self.module = PTR()
            load = _bind(self.hip, "hipModuleLoadData", P_PTR, PTR)
            _check(load(ct.byref(self.module), code), "hipModuleLoadData")
            lookup = _bind(self.hip, "hipModuleGetFunction", P_PTR, PTR, CSTR)
            self.pack, self.attend, self.tile = PTR(), PTR(), PTR()
            for ptr, name in (
                (self.pack, b"pack_kv"),
                (self.attend, b"attend_vector" if self.vector else b"attend"),
                (self.tile, b"q8_tile"),
            ):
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

    def _run(self, kernel, gx, gy, threads, *args):
        params = [PTR(t.data_ptr()) if isinstance(t, torch.Tensor) else UINT(t) for t in args]
        pointers = (PTR * len(params))(*(ct.addressof(a) for a in params))
        stream = torch.cuda.current_stream(self.device)
        status = self.launch(kernel, gx, gy, 1, threads, 1, 1, 0, stream.cuda_stream, pointers, None)
        _check(status, "hipModuleLaunchKernel")

    def _valid(self, t, dtype, alignment):
        return (
            type(t) is torch.Tensor
            and t.device == self.device
            and t.dtype == dtype
            and not t.is_neg()
            and t.is_contiguous()
            and t.data_ptr() % alignment == 0
        )

    def decode(self, data, shape):
        if not (
            shape in PROJECTIONS
            and self._valid(data, torch.uint8, 2)
            and data.numel() == (shape[0] * shape[1] // 32) * 34
        ):
            raise ValueError("Unsupported Q8_0 projection")
        n, k = shape
        with torch.cuda.device(self.device):
            out = torch.empty((k, n), device=self.device, dtype=torch.bfloat16)
            self._run(self.tile, n // 256, k // 32, 256, data, out)
            return out.t()

    def attention(self, q, k, v, pk, pv, *, square_reference=False):
        if not (
            torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("cuda")
            and reference_geometry(q, k, v, pk, pv, square_reference=square_reference)
            and all(self._valid(t, torch.bfloat16, 16) for t in (q, k, v, pk, pv))
        ):
            raise ValueError("Unsupported WMMA attention input")
        return self._attention(q, k, v, pk, pv, pk.shape[1])

    def text_attention(self, q, k, v):
        # Text-only ComfyUI attention supplies the complete K/V sequence.
        if not (
            torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("cuda")
            and q.shape == (1, 4096, 4096)
            and k.ndim == 3
            and k.shape == v.shape
            and k.shape[0] == 1
            and k.shape[2] == 4096
            and 4096 <= k.shape[1] <= 4608
            and all(self._valid(t, torch.bfloat16, 16) for t in (q, k, v))
        ):
            raise ValueError("Unsupported text attention input")
        return self._attention(q, k, v, k, v, 0)

    def _pack(self, k, v, pk, pv, prefix):
        tokens = prefix + k.shape[1]
        tiles = (tokens + 15) // 16
        keys = k.new_empty((32, tiles, 16, 128))
        values = torch.empty_like(keys)
        self._run(self.pack, 32, tiles, 256, pk, pv, k, v, keys, values, prefix, tokens)
        return keys, values

    def _attention(self, q, k, v, pk, pv, prefix):
        tokens = prefix + k.shape[1]
        with torch.cuda.device(self.device):
            keys, values = self._pack(k, v, pk, pv, prefix)
            out = torch.empty_like(q)
            self._run(self.attend, q.shape[1] // 16, 32, 32, q, keys, values, out, tokens)
            return out.flatten(2)


@lru_cache(maxsize=None)
def _compiled(device, vector):
    return Wave(device, vector=vector)


def load_wave(device):
    if os.getenv("Q21_WAVE", "1") != "1" or getattr(device, "type", None) != "cuda":
        return None
    try:
        vector = _vector_enabled()
        wave = _compiled(device, vector)
        LOG.info("[Q21] WMMA vector softmax %s", "enabled" if vector else "disabled")
        return wave
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        LOG.warning("[Q21] Using Beta 7 operators: %s", exc)
        return None
