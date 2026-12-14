"""HIPRTC bridge. No system compiler, PyTorch extension build or GPU copy."""

from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
import logging
from threading import Lock, Thread
from ctypes.util import find_library
from importlib.util import find_spec
import math
import os
from pathlib import Path

import torch

from .portable import BLOCK_BYTES, BLOCK_VALUES

PTR = ct.c_void_p
CSTR = ct.c_char_p
P_PTR = ct.POINTER(PTR)
UINT = ct.c_uint


def _library(name):
    # PyTorch wheels on Windows ship a private ROCm SDK. Do not search
    # the working directory for DLLs.
    spec = find_spec("_rocm_sdk_core")
    if spec and spec.origin:
        root = Path(spec.origin).parent
        if os.name == "nt":
            pattern = "hiprtc[0-9]*.dll" if name == "hiprtc" else "amdhip64*.dll"
            paths = sorted((root / "bin").glob(pattern))
        else:
            paths = sorted((root / "lib").glob(f"lib{name}.so*"))
        if paths:
            return ct.CDLL(str(paths[0]))
    if os.name != "nt":
        return ct.CDLL(find_library(name) or f"lib{name}.so")
    raise OSError(f"{name} is unavailable in the ROCm SDK")


def _bind(lib, name, *argtypes):
    fn = getattr(lib, name)
    fn.argtypes = list(argtypes)
    fn.restype = ct.c_int
    return fn


def _check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed ({status})")


_PROMPT_KERNELS = ("encoder_gemm.hip", "wave.hip", "blocks.hip", "fused.hip", "dequant.hip")
_RTC_LOCK = Lock()


def _compile(arch, filename="dequant.hip"):
    # Key by the actual bytes passed to HIPRTC. No binaries are read from disk.
    source = Path(__file__).with_name(filename).read_bytes()
    if arch == "gfx1200" and filename in _PROMPT_KERNELS and os.name == "nt":
        with _RTC_LOCK:
            return _cached(arch, filename, source)
    return _build(arch, filename, source)


@lru_cache(maxsize=len(_PROMPT_KERNELS))
def _cached(arch, filename, source):
    return _build(arch, filename, source)


def _prepare():
    # CPU compiler only. hipModuleLoadData and all device validation still
    # run on the ComfyUI thread, using the same launch path as a cold start.
    for name in _PROMPT_KERNELS:
        try:
            _compile("gfx1200", name)
        except (ImportError, AttributeError, ValueError, RuntimeError, OSError, MemoryError):
            logging.getLogger("qwen21").debug("Compiler preparation unavailable for %s", name)
            return


@contextmanager
def prepare(enabled):
    """Overlap cold compilation with input processing. Join even on cancellation."""
    job = None
    if (
        enabled
        and os.name == "nt"
        and torch.__version__ == "2.9.1+rocm7.2.1"
        and os.getenv("Q21_PREPARE_HIP", "1") == "1"
        and _cached.cache_info().currsize < len(_PROMPT_KERNELS)
    ):
        try:
            thread = Thread(target=_prepare, name="Q21-HIPRTC")
            thread.start()
            job = thread
        except (RuntimeError, MemoryError, OSError):
            logging.getLogger("qwen21").debug("Cannot start compiler preparation")
    try:
        yield
    finally:
        if job is not None:
            job.join()


def _build(arch, filename, source):
    rtc = _library("hiprtc")
    create = _bind(rtc, "hiprtcCreateProgram", P_PTR, CSTR, CSTR, ct.c_int, PTR, PTR)
    destroy = _bind(rtc, "hiprtcDestroyProgram", P_PTR)
    compile_program = _bind(rtc, "hiprtcCompileProgram", PTR, ct.c_int, ct.POINTER(CSTR))
    prog = PTR()
    _check(
        create(ct.byref(prog), source, filename.encode("ascii"), 0, None, None), "hiprtcCreateProgram"
    )
    try:
        flags = (CSTR * 2)(f"--gpu-architecture={arch}".encode("ascii"), b"-ffp-contract=off")
        status = compile_program(prog, len(flags), flags)
        kind = "ProgramLog" if status else "Code"
        size_fn = _bind(rtc, "hiprtcGet" + kind + "Size", PTR, ct.POINTER(ct.c_size_t))
        read = _bind(rtc, "hiprtcGet" + kind, PTR, PTR)
        size = ct.c_size_t()
        _check(size_fn(prog, ct.byref(size)), "hiprtcGet" + kind + "Size")
        buf = ct.create_string_buffer(size.value)
        _check(read(prog, buf), "hiprtcGet" + kind)
        if status:
            raise RuntimeError(buf.value.decode(errors="replace") or f"HIPRTC error {status}")
        return buf
    finally:
        destroy(ct.byref(prog))


class HipDecoder:
    def __init__(self, device):
        if not torch.version.hip or device.type != "cuda":
            raise RuntimeError("PyTorch ROCm required")
        self.device = device
        self.hip = _library("amdhip64")
        with torch.cuda.device(device):
            props = torch.cuda.get_device_properties(device)
            code = _compile(props.gcnArchName.split(":")[0])
            self.module = PTR()
            load = _bind(self.hip, "hipModuleLoadData", P_PTR, PTR)
            _check(load(ct.byref(self.module), code), "hipModuleLoadData")
            lookup = _bind(self.hip, "hipModuleGetFunction", P_PTR, PTR, CSTR)
            self.kernels = {}
            self.transposed_kernels = {}
            for kind, name in (("Q4_K", b"unpack4"), ("Q6_K", b"unpack6"), ("Q8_0", b"unpack8")):
                for kernels, suffix in ((self.kernels, b""), (self.transposed_kernels, b"_transposed")):
                    kernel = PTR()
                    _check(lookup(ct.byref(kernel), self.module, name + suffix), "hipModuleGetFunction")
                    kernels[kind] = kernel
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

    def decode(self, data, kind, shape, dtype):
        return self._decode(data, kind, shape, dtype, transposed=False)

    def decode_transposed(self, data, kind, shape, dtype):
        """Keep the logical weight shape but make weight.T contiguous for GEMM."""
        return self._decode(data, kind, shape, dtype, transposed=True)

    def _decode(self, data, kind, shape, dtype, transposed):
        if (
            data.device != self.device
            or dtype != torch.bfloat16
            or kind not in BLOCK_BYTES
            or not data.is_contiguous()
            or data.dtype != torch.uint8
        ):
            raise ValueError("Unsupported decoder input")
        blocks, tail = divmod(data.numel(), BLOCK_BYTES[kind])
        if tail or not 0 < blocks < 2**24 or math.prod(shape) != blocks * BLOCK_VALUES[kind]:
            raise ValueError("GGUF block size / output shape mismatch")
        if transposed:
            width = max(64, BLOCK_VALUES[kind])
            if len(shape) != 2 or min(shape) <= 0 or shape[0] % 32 or shape[1] % width:
                raise ValueError(f"Expected complete 32-row tiles and {width}-column groups")
            kernel = self.transposed_kernels[kind]
            grid_x, grid_y = shape[1] // 64, shape[0] // 32
        else:
            kernel = self.kernels[kind]
            grid_x, grid_y = (blocks + 7) // 8 if kind == "Q8_0" else blocks, 1
        with torch.cuda.device(self.device):
            out = torch.empty(shape[::-1] if transposed else shape, device=self.device, dtype=dtype)
            src, dst = PTR(data.data_ptr()), PTR(out.data_ptr())
            if kind == "Q8_0" and not transposed:
                count = UINT(blocks)
                args = (PTR * 3)(ct.addressof(src), ct.addressof(dst), ct.addressof(count))
            else:
                args = (PTR * 2)(ct.addressof(src), ct.addressof(dst))
            stream = torch.cuda.current_stream(self.device)
            _check(
                self.launch(kernel, grid_x, grid_y, 1, 256, 1, 1, 0, stream.cuda_stream, args, None),
                "hipModuleLaunchKernel",
            )
            return out.t() if transposed else out
