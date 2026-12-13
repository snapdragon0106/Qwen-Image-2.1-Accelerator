"""Give Windows a sorted read-ahead hint before transferring large CPU weights."""

import ctypes as ct
import logging
from time import perf_counter

LOG = logging.getLogger("qwen21")


class MemoryRange(ct.Structure):
    _fields_ = [("VirtualAddress", ct.c_void_p), ("NumberOfBytes", ct.c_size_t)]


def ranges(tensors):
    spans = set()
    for weight in tensors:
        tensor = getattr(weight, "_qdata", weight)
        if tensor.device.type != "cpu":
            continue
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if size >= 1024**2 and storage.data_ptr():
            spans.add((storage.data_ptr(), size))
    return sorted(spans)


def _send(spans):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    process = kernel.GetCurrentProcess
    process.argtypes = []
    process.restype = ct.c_void_p
    hint = kernel.PrefetchVirtualMemory
    hint.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(MemoryRange), ct.c_uint32]
    hint.restype = ct.c_int
    entries = (MemoryRange * len(spans))(*(MemoryRange(p, n) for p, n in spans))
    if not hint(process(), len(entries), entries, 0):
        raise ct.WinError(ct.get_last_error())


def request(model, available=None):
    try:
        if available is None:
            import psutil

            available = psutil.virtual_memory().available
        spans = ranges(model.parameters())
        total = sum(n for _, n in spans)
        if not total or available < total + 1024**3:
            LOG.debug("[Q21] Skipping read-ahead (%d free, %d weights)", available, total)
            return
        start = perf_counter()
        _send(spans)
        LOG.info("[Q21] Read-ahead %.1f MiB in %.3fs", total / 2**20, perf_counter() - start)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        LOG.debug("[Q21] Read-ahead unavailable: %s", exc)
