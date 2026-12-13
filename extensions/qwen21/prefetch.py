"""Give Windows a sorted read-ahead hint before transferring large CPU weights."""

from contextlib import contextmanager
import ctypes as ct
from threading import Thread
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


def _pages(storage):
    """Read one byte from each 4 KiB page, including a final partial page."""
    import numpy as np
    import torch

    length = (storage.nbytes() + 4095) // 4096
    # Tensor.numpy() makes the backing storage non-resizable. A DLPack view
    # borrows its pages without changing the original storage's attributes.
    tensor = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage, 0, (length,), (4096,))
    view = np.from_dlpack(tensor)
    view.flags.writeable = False
    return view


def _hint_upload(spans, label, owners):
    try:
        start = perf_counter()
        _send(spans)
        # Windows can leave prefetched pages on the standby list. Touch only
        # the CPU storages retained by this scope, without changing their data.
        for span in spans:
            _pages(owners[span]).sum()
        LOG.info(
            "[Q21] %s read-ahead during upload %.1f MiB in %.3fs",
            label,
            sum(n for _, n in spans) / 2**20,
            perf_counter() - start,
        )
    except (OSError, RuntimeError, AttributeError, ValueError, TypeError, MemoryError) as exc:
        LOG.debug("[Q21] Upload read-ahead unavailable: %s", exc)


@contextmanager
def upload_hint(model, enabled, available=None, *, label="Denoiser"):
    """Start before upload when memory allows. Keep mapped pages alive
    until Windows returns, even if the first layer already moved to the GPU.
    """
    worker = _start_hint(model, available, label) if enabled else None
    try:
        yield
    finally:
        if worker is not None:
            worker.join()


def _start_hint(model, available, label):
    # Only the worker owns the storage references after startup. Never retain
    # skipped weights or keep CPU storage alive through the whole sampler.
    try:
        if available is None:
            import psutil

            available = psutil.virtual_memory().available
        owners = {}
        for weight in model.parameters():
            tensor = getattr(weight, "_qdata", weight)
            if tensor.device.type == "cpu":
                storage = tensor.untyped_storage()
                if storage.nbytes() >= 1024**2:
                    owners[(storage.data_ptr(), storage.nbytes())] = storage
        spans = sorted(s for s in owners if s[0])
        total = sum(n for _, n in spans)
        if total and available >= total + (5 << 30):
            task = Thread(target=_hint_upload, args=(spans, label, owners), name="Q21-read-ahead")
            task.start()
            return task
    except (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        ValueError,
        TypeError,
        MemoryError,
    ) as exc:
        LOG.debug("[Q21] Cannot start read-ahead: %s", exc)
    return None
