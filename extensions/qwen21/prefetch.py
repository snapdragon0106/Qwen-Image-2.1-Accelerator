"""Give Windows a sorted read-ahead hint before transferring large CPU weights."""

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from threading import Thread
import logging
import os
from time import perf_counter

LOG = logging.getLogger("qwen21")
_UPLOAD_BYTES = ContextVar("q21_upload_bytes", default=0)
WEIGHT_SIZES = {
    "qwen-image-2.1-UC-Q4_K_M.gguf": 4604558112,
    "qwen-image-2.1-UC-Q8_0.gguf": 7591557920,
    "qwen-image-2.1-step90000-Q8_0.gguf": 7687183136,
}


def _warm_file(path):
    """Issue a read-only hint against the file cache while CLIP runs."""
    try:
        import mmap
        import numpy as np

        start = perf_counter()
        with (
            open(path, "rb") as handle,
            mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
        ):
            for offset in range(0, len(mapped), 256 << 20):
                size = min(256 << 20, len(mapped) - offset)
                address = np.frombuffer(mapped, dtype=np.uint8, count=1, offset=offset).ctypes.data
                _send([(address, size)])
        LOG.info("[Q21] GGUF file hint during conditioning took %.3fs", perf_counter() - start)
    except (
        ImportError,
        OSError,
        ValueError,
        AttributeError,
        RuntimeError,
        BufferError,
        MemoryError,
    ) as exc:
        LOG.debug("[Q21] GGUF file hint unavailable: %s", exc)


def file_hint_ready(available, size):
    # A second hint may run before the encoder worker faults in its pages.
    # Don't count that still-free memory twice.
    reserved = _UPLOAD_BYTES.get()
    return available >= 10 << 30 and (not reserved or available >= size + reserved + (5 << 30))


@contextmanager
def warm_weight(name):
    worker = None
    if (
        os.name == "nt"
        and isinstance(name, str)
        and name in WEIGHT_SIZES
        and os.getenv("Q21_FILE_HINT", "1") == "1"
        and os.getenv("Q21_READ_AHEAD") != "0"
    ):
        try:
            import folder_paths
            import psutil

            path = folder_paths.get_full_path("unet", name)
            if (
                path
                and not path.startswith("\\\\")
                and os.path.getsize(path) == WEIGHT_SIZES[name]
                and file_hint_ready(psutil.virtual_memory().available, WEIGHT_SIZES[name])
            ):
                task = Thread(target=_warm_file, args=(path,), name="Q21-GGUF-hint")
                task.start()
                worker = task
        except (ImportError, AttributeError, OSError, RuntimeError, MemoryError, ValueError):
            LOG.debug("[Q21] Could not schedule GGUF read-ahead")
    try:
        yield
    finally:
        if worker is not None:
            worker.join()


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


def _send_batches(spans, parallel):
    if not parallel or len(spans) <= 8 or os.getenv("Q21_IO_BATCH", "1") != "1":
        _send(spans)
        return
    from concurrent.futures import ThreadPoolExecutor

    # These are independent read-only hints. Finish all batches before
    # releasing any CPU storage, even when one worker raises.
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="Q21-IO") as pool:
        batches = (spans[i : i + 8] for i in range(0, len(spans), 8))
        list(pool.map(_send, batches))


def _hint_upload(spans, label, owners, parallel=False):
    try:
        start = perf_counter()
        _send_batches(spans, parallel)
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
def upload_hint(model, enabled, available=None, *, label="Denoiser", parallel=False):
    """Start before upload when memory allows. Keep mapped pages alive
    until Windows returns, even if the first layer already moved to the GPU.
    """
    worker, size = _start_hint(model, available, label, parallel) if enabled else (None, 0)
    token = _UPLOAD_BYTES.set(_UPLOAD_BYTES.get() + size)
    try:
        yield worker is not None
    finally:
        _UPLOAD_BYTES.reset(token)
        if worker is not None:
            worker.join()


def _start_hint(model, available, label, parallel=False):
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
            task = Thread(
                target=_hint_upload, args=(spans, label, owners, parallel), name="Q21-read-ahead"
            )
            task.start()
            return task, total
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
    return None, 0
