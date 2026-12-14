"""Read Windows memory counters without starting a GPU runtime."""

import ctypes as ct
import sys

_PATH = r"\GPU Adapter Memory(*)\Dedicated Usage"
_MORE_DATA = 0x800007D2
_FORMAT = 0x0400 | 0x1000 | 0x8000  # PDH_FMT_LARGE | NOSCALE | NOCAP100


class _MemoryStatus(ct.Structure):
    _fields_ = [
        ("length", ct.c_uint32),
        ("load", ct.c_uint32),
        ("total_physical", ct.c_uint64),
        ("available_physical", ct.c_uint64),
        ("total_commit", ct.c_uint64),
        ("available_commit", ct.c_uint64),
        ("total_virtual", ct.c_uint64),
        ("available_virtual", ct.c_uint64),
        ("reserved", ct.c_uint64),
    ]


def headroom():
    """Physical RAM and process commit space, in bytes, or None on failure."""
    if sys.platform != "win32":
        return None
    try:
        read = ct.WinDLL("kernel32.dll", winmode=0x800).GlobalMemoryStatusEx
        read.argtypes = [ct.POINTER(_MemoryStatus)]
        read.restype = ct.c_int
        counters = _MemoryStatus(length=ct.sizeof(_MemoryStatus))
        if read(ct.byref(counters)):
            return counters.available_physical, counters.available_commit
    except (AttributeError, OSError, ValueError, ct.ArgumentError):
        pass
    return None


class _Region(ct.Structure):
    _fields_ = [
        ("base", ct.c_void_p),
        ("allocation", ct.c_void_p),
        ("protection", ct.c_uint32),
        ("partition", ct.c_uint16),
        ("size", ct.c_size_t),
        ("state", ct.c_uint32),
        ("access", ct.c_uint32),
        ("kind", ct.c_uint32),
    ]


def mapped_pages():
    """Return a read-only VirtualQuery predicate for existing CPU allocations."""
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        query = ct.WinDLL("kernel32.dll", winmode=0x800).VirtualQuery
        query.argtypes = [ct.c_void_p, ct.POINTER(_Region), ct.c_size_t]
        query.restype = ct.c_size_t
    except (AttributeError, OSError, ValueError, ct.ArgumentError):
        return None

    # All candidates in this pass are live CPU allocations from the same
    # model. Reuse a mapping interval only until fast_clip starts uploading.
    regions = []

    def mapped(t):
        try:
            if t.device.type != "cpu" or not t.is_contiguous() or t.nbytes <= 0:
                return False
            addr = t.data_ptr()
            if any(start <= addr and addr + t.nbytes <= end for start, end in regions):
                return True
            info = _Region()
            size = ct.sizeof(info)
            ok = bool(
                addr
                and query(addr, ct.byref(info), size) == size
                and info.state == 0x1000  # MEM_COMMIT
                and info.kind == 0x40000  # MEM_MAPPED
                and info.base
                and info.base <= addr < addr + t.nbytes <= info.base + info.size
            )
            if ok:
                regions.append((info.base, info.base + info.size))
            return ok
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError, ct.ArgumentError):
            return False

    return mapped


class _Value(ct.Structure):
    # PDH_FMT_COUNTERVALUE with the LONGLONG member of its union selected.
    _fields_ = [("status", ct.c_uint32), ("large", ct.c_int64)]


class _Item(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("value", _Value)]


def _read(pdh):
    handle, dword = ct.c_void_p, ct.c_uint32
    pdh.PdhOpenQueryW.argtypes = [ct.c_wchar_p, ct.c_size_t, ct.POINTER(handle)]
    pdh.PdhAddEnglishCounterW.argtypes = [handle, ct.c_wchar_p, ct.c_size_t, ct.POINTER(handle)]
    pdh.PdhCollectQueryData.argtypes = [handle]
    pdh.PdhCloseQuery.argtypes = [handle]
    read = pdh.PdhGetFormattedCounterArrayW
    read.argtypes = [handle, dword, ct.POINTER(dword), ct.POINTER(dword), ct.c_void_p]
    read.restype = dword

    query, counter = handle(), handle()
    if pdh.PdhOpenQueryW(None, 0, ct.byref(query)):
        return None
    try:
        if pdh.PdhAddEnglishCounterW(query, _PATH, 0, ct.byref(counter)):
            return None
        if pdh.PdhCollectQueryData(query):
            return None
        size, count = dword(), dword()
        args = counter, _FORMAT, ct.byref(size), ct.byref(count)
        if read(*args, None) != _MORE_DATA or not 0 < size.value <= 1024**2:
            return None
        buffer = ct.create_string_buffer(size.value)
        if read(*args, buffer) or count.value * ct.sizeof(_Item) > len(buffer):
            return None
        items = (_Item * count.value).from_buffer(buffer)
        # PDH_CSTATUS_VALID_DATA and PDH_CSTATUS_NEW_DATA are both usable.
        return max(
            (i.value.large for i in items if i.value.status in (0, 1) and i.value.large >= 0),
            default=None,
        )
    finally:
        pdh.PdhCloseQuery(query)


def dedicated_usage() -> int | None:
    """Largest adapter usage in bytes including this process, or None if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        return _read(ct.WinDLL("pdh.dll", winmode=0x800))  # LOAD_LIBRARY_SEARCH_SYSTEM32
    except (AttributeError, OSError, ValueError, ct.ArgumentError):
        return None
