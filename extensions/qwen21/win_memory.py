"""Read Windows adapter-wide dedicated memory without starting a GPU runtime."""

import ctypes as ct
import sys

_PATH = r"\GPU Adapter Memory(*)\Dedicated Usage"
_MORE_DATA = 0x800007D2
_FORMAT = 0x0400 | 0x1000 | 0x8000  # PDH_FMT_LARGE | NOSCALE | NOCAP100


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
