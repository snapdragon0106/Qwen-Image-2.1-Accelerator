"""Keep a bounded subset of the native BF16 reference cache on a verified Radeon."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import logging
import os
import torch
from .residency import local_layers
from .win_memory import dedicated_usage

LOG = logging.getLogger("qwen21")
# Up to 4640 prefix rows, 4096 features, BF16 keys and values.
MAX_BLOCK_BYTES = 4640 * 4096 * 4
CACHE_HASH = "a36fb24ece6d706f38cd038d980b80440c6f2ac818e7daf338be6ae5f7902e85"


class TieredCache:
    """Only intercept a new slot. Native take/prefetch already accept same-device blocks."""

    def __init__(self, base, count, device):
        self.base = base
        self.take = base.take
        self.prefetch = base.prefetch
        self.device = device
        self.count = count
        self.buffer = None

    def put(self, i, t):
        if (
            0 <= i < self.count
            and type(t) is torch.Tensor
            and t.device == self.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.nbytes <= MAX_BLOCK_BYTES
        ):
            if self.buffer is None:
                try:
                    self.buffer = torch.empty((self.count, *t.shape), device=t.device, dtype=t.dtype)
                except torch.OutOfMemoryError:
                    self.count = 0
                    LOG.info("[Q21] GPU prefix allocation unavailable, keeping native storage")
                    return self.base.put(i, t)
            if self.buffer.shape[1:] == t.shape:
                # The first axis separates blocks. Native attention only reads these views.
                self.base.slot["blocks"][i] = self.buffer[i].copy_(t)
                self.base.slot["params"][i] = None
                return
        return self.base.put(i, t)


def _runtime_ok(net):
    try:
        from comfy.ldm.wan import model_animate2 as mod
        from .prefix import verified_module

        q = verified_module()
        cache = mod.PoseBranchCache
        return (
            type(net) is q.QwenImage21Transformer2DModel
            and "select_prefix_cache" not in vars(net)
            and net.select_prefix_cache.__code__.co_filename == q.__file__
            and q.PoseBranchCache is cache
            and all(
                getattr(cache, k).__code__.co_filename == mod.__file__
                for k in ("put", "prefetch", "take", "select")
            )
            and sha256(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == CACHE_HASH
        )
    except (AttributeError, ImportError, OSError, TypeError):
        return False


@contextmanager
def tiered_prefix(patcher, *, allow_layers=True):
    net = patcher.model.diffusion_model
    if not _runtime_ok(net):
        yield
        return
    native = net.select_prefix_cache
    layers = None
    transfers = None

    def select(key, cache_bytes, device, options):
        nonlocal layers, transfers
        cache, hit = native(key, cache_bytes, device, options)
        if (
            cache is None
            or cache.store_device.type != "cpu"
            or cache.dtype != "default"
            or len(cache.slots) > 2
            or device != patcher.load_device
            or cache.slot is None
        ):
            return cache, hit
        if hit:
            if transfers is not None and transfers.active and not cache._pending:
                return transfers.reader(cache), hit
            return cache, hit
        if cache.slot["blocks"]:
            return cache, hit
        if layers is None:
            layers = 0
            try:
                used = dedicated_usage()
                if used:
                    free = torch.cuda.get_device_properties(device).total_memory - used
                    if allow_layers and patcher.loaded_size() >= 7367 * 2**20:
                        layers = local_layers(MAX_BLOCK_BYTES, free - 768 * 2**20)
                    LOG.info(
                        "[Q21] GPU prefix layers per slot %d, dedicated free %.1f MiB",
                        layers,
                        free / 2**20,
                    )
                    # A partially loaded model can overlap host transfers too.
                    # Keep the activation reserve plus both staging lanes free.
                    host_only = (
                        os.getenv("Q21_HOST_STREAM", "1") == "1"
                        and free >= (2304 << 20) + 2 * MAX_BLOCK_BYTES
                    )
                    if (layers or host_only) and os.getenv("Q21_STREAM", "1") == "1":
                        from .streaming import PrefixTransfers

                        transfers = PrefixTransfers(device, MAX_BLOCK_BYTES)
            except (RuntimeError, AttributeError, OSError, TypeError):
                pass
        return (TieredCache(cache, layers, device) if layers else cache), hit

    try:
        net.select_prefix_cache = select
        yield
    finally:
        if vars(net).get("select_prefix_cache") is select:
            del net.select_prefix_cache
        if transfers is not None:
            transfers.close()
