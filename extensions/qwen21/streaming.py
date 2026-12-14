"""Overlap host prefix uploads with attention on the verified single-GPU path."""

import logging

import torch

LOG = logging.getLogger("qwen21")


def host_ready():
    # The native cache is already allocated. Leave its RAM reserve untouched,
    # plus a GiB for the pinned allocator's rounding and ordinary application use.
    from comfy import memory_management, system_memory

    reserve = max(2 << 30, memory_management.RAM_CACHE_HEADROOM // 2)
    return system_memory.virtual_memory_available() >= reserve + (1 << 30)


class PrefixTransfers:
    """Two fixed staging lanes shared by both slots for just one sampler call."""

    def __init__(self, device, capacity):
        self.device = device
        self.capacity = capacity
        self.active = True
        self.stream = None
        self.consumer = None
        self.host = self.gpu = None
        self.done = [None, None]
        self.verified = set()
        self.count = 0

    def reader(self, cache):
        return Reader(self, cache)

    def _start(self):
        if not host_ready():
            self.active = False
            LOG.info("[Q21] Insufficient RAM for prefix staging, using native transfers")
            return
        from comfy import model_prefetch

        self.consumer = torch.cuda.current_stream(self.device)
        self.stream = torch.cuda.Stream(device=self.device)
        # Never pin the entire cache. Positive and negative slots may have
        # different token counts, so narrow the same two buffers for each copy.
        shape = (2, self.capacity // 2)
        with model_prefetch.pause_malloc_graph():
            self.host = torch.empty(shape, dtype=torch.bfloat16, device="cpu", pin_memory=True)
            self.gpu = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
        LOG.info("[Q21] Prefix transfer stream, two %.1f MiB lanes", self.capacity / 2**20)

    def upload(self, i, source):
        try:
            if self.stream is None:
                self._start()
            if not self.active or torch.cuda.current_stream(self.device) != self.consumer:
                return None
            lane = i % 2
            # The CPU may run ahead. Finish the previous DMA read of this
            # host lane before the CPU writes new data into it.
            if self.done[lane] is not None:
                self.done[lane].synchronize()
            host = self.host[lane, : source.numel()].view_as(source)
            gpu = self.gpu[lane, : source.numel()].view_as(source)
            host.copy_(source)
            # The verified model calls prefetch(i+1) after take(i), before
            # computing i. All reads of i-1 (the same GPU lane) are enqueued.
            self.stream.wait_stream(self.consumer)
            with torch.cuda.stream(self.stream):
                gpu.copy_(host, non_blocking=True)
                self.done[lane] = self.stream.record_event()
            self.count += 1
            return gpu, self.done[lane]
        except (AttributeError, ImportError, MemoryError, OSError, RuntimeError) as exc:
            self.close()
            LOG.info("[Q21] Using native prefix transfers: %s", exc)
            return None

    def close(self):
        self.active = False
        if self.stream is not None:
            # A cancelled forward may still have an unconsumed upload.
            self.stream.synchronize()
            self.stream = None
        self.host = self.gpu = None
        self.done = [None, None]
        if self.count:
            LOG.info("[Q21] Streamed %d prefix blocks", self.count)
            self.count = 0


class Reader:
    """A single filled slot. Native pending entries and staging are never borrowed."""

    def __init__(self, transfers, cache):
        self.transfers = transfers
        self.cache = cache
        self.slot = cache.slot
        self.pending = None

    def prefetch(self, i, device, dtype):
        t = self.transfers
        source = self.slot["blocks"].get(i)
        if (
            t.active
            and self.cache.slot is self.slot
            and self.pending is None
            and not self.cache._pending
            and type(source) is torch.Tensor
            and source.device.type == "cpu"
            and source.is_contiguous()
            and source.dtype == dtype == torch.bfloat16
            and device == t.device
            and source.ndim == 5
            and source.shape[:2] == (1, 2)
            and source.shape[3:] == (32, 128)
            and (2304 <= source.shape[2] <= 2816 or 4096 <= source.shape[2] <= 4640)
            and source.nbytes <= t.capacity
            and self.slot["params"][i] is None
        ):
            result = t.upload(i, source)
            if result is not None:
                self.pending = i, source, result
                return
        self.cache.prefetch(i, device, dtype)

    def take(self, i, device, dtype, batch_size):
        pending, self.pending = self.pending, None
        if pending is not None:
            index, source, (gpu, ready) = pending
            t = self.transfers
            if (
                index == i
                and self.cache.slot is self.slot
                and self.slot["blocks"].get(i) is source
                and not self.cache._pending
                and batch_size == 1
                and device == t.device
                and dtype == torch.bfloat16
                and torch.cuda.current_stream(device) == t.consumer
            ):
                t.consumer.wait_event(ready)
                if source.shape in t.verified:
                    return gpu
                if torch.equal(gpu.cpu().view(torch.uint8), source.view(torch.uint8)):
                    t.verified.add(source.shape)
                    LOG.info("[Q21] Verified BF16 prefix transfer, %d rows", source.shape[2])
                    return gpu
                t.close()
                LOG.warning("[Q21] Prefix transfer mismatch, using native transfers")
        return self.cache.take(i, device, dtype, batch_size)
