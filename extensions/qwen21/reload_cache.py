"""Keep exact CPU results across CLIP eviction, without retaining the model."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import logging
import os
from time import perf_counter
from weakref import WeakKeyDictionary

import torch

LOG = logging.getLogger("qwen21")
_active = ContextVar("q21_reload", default=None)
_slots = WeakKeyDictionary()
_ERRORS = (
    ImportError,
    RuntimeError,
    AttributeError,
    ValueError,
    TypeError,
    MemoryError,
    OSError,
    BufferError,
)


@torch.inference_mode()
def fingerprint(weights):
    """Hash loaded weights including quantization scales and rotation metadata."""
    import blake3
    import numpy as np

    digest = blake3.blake3(max_threads=4)
    size = 0
    for name, t in sorted(weights.items()):
        if (
            type(t) not in (torch.Tensor, torch.nn.Parameter)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or not t.is_contiguous()
            or t.is_neg()
            or t.is_conj()
        ):
            raise ValueError(f"unsupported encoder storage at {name}: {type(t).__name__}, {t.dtype}")
        meta = repr((name, t.dtype, tuple(t.shape), t.stride(), t.nbytes)).encode()
        digest.update(len(meta).to_bytes(8, "little"))
        digest.update(meta)
        if t.nbytes:
            # DLPack avoids making the original storage non-resizable.
            digest.update(np.from_dlpack(t.detach().reshape(-1).view(torch.uint8)))
        size += t.nbytes
    if not size:
        raise ValueError("empty encoder")
    return digest.digest()


def _eligible(clip, owner):
    if (
        owner is None
        or os.getenv("Q21_RELOAD_CACHE") != "1"
        or os.getenv("Q21_REFERENCE") == "0"
        or os.getenv("Q21_VISION_CACHE") == "0"
        or not torch.is_inference_mode_enabled()
    ):
        return False
    from .negative_cache import _runtime_ok

    if not _runtime_ok(clip):
        return False
    tf = clip.cond_stage_model.qwen3vl_8b.transformer
    return not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in tf.modules())


def _architecture(tf):
    # Stock _make_qwen3vl_model creates a new, empty subclass per loader call.
    # The pinned implementation and model_type, not this ephemeral class object,
    # identify the model across reloads. Retain strict identity for other classes.
    cls = type(tf)
    if (
        cls.__module__ == "comfy.text_encoders.qwen3vl"
        and cls.__qualname__ == "_make_qwen3vl_model.<locals>.Qwen3VL_"
        and tf.model_type == "qwen3vl_8b"
    ):
        from comfy.text_encoders.qwen3vl import Qwen3VL

        if cls.__bases__ == (Qwen3VL,) and set(vars(cls)) <= {
            "__module__",
            "__doc__",
            "model_type",
            "__firstlineno__",
            "__static_attributes__",
            "__qualname__",
            "__classdictcell__",
        }:
            return Qwen3VL, tf.model_type
    return cls


def source_key(images, resolution):
    """Require the same source before relaxing the pre-tokenization memory cap."""
    if not images or len(images) != 1:
        return None
    image = next(iter(images.values()))
    if (
        type(image) is not torch.Tensor
        or image.ndim != 4
        or image.shape[0] != 1
        or image.device.type != "cpu"
        or image.layout != torch.strided
        or image.dtype != torch.float32
        or not 0 < image.nbytes <= 96 << 20
        or image.is_neg()
    ):
        return None
    digest = hashlib.sha256(image.detach().contiguous().view(torch.uint8).numpy()).digest()
    return resolution, image.shape, image.stride(), digest


@contextmanager
def share_results(clip, owner, images, resolution, *, overlap=False):
    """Yield memory-planning hints only. current() verifies every reused value."""
    state = None
    hint = frozenset()
    pool = pending = None
    try:
        if _eligible(clip, owner) and (source := source_key(images, resolution)) is not None:
            start = perf_counter()
            model = clip.cond_stage_model
            tf = model.qwen3vl_8b.transformer
            # Capture stable CPU storages on the owning thread before any upload.
            # The worker owns the detached CPU views until it finishes, even
            # after .to() replaces the model parameters on the main thread.
            weights = {k: t.detach() for k, t in tf.state_dict().items()}
            previous = _slots.get(owner)
            if previous and previous[0][1][0] != source:
                previous = None
            if not previous or overlap:
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Q21-hash")
                pending = pool.submit(fingerprint, weights)
            settings = (
                source,
                clip.patcher.load_device,
                _architecture(tf),
                type(tf.visual),
                torch.get_float32_matmul_precision(),
                torch.are_deterministic_algorithms_enabled(),
                torch.backends.cudnn.enabled,
                torch.backends.cuda.flash_sdp_enabled(),
                torch.backends.cuda.mem_efficient_sdp_enabled(),
            )
            key = (fingerprint(weights), settings) if pending is None else None
            del weights
            entries = {}
            if previous and previous[0][1] == settings:
                if pending is not None or previous[0] == key:
                    hint = frozenset(previous[1])

            def resolve():
                nonlocal key, previous
                if previous is not None:
                    # The first read, normally vision preprocessing after upload,
                    # is the synchronization point. Never use the hint as data.
                    if pending is not None:
                        try:
                            key = pending.result(), settings
                        except _ERRORS as exc:
                            LOG.info("[Q21] Recomputing encoder after failed fingerprint: %s", exc)
                    if previous[0] == key:
                        entries.update(previous[1])
                    previous = None
                    LOG.info(
                        "[Q21] Encoder fingerprint ready after %.3fs, matched %d entries",
                        perf_counter() - start,
                        len(entries),
                    )
                return entries

            state = (clip, clip.patcher.patches_uuid, tf, tf.visual, resolve)
            initial = previous is None
            if initial:
                LOG.info("[Q21] Initial encoder fingerprint running alongside VAE")
            elif pending is not None:
                LOG.info("[Q21] Verifying encoder fingerprint during upload")
            else:
                resolve()
    except _ERRORS as e:
        LOG.info("[Q21] Cross-load reuse unavailable: %s", e)
    token = _active.set(state)
    try:
        yield hint if state is not None else frozenset()
        if state is not None and current(clip) is not None:
            try:
                if initial:
                    key = pending.result(), settings
                if key is not None and entries:
                    _slots[owner] = key, entries
                    LOG.info("[Q21] Retained CPU conditions: %s", sorted(entries))
            except _ERRORS as e:
                LOG.info("[Q21] Cross-load reuse unavailable: %s", e)
    finally:
        _active.reset(token)
        if pool is not None:
            pool.shutdown(wait=True)


def current(clip):
    state = _active.get()
    if state is None or state[0] is not clip:
        return None
    _, revision, tf, visual, resolve = state
    if (
        revision is None
        or clip.patcher.patches_uuid != revision
        or clip.cond_stage_model.qwen3vl_8b.transformer is not tf
        or tf.visual is not visual
        or clip.cond_stage_model.model_lowvram
    ):
        return None
    return resolve()
