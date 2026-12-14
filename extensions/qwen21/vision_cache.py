"""Reuse only the prompt-independent outputs of the stock Qwen3-VL vision tower."""

from contextlib import contextmanager
import hashlib
import logging
import os
from threading import get_ident
from weakref import WeakKeyDictionary, ref

import torch
from . import reload_cache


LOG = logging.getLogger("qwen21")
MAX_BYTES = 96 << 20
_entries = WeakKeyDictionary()  # One CPU-only entry per live text encoder.


def _single_image(tokens):
    image = None
    if not isinstance(tokens, dict) or not isinstance(tokens.get("qwen3vl_8b"), (tuple, list)):
        return None
    for row in tokens["qwen3vl_8b"]:
        if not isinstance(row, (tuple, list)):
            return None
        for item in row:
            if not isinstance(item, (tuple, list)) or not item:
                return None
            token = item[0]
            if isinstance(token, (int, float)):
                continue
            if image is not None or not isinstance(token, dict) or token.get("type") != "image":
                return None
            image = token.get("data")
            if (
                type(image) is not torch.Tensor
                or image.device.type != "cpu"
                or image.layout != torch.strided
                or image.ndim != 4
                or image.shape[0] != 1
                or image.shape[-1] != 3
                or not image.is_floating_point()
                or image.is_neg()
                or not 0 < image.nbytes <= MAX_BYTES
            ):
                return None
    return image


def _snapshot(result):
    merged, extra = result
    if not isinstance(extra, dict) or set(extra) != {"grid", "deepstack"}:
        return None
    stack = extra["deepstack"]
    if not isinstance(stack, list) or len(stack) != 3:
        return None
    tensors = (merged, extra["grid"], *stack)
    if not all(type(t) is torch.Tensor and t.layout == torch.strided for t in tensors):
        return None
    if sum(t.nbytes for t in tensors) > MAX_BYTES:
        return None
    # Preserve grid's CPU placement and the exact dtype of each vision output.
    return tuple((t.device, t.detach().to("cpu", copy=True)) for t in tensors)


def _restore(snapshot):
    merged, grid, *stack = (t.to(device, copy=True) for device, t in snapshot)
    return merged, {"grid": grid, "deepstack": stack}


@contextmanager
def cached_vision(clip, tokens):
    """Use only inside fast_clip's verified, unpatched inference path."""
    if os.getenv("Q21_VISION_CACHE") == "0" or not torch.is_inference_mode_enabled():
        yield
        return
    image = _single_image(tokens)
    if image is None:
        yield
        return
    model = clip.cond_stage_model
    tf = model.qwen3vl_8b.transformer
    visual = tf.visual
    revision = getattr(clip.patcher, "patches_uuid", None)
    if visual is None or revision is None or "preprocess_embed" in vars(tf):
        yield
        return

    original = tf.preprocess_embed
    owner = get_ident()
    pending = None

    def preprocess_embed(embed, device):
        nonlocal pending
        if (
            get_ident() != owner
            or embed.get("type") != "image"
            or embed.get("data") is not image
            or tf.visual is not visual
            or clip.patcher.patches_uuid != revision
        ):
            return original(embed, device=device)

        try:
            digest = hashlib.sha256(image.detach().contiguous().view(torch.uint8).numpy()).digest()
        except (MemoryError, RuntimeError):
            digest = None
        if digest is None:
            return original(embed, device=device)
        key = (
            ref(tf),
            ref(visual),
            revision,
            image.shape,
            image.stride(),
            image.dtype,
            image.device,
            torch.device(device),
            digest,
        )
        shared = reload_cache.current(clip)
        # A changed fingerprint invalidates local entries even with the same UUID.
        entry = _entries.get(model) if shared is None else None
        cross = shared.get("vision") if shared is not None else None
        if cross is not None and cross[0] == key[3:]:
            entry = key, cross[1]
            # The negative branch may be reusing a snapshot just computed by
            # the positive branch in the same request, before any reload.
            if model not in _entries:
                LOG.info("[Q21] Verified reloaded vision weights")
        if entry is not None and entry[0] == key:
            try:
                restored = _restore(entry[1])
            except (MemoryError, RuntimeError):
                LOG.warning("[Q21] Could not restore vision cache, recomputing")
            else:
                LOG.info("[Q21] Vision cache hit")
                return restored

        LOG.info("[Q21] Vision cache miss")
        result = original(embed, device=device)
        try:
            snapshot = _snapshot(result)
        except (MemoryError, RuntimeError):
            LOG.warning("[Q21] Could not store vision cache")
            snapshot = None
        if snapshot is not None:
            pending = key, snapshot
        return result

    tf.preprocess_embed = preprocess_embed
    try:
        yield
        if pending is not None and tf.visual is visual and clip.patcher.patches_uuid == revision:
            _entries[model] = pending
            shared = reload_cache.current(clip)
            if shared is not None:
                shared["vision"] = pending[0][3:], pending[1]
    finally:
        if vars(tf).get("preprocess_embed") is preprocess_embed:
            del tf.preprocess_embed
