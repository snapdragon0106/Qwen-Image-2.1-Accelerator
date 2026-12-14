"""Opt-in reuse of one stock negative conditioning per live CLIP, before VAE latents."""

from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
from weakref import WeakKeyDictionary, ref

import torch

from .vision_cache import _single_image
from . import reload_cache


LOG = logging.getLogger("qwen21")
_entries = WeakKeyDictionary()
_ERRORS = (AttributeError, ImportError, MemoryError, OSError, RuntimeError, TypeError, ValueError)


@lru_cache(maxsize=1)
def _known_encoder(root):
    # fast_clip has already verified the Qwen-specific files and the patcher.
    sources = {
        "sd.py": "99ac1b53d523c2295acd036af3550d0dc07f3df7b87729380813ad8003778556",
        "sd1_clip.py": "9eb20b561ed3746d760087d3407ce5ce527ff772e94ceae36da43264a88d516e",
    }
    return all(
        hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
        for name, digest in sources.items()
    )


def _runtime_ok(clip):
    import comfy.sd as sd

    return (
        type(clip) is sd.CLIP
        and torch.__version__ == "2.9.1+rocm7.2.1"
        and not torch.is_autocast_enabled("cuda")
        and not {"encode_from_tokens_scheduled", "encode_from_tokens", "load_model"} & vars(clip).keys()
        and _known_encoder(Path(sd.__file__).parent)
    )


def _key(clip, tokens, *, text=False):
    image = None if text else _single_image(tokens)
    if (
        (not text and image is None)
        or set(tokens) != {"qwen3vl_8b", "keep_vision"}
        # The ComfyUI node leaves vision tokens enabled only when no
        # reference latent was supplied.
        or tokens["keep_vision"] is not text
        or len(tokens["qwen3vl_8b"]) != 1
        or not tokens["qwen3vl_8b"][0]
        or not _runtime_ok(clip)
    ):
        return None
    ids = []
    for token, weight in tokens["qwen3vl_8b"][0]:
        if type(weight) not in (float, int) or weight != 1:
            return None
        if type(token) is int:
            ids.append(token)
        elif (
            not text
            and type(token) is dict
            and set(token) == {"data", "type", "original_type"}
            and token["original_type"] == "image"
        ):
            ids.append(None)  # The image's position matters as well as its contents.
        else:
            return None
    model, p = clip.cond_stage_model, clip.patcher
    enc = model.qwen3vl_8b
    tf = enc.transformer
    if (
        p.model is not model
        or model.model_lowvram
        or p.patches_uuid is None
        or model.current_weight_patches_uuid != p.patches_uuid
        or p.patches
        or p.hook_patches
        or p.forced_hooks
        or p.current_hooks
        or p.weight_wrapper_patches
        or p.injections
        or clip.use_clip_schedule
        or clip.apply_hooks_to_conds
        or clip.layer_idx is not None
        or clip.tokenizer_options
        or len(enc.image_spans) != (0 if text else 1)
        or "preprocess_embed" in vars(tf)
        or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in tf.modules())
    ):
        return None
    return (
        ref(p),
        ref(model),
        ref(tf),
        ref(tf.model),
        None if text else ref(tf.visual),
        p.patches_uuid,
        p.load_device,
        None
        if text
        else (
            tuple(enc.image_spans[0]),
            image.shape,
            image.stride(),
            image.dtype,
            hashlib.sha256(image.contiguous().view(torch.uint8).numpy()).digest(),
        ),
        hashlib.sha256(repr(ids).encode("ascii")).digest(),
        torch.get_float32_matmul_precision(),
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cudnn.enabled,
    )


def _copy(value, *, text=False):
    # Refuse scheduled conditions, callbacks, extra metadata, masks and latents.
    if type(value) is not list or len(value) != 1 or type(value[0]) is not list or len(value[0]) != 2:
        return None
    tensor, meta = value[0]
    if (
        type(tensor) is not torch.Tensor
        or tensor.device.type != "cpu"
        or tensor.dtype != torch.float32
        or not tensor.is_contiguous()
        or tensor.nbytes > 16 << 20
        or tensor.ndim != 3
        or tensor.shape[0] != 1
        or tensor.shape[2] != 4096
        or type(meta) is not dict
        or "pooled_output" not in meta
        or meta["pooled_output"] is not None
    ):
        return None
    if text:
        if tensor.shape != (1, 9, 4096) or set(meta) != {"pooled_output"}:
            return None
        return [[tensor.clone(), {"pooled_output": None}]]
    if (
        set(meta) != {"image_slots", "pooled_output"}
        or type(meta["image_slots"]) is not list
        or len(meta["image_slots"]) != 1
        or type(meta["image_slots"][0]) is not int
    ):
        return None
    return [[tensor.clone(), {"pooled_output": None, "image_slots": meta["image_slots"].copy()}]]


def encode_negative(clip, tokens, encode, *, text=False):
    """Only call on the second branch inside the verified fast_clip path."""
    if (
        os.getenv("Q21_NEGATIVE_CACHE") != "1"
        or os.getenv("Q21_VISION_CACHE") == "0"
        or os.getenv("Q21_REFERENCE") == "0"
        or (text and os.getenv("Q21_TEXT_NEGATIVE", "1") != "1")
        or not torch.is_inference_mode_enabled()
    ):
        return encode()
    try:
        key = _key(clip, tokens, text=text)
        # Text-only entries live on the very same CLIP. There is no image
        # fingerprint to authenticate a replacement object after an eviction.
        shared = None if text else reload_cache.current(clip)
        # A changed fingerprint invalidates local entries even with the same UUID.
        entry = _entries.get(clip) if shared is None else None
        cross = shared.get("negative") if shared is not None else None
        if key is not None and cross is not None and cross[0] == key[6:]:
            entry = key, cross[1]
            LOG.info("[Q21] Verified reloaded negative weights")
        if key is not None and entry is not None and entry[0] == key:
            result = _copy(entry[1], text=text)
            if result is not None:
                LOG.info("[Q21] Negative cache hit")
                return result
    except _ERRORS:
        key = None
    result = encode()  # Never turn an encoder error into a second invocation.
    if key is not None:
        try:
            snapshot = _copy(result, text=text)
            if snapshot is not None and key == _key(clip, tokens, text=text):
                _entries[clip] = key, snapshot
                if shared is not None:
                    shared["negative"] = key[6:], snapshot
                LOG.info("[Q21] Negative cache stored")
        except _ERRORS:
            LOG.debug("[Q21] Negative cache unavailable")
    return result
