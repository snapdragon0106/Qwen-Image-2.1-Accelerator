"""Join cached and current BF16 keys/values in head-major order on verified Radeon."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import os

import torch


MODEL_HASH = "a69dff15ff6fa369fab5ca0d3261f8aaf19aaedd3fc66414e20a1cf7df0aa5ac"
ATTENTION_HASH = "26ae302355066b7fe5363840268c73d937e33ec40341a0458ca8aa97493b5274"


def reference_geometry(q, k, v, pk, pv, *, square_reference):
    rows = 4096 if square_reference else 4128
    if square_reference and q.shape == (1, 2304, 32, 128):
        rows = 2304
    return (
        q.shape == k.shape == v.shape == (1, rows, 32, 128)
        and pk.ndim == 4
        and pk.shape == pv.shape
        and pk.shape[0] == 1
        and pk.shape[2:] == (32, 128)
        and rows <= pk.shape[1] <= rows + 512
    )


def eligible(q, k, v, pk, pv, heads, *, square_reference=False):
    return (
        heads == 32
        and torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and reference_geometry(q, k, v, pk, pv, square_reference=square_reference)
        and all(
            t.is_cuda and t.device == q.device and t.dtype == torch.bfloat16 for t in (q, k, v, pk, pv)
        )
    )


def joined(prefix, current):
    # Same token order as native cat. Materialize the final SDPA layout directly.
    return torch.cat((prefix.transpose(1, 2), current.transpose(1, 2)), dim=2)


def pack(layouts, prefix, current):
    # The join_tokens HIP kernel has a fixed 4128-token row stride.
    if layouts.blocks is None or current.shape[1] != 4128:
        return joined(prefix, current)
    return layouts.checked_call(
        ("join", prefix.shape[1], current.shape[1]),
        lambda: layouts.blocks.join(prefix, current),
        lambda: joined(prefix, current),
    )


def wave_attention(layouts, q, k, v, pk, pv, previous):
    if layouts.wave is None or not layouts.wave_attention:
        return previous()
    return layouts.checked_call(
        ("WMMA", q.shape[1], pk.shape[1]),
        lambda: layouts.wave.attention(q, k, v, pk, pv, square_reference=layouts.square_reference),
        previous,
    )


@contextmanager
def replace_factory(module, layouts, installed):
    original = module.prefix_cached_attention
    box = module.AttentionTensorContainer
    backend = module.optimized_attention

    def factory(prefix_k, prefix_v, transformer_options=None):
        if transformer_options is None:
            return original(prefix_k, prefix_v)
        native = original(prefix_k, prefix_v, transformer_options)
        if transformer_options.get("optimized_attention_override") is not installed:
            return native

        def attention(q, k, v, heads, preferred_attention=None):
            if (
                transformer_options.get("optimized_attention_override") is not installed
                or getattr(module, "optimized_attention", None) is not backend
                or getattr(preferred_attention, "function", None) is not None
                or not all(type(t) is box for t in (q, k, v))
                or not eligible(
                    q.peek(),
                    k.peek(),
                    v.peek(),
                    prefix_k,
                    prefix_v,
                    heads,
                    square_reference=layouts.square_reference,
                )
            ):
                return native(q, k, v, heads, preferred_attention=preferred_attention)
            # The original containers have a single owner. Keep the tensors for
            # a native comparison or retry and give each retry fresh containers.
            qt, kt, vt = q.take(), k.take(), v.take()

            def previous():
                return backend(
                    qt.transpose(1, 2),
                    pack(layouts, prefix_k, kt),
                    pack(layouts, prefix_v, vt),
                    heads,
                    skip_reshape=True,
                    transformer_options=transformer_options,
                    preferred_attention=preferred_attention,
                )

            def fast():
                return wave_attention(layouts, qt, kt, vt, prefix_k, prefix_v, previous)

            def base():
                return native(box(qt), box(kt), box(vt), heads, preferred_attention=preferred_attention)

            return layouts.checked_call(("prefix", qt.shape[1], prefix_k.shape[1]), fast, base)

        return attention

    module.prefix_cached_attention = factory
    try:
        yield
    finally:
        if getattr(module, "prefix_cached_attention", None) is factory:
            module.prefix_cached_attention = original


def verified_module():
    try:
        from comfy.ldm.qwen_image21 import model
        from comfy.ldm.modules import attention

        for module, digest in ((model, MODEL_HASH), (attention, ATTENTION_HASH)):
            if sha256(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
                return None
        if (
            model.prefix_cached_attention.__code__.co_filename != model.__file__
            or model.optimized_attention is not attention.attention_pytorch
            or model.optimized_attention.container_function is not None
            or model.AttentionTensorContainer is not attention.AttentionTensorContainer
        ):
            return None
        return model
    except (AttributeError, ImportError, OSError, TypeError):
        return None


@contextmanager
def tune_prefix(layouts, installed):
    module = verified_module() if os.getenv("Q21_PREFIX") != "0" else None
    if module is None:
        yield
    else:
        with replace_factory(module, layouts, installed):
            yield
