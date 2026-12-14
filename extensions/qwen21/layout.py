"""Per-sample memory layouts for the verified Radeon BF16 path."""

from contextlib import contextmanager
from functools import partial
import logging
import os

import torch

LOG = logging.getLogger("qwen21")
# With decoding included, the rectangular FFN projections were slower tiled.
MATRICES = {(4096, 4096)}


def _same_output(left, right):
    if isinstance(left, tuple):
        return (
            isinstance(right, tuple)
            and len(left) == len(right)
            and all(_same_output(a, b) for a, b in zip(left, right))
        )
    return (
        isinstance(right, torch.Tensor)
        and left.shape == right.shape
        and left.dtype == right.dtype
        and left.device == right.device
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    )


def supported(device):
    if (
        os.name != "nt"
        or not torch.version.hip
        or torch.__version__ != "2.9.1+rocm7.2.1"
        or getattr(device, "type", None) != "cuda"
        or os.getenv("Q21_BACKEND") == "portable"
        or os.getenv("Q21_LAYOUT", "1") == "0"
    ):
        return False
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx1200"


def packed_attention(fn, q, k, v, heads, kwargs):
    def split(x):
        return x.view(1, x.shape[1], heads, -1).transpose(1, 2)

    return fn(
        split(q),
        split(k).contiguous(),
        split(v).contiguous(),
        heads,
        skip_reshape=True,
        **kwargs,
    )


@contextmanager
def tune_sampler(model, layouts, *, reference, blocks):
    from .blocks import tune_blocks

    # Both integrations verify the native function before attention replaces it.
    with (
        tune_blocks(model, layouts, blocks),
        tune_attention(model, layouts, reference=reference),
    ):
        yield


@contextmanager
def tune_attention(model, layouts, *, reference=False):
    options = getattr(model, "model_options", {}).get("transformer_options")
    key = "optimized_attention_override"
    if not layouts or not isinstance(options, dict) or key in options or os.getenv("Q21_PACK_KV") == "0":
        yield
        return
    if reference:
        diffusion = getattr(getattr(model, "model", None), "diffusion_model", None)
        blocks = getattr(diffusion, "transformer_blocks", ())
        if any(
            getattr(
                getattr(getattr(b, "attn", None), "comfy_attention", None),
                "function",
                None,
            )
            is not None
            for b in blocks
        ):
            yield
            return
    installed = layouts.attention
    options[key] = installed
    try:
        if reference:
            from .prefix import tune_prefix

            with tune_prefix(layouts, installed):
                yield
        else:
            yield
    finally:
        if options.get(key) is installed:
            del options[key]


class Layouts:
    def __init__(self):
        self.checked = set()
        self.disabled = set()
        self.target = None
        self.blocks = None
        self.wave = None
        self.text_wave = False
        self.square_reference = False
        self.region = False
        self.portrait_reference = False
        self.prefix_base = None
        self.projections = None
        self.tiled = False
        self.wave_gemm = os.getenv("Q21_WAVE_GEMM", "1") == "1"
        self.wave_attention = os.getenv("Q21_WAVE_ATTN", "1") == "1"
        self.applied = False
        self.transpose = os.getenv("Q21_TRANSPOSE") != "0"

    @property
    def image_tokens(self):
        if self.region:
            return 2304
        return 4096 if self.text_wave or self.square_reference else 4128

    def checked_call(self, key, fast, base):
        """Check real operator outputs byte for byte once for each shape per sample."""
        if key in self.disabled:
            return base()
        try:
            y = fast()
        except (RuntimeError, ValueError) as exc:
            self.disabled.add(key)
            LOG.warning("[Q21] Layout %s unavailable: %s", key, exc)
        else:
            if key in self.checked:
                return y
            try:
                reference = base()
                if _same_output(y, reference):
                    self.checked.add(key)
                    LOG.info("[Q21] Verified layout %s", key)
                    return y
                self.disabled.add(key)
                LOG.warning("[Q21] Layout mismatch %s, using original", key)
                return reference
            except torch.OutOfMemoryError:
                y = reference = None
                self.disabled.add(key)
                LOG.warning("[Q21] Layout %s unavailable: insufficient verification memory", key)
        return base()

    def attention(self, fn, q, k, v, heads, **kwargs):
        base = partial(fn, q, k, v, heads, **kwargs)
        if (
            getattr(fn, "__name__", "") != "attention_pytorch"
            or heads != 32
            or kwargs.get("mask") is not None
            or "skip_reshape" in kwargs
            or kwargs.get("enable_gqa")
            or q.shape != (1, 4096, 4096)
            or k.ndim != 3
            or k.shape != v.shape
            or k.shape[0] != 1
            or k.shape[2] != 4096
            or not 4096 <= k.shape[1] <= 4608
            or q.dtype != torch.bfloat16
            or not q.is_cuda
            or not torch.is_inference_mode_enabled()
        ):
            return base()

        def previous():
            return self.checked_call(
                ("KV", k.shape[1]),
                partial(packed_attention, fn, q, k, v, heads, kwargs),
                base,
            )

        if (
            self.text_wave
            and self.wave is not None
            and self.wave_attention
            and not kwargs.get("skip_output_reshape")
            and kwargs.get("scale") is None
        ):
            return self.checked_call(
                ("text WMMA", k.shape[1]),
                partial(self.wave.text_attention, q, k, v),
                previous,
            )
        return previous()

    def transposed(self, layer, original, x, *, tiled=False):
        self.target = layer
        self.tiled = tiled
        self.applied = False
        try:
            output = original(x)
            if not self.applied:
                raise RuntimeError("transposed decoder inactive")
            return output
        finally:
            self.target = None
            self.tiled = False
            self.applied = False

    def linear(self, layer, original, x):
        if self.projections is not None:
            return self.projections(layer, original, x)
        return self.separate(layer, original, x)

    def separate(self, layer, original, x):
        shape = tuple(layer.weight.shape)
        if (
            x.ndim != 3
            or x.shape[0] != 1
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or not x.is_contiguous()
            or not torch.is_inference_mode_enabled()
        ):
            return original(x)

        # With a prefix cache ComfyUI evaluates text and reference tokens
        # separately on step one. Only try the tiled Q8 path on those rows.
        rows = x.shape[1]
        regular = rows in (2304, 4096, 4128)
        prefix = self.prefix_base is not None and 0 < rows - self.prefix_base <= 512
        if not regular and not prefix:
            return original(x)

        def previous():
            if not regular or shape not in MATRICES:
                return original(x)
            key = ("GEMM", x.shape[1], *shape)
            return self.checked_call(
                key, partial(self.transposed, layer, original, x), partial(original, x)
            )

        if self.wave is not None and self.wave_gemm and (rows == self.image_tokens or prefix):
            from .wave import PROJECTIONS

            if (
                shape in PROJECTIONS
                and x.shape[2] == shape[1]
                and getattr(getattr(layer.weight, "tensor_type", None), "name", None) == "Q8_0"
                and not torch.is_autocast_enabled("cuda")
            ):
                return self.checked_call(
                    ("Q8 tile", x.shape[1], *shape),
                    partial(self.transposed, layer, original, x, tiled=True),
                    previous,
                )
        return previous()
