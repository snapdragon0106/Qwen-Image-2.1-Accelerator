"""Reuse a verified causal image prefix across *different* Qwen edit prompts.

The three DeepStack injections run as usual. Starting at layer 3 only the
prompt suffix needs new projections. Keep the original attention extent and
FP32 reduction order. The cached prefix is never exposed to a negative encode.
"""

from dataclasses import dataclass
from functools import partial
import logging
import os

import torch
import torch.nn.functional as F

from . import encoder_gemm, reload_cache
from .win_memory import headroom

LOG = logging.getLogger("qwen21")
START, DEPTH = 3, 36
_FIELDS = {"x", "attention_mask", "freqs_cis", "optimized_attention", "past_key_value"}


class _Retry(Exception):
    """Recreate the full input through the regular encoder after a failed check."""


def _same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def _cpu(t):
    return t.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)


def _keep(rows, spans):
    if len(spans) == 1:
        start, size = spans[0]
        if 0 < start < 128 and start + size <= rows:
            if size in (1024, 1032) and 1024 < rows <= 1558:
                return 1024
            if size == 576 and 600 <= rows <= 768:
                return 512
    return 0


def _space(keep):
    # Two FP32 K/V matrices per layer, three hidden-state snapshots,
    # the square attention mask and three rotary tables. With 1024 rows
    # this totals 317 MiB. Avoid asking Windows for more commit under load.
    available = headroom()
    if not available or not keep:
        return False
    need = 4 * keep * (2 * 1024 * (DEPTH - START) + 3 * 4096 + keep + 256)
    physical, commit = available
    return physical >= need + (2 << 30) and commit >= need + (1 << 30)


def _signature(x, mask, rope, keep):
    # Check actual embeddings *after* DeepStack and causal isolation. Only
    # rows in the left square may influence the skipped hidden states.
    rows = x.shape[1]
    if not (
        keep
        and x.shape == (1, rows, 4096)
        and x.dtype == torch.float32
        and x.is_cuda
        and type(mask) is torch.Tensor
        and mask.shape == (1, 1, rows, rows)
        and mask.dtype == x.dtype
        and mask.device == x.device
        and isinstance(rope, (list, tuple))
        and len(rope) == 3
        and all(
            type(t) is torch.Tensor and t.shape == (1, rows, dim) and t.device == x.device
            for t, dim in zip(rope, (128, 64, 64))
        )
        and torch.all(mask[:, :, :keep, keep:] <= torch.finfo(mask.dtype).min / 4).item()
    ):
        return None
    return (
        _cpu(x[:, :keep]),
        _cpu(mask[:, :, :keep, :keep]),
        *(_cpu(t[:, :keep]) for t in rope),
    )


@dataclass(frozen=True)
class _State:
    signature: tuple
    keys_values: tuple
    first: torch.Tensor
    final: torch.Tensor

    def matches(self, signature):
        return (
            len(self.keys_values) == DEPTH - START
            and len(self.signature) == len(signature)
            and all(_same(a, b) for a, b in zip(self.signature, signature))
        )


def _attention(fn, full_mask, keep, q, k, v, heads, **kw):
    # Short Q selects a different SDPA kernel on Windows ROCm. Padded queries
    # are independent and their outputs are discarded. Rebuild native strides.
    rows = full_mask.shape[-1]
    if not (
        heads == 32
        and q.shape == (1, 32, rows - keep, 128)
        and k.shape == v.shape == (1, 8, rows, 128)
        and kw.get("skip_reshape")
        and kw.get("enable_gqa")
    ):
        raise _Retry("unexpected attention layout")
    q = F.pad(q, (0, 0, keep, 0)).contiguous()
    v = v.transpose(1, 2).contiguous().transpose(1, 2)
    kw["mask"] = full_mask
    output = fn(q, k.contiguous(), v, heads, **kw)
    return output[:, keep:].contiguous()


def _suffix(ops, original, kwargs, keep, kv):
    x = kwargs["x"]
    rows = x.shape[1]
    calls = 0

    def project(a, weight, bias):
        nonlocal calls
        if a.shape[1] != rows - keep:
            raise _Retry("unexpected projection length")
        calls += 1
        try:
            return encoder_gemm.linear(a, weight, bias, full_rows=rows)
        except (RuntimeError, ValueError) as exc:
            raise _Retry("projection unavailable") from exc

    mask = kwargs["attention_mask"]
    ops.suffix = project
    try:
        tail, _ = original(
            x=x[:, keep:].clone(),
            attention_mask=mask[:, :, keep:, :],
            freqs_cis=[f[:, keep:] for f in kwargs["freqs_cis"]],
            optimized_attention=partial(_attention, kwargs["optimized_attention"], mask, keep),
            past_key_value=(kv[0].to(x.device), kv[1].to(x.device), keep),
        )
    finally:
        ops.suffix = None
    if calls != 7:
        raise _Retry("unexpected projection count")
    return tail


class _Pass:
    def __init__(self, clip, ops):
        self.clip, self.ops = clip, ops
        self.entries = self.saved = None
        self.blocks = []
        self.next = START

    def begin(self, kwargs):
        enc = self.clip.cond_stage_model.qwen3vl_8b
        x = kwargs["x"]
        if enc.layer != "hidden" or enc.layer_idx not in (-1, DEPTH - 1) or x.ndim != 3:
            return
        rows = x.shape[1]
        if not all(
            ("FP32", 1, rows, k, n, False) in self.ops.layouts.checked for n, k in encoder_gemm.TEXT
        ):
            return
        entries = reload_cache.current(self.clip)
        if entries is None:
            return
        self.keep = _keep(rows, enc.image_spans)
        if not _space(self.keep):
            return
        self.mask = kwargs["attention_mask"]
        self.rope = kwargs["freqs_cis"]
        self.signature = _signature(x, self.mask, self.rope, self.keep)
        if self.signature is None:
            return
        saved = entries.get("causal")
        if isinstance(saved, _State) and saved.matches(self.signature):
            self.saved = saved
        self.entries = entries

    def block(self, index, original, *args, **kwargs):
        valid = not args and kwargs.keys() == _FIELDS and kwargs["past_key_value"] is None
        if index == START and self.next == START and valid:
            self.begin(kwargs)
        if self.entries is None:
            return original(*args, **kwargs)
        if not (
            valid
            and index == self.next
            and self.mask is kwargs["attention_mask"]
            and self.rope is kwargs["freqs_cis"]
        ):
            raise _Retry("encoder input changed")
        self.next += 1
        keep = self.keep
        if self.saved is None:
            out, (k, v, _) = original(**{**kwargs, "past_key_value": []})
            if index == START:
                self.first = _cpu(out[:, :keep])
            self.blocks.append((_cpu(k[:, :, :keep]), _cpu(v[:, :, :keep])))
            if index == DEPTH - 1:
                self.captured = _State(
                    self.signature, tuple(self.blocks), self.first, _cpu(out[:, :keep])
                )
            return out, None

        x = kwargs["x"]
        kv = self.saved.keys_values[index - START]
        tail = _suffix(self.ops, original, kwargs, keep, kv)
        check_all = os.getenv("Q21_CHECK_SUFFIX") == "1"
        if index == START or check_all:
            baseline, _ = original(**{**kwargs, "x": x.clone()})
            if index == START and not _same(_cpu(baseline[:, :keep]), self.saved.first):
                raise _Retry("prefix mismatch")
            if not _same(baseline[:, keep:], tail):
                raise _Retry("suffix mismatch")
            if check_all:
                if index == DEPTH - 1 and not _same(_cpu(baseline[:, :keep]), self.saved.final):
                    raise _Retry("final prefix mismatch")
                x[:, :keep].copy_(baseline[:, :keep])
        x[:, keep:].copy_(tail)
        if index == DEPTH - 1:
            x[:, :keep].copy_(self.saved.final)
        return x, None

    def run(self, layers, invoke):
        installed = []
        try:
            for i in range(START, DEPTH):
                layer = layers[i]
                wrapper = partial(self.block, i, layer.forward)
                layer.forward = wrapper
                installed.append((layer, wrapper))
            output = invoke()
            if self.entries is not None:
                if self.next != DEPTH or reload_cache.current(self.clip) is not self.entries:
                    raise _Retry("incomplete or invalidated encode")
                if self.saved is None:
                    self.entries["causal"] = self.captured
                    LOG.info("[Q21] Stored %d causal image rows in RAM", self.keep)
                else:
                    LOG.info("[Q21] Verified and reused %d causal image rows", self.keep)
            return output
        finally:
            for layer, wrapper in installed:
                if vars(layer).get("forward") is wrapper:
                    del layer.forward


def encode_positive(clip, ops, invoke):
    """Only called inside fast_clip, with verified upstream source digests."""
    if (
        os.getenv("Q21_CAUSAL", "1") != "1"
        or os.getenv("Q21_RELOAD_CACHE") != "1"
        or not ops.accelerate
        or ops.suffix is not None
    ):
        return invoke()
    try:
        from comfy.text_encoders.llama import TransformerBlock

        enc = clip.cond_stage_model.qwen3vl_8b
        layers = enc.transformer.model.layers
        supported = (
            len(layers) == DEPTH
            and len(enc.transformer.visual.deepstack_visual_indexes) == START
            and all(type(layer) is TransformerBlock for layer in layers)
            and not any("forward" in vars(m) for m in enc.transformer.model.modules())
        )
    except (AttributeError, ImportError, TypeError):
        supported = False
    if supported:
        try:
            return _Pass(clip, ops).run(layers, invoke)
        except _Retry as exc:
            LOG.warning("[Q21] Repeating complete positive encode: %s", exc)
    return invoke()
