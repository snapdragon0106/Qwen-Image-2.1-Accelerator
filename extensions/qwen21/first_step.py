"""Keep only the initial unconditional prediction, scoped to one ComfyUI executor.

The noisy latent, timestep, actual conditioning and reference must match exactly.
The first call of every positive branch and all later steps still run normally.
An empty native prefix on step two is populated by the model in the usual way.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import logging
import os
from weakref import WeakKeyDictionary

import torch

from . import reload_cache
from .prefix import verified_module

LOG = logging.getLogger("qwen21")
OWNER = ContextVar("q21_workflow_owner", default=None)
_store = WeakKeyDictionary()
_ERRORS = (
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    ImportError,
    OSError,
    MemoryError,
    BufferError,
    KeyError,
)
_OPTION_KEYS = frozenset(
    (
        "callbacks",
        "cond_or_uncond",
        "optimized_attention_override",
        "prefetch_dynamic_vbars",
        "qwen_image21_cache",
        "sample_sigmas",
        "sigmas",
        "uuids",
        "wrappers",
    )
)
_CLASSES = {"Q8_0": 229, "BF16": 3, None: 65}


def _weights(net):
    """Capture only read-only CPU tensor views before a concurrent native upload."""
    weights = {}
    kinds = dict.fromkeys(_CLASSES, 0)
    for name, t in (*net.named_parameters(), *net.named_buffers()):
        if t.device.type != "cpu" or getattr(t, "patches", None):
            raise ValueError("patched or partially resident weights")
        kind = getattr(getattr(t, "tensor_type", None), "name", None)
        if kind is None:
            if type(t) is not torch.nn.Parameter or t.dtype != torch.bfloat16:
                raise ValueError("unknown parameter")
            value = t.detach()
        elif kind in kinds and type(t).__name__ == "GGMLTensor" and t.dtype == torch.uint8:
            value = t.as_subclass(torch.Tensor).detach()
        else:
            raise ValueError("unknown quantization")
        kinds[kind] += 1
        weights[repr((name, kind, tuple(t.shape)))] = value
    if kinds != _CLASSES:
        raise ValueError("unexpected UC Q8 state")
    return weights


def _ready(patcher, net):
    q = verified_module()
    if not (
        q
        and type(net) is q.QwenImage21Transformer2DModel
        and type(patcher).__name__ == "GGUFModelPatcher"
        and not patcher.is_dynamic()
        and "_forward" not in vars(net)
        and net._forward.__code__.co_filename == q.__file__
        and net.forward.__code__.co_filename == q.__file__
        and not any(
            getattr(patcher, k, None)
            for k in (
                "patches",
                "hook_patches",
                "object_patches",
                "injections",
                "current_hooks",
                "forced_hooks",
                "weight_wrapper_patches",
            )
        )
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and patcher.model_options
        in (
            {"transformer_options": {"qwen_image21_cache": {"device": "cpu", "dtype": "default"}}},
            {"transformer_options": {}},
        )
    ):
        return False
    return not any(
        m.training or m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
        for m in net.modules()
    )


def _key(t):
    a = t.detach().contiguous().view(torch.uint8).cpu()
    return t.dtype, t.device, tuple(t.shape), t.stride(), hashlib.sha256(a.numpy()).digest()


def _input(args, kwargs, layouts):
    if len(args) != 6 or (kwargs and (kwargs.keys() != {"control"} or kwargs["control"] is not None)):
        return None
    x, t, context, refs, slots, opts = args
    if not (
        torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and isinstance(opts, dict)
        and opts.keys() <= _OPTION_KEYS
        and opts.get("cond_or_uncond") == [1]
        and opts.get("optimized_attention_override") == layouts.attention
        and not opts.get("callbacks")
        and not opts.get("wrappers")
    ):
        return None
    text = layouts.text_wave and refs is None and slots is None
    if text:
        if "qwen_image21_cache" in opts:
            return None
        inputs = (x, t, context)
    elif (
        not layouts.text_wave
        and opts.get("qwen_image21_cache") == {"device": "cpu", "dtype": "default"}
        and isinstance(refs, (tuple, list))
        and len(refs) == 1
        and slots == [8]
    ):
        inputs = (x, t, context, refs[0])
    else:
        return None
    if not (
        all(
            type(v) is torch.Tensor
            and v.is_cuda
            and v.device == x.device
            and not v.is_neg()
            and not v.is_conj()
            and v.layout == torch.strided
            for v in inputs
        )
        and (
            x.shape == (1, 64, 64, 64) if text else x.shape == refs[0].shape and x.dtype == refs[0].dtype
        )
        and tuple(x.shape) in ((1, 64, 86, 48), (1, 64, 48, 86), (1, 64, 64, 64), (1, 64, 48, 48))
        and x.dtype == context.dtype == torch.bfloat16
        and t.dtype == torch.float32
        and t.numel() == 1
        and context.shape == (1, 9 if text else 15, 4096)
    ):
        return None
    return (
        tuple(_key(v) for v in inputs),
        () if text else tuple(slots),
        torch.are_deterministic_algorithms_enabled(),
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
    )


@dataclass(frozen=True)
class _Entry:
    key: tuple
    value: torch.Tensor


def _result(out, x):
    return (
        type(out) is torch.Tensor
        and out.device == x.device
        and out.dtype == x.dtype
        and out.shape == x.shape
    )


class _Probe:
    def __init__(self, layouts, future, previous):
        self.layouts = layouts
        self.future = future
        self.previous = previous
        self.entries = 0
        self.next = None

    def call(self, original, *args, **kwargs):
        self.entries += 1
        if self.entries != 2:
            return original(*args, **kwargs)
        try:
            data = _input(args, kwargs, self.layouts)
            if data is not None:
                key = self.future.result(), data
            if data is not None and self.previous is not None and self.previous.key == key:
                hit = self.previous.value.to(args[0].device)
                if _result(hit, args[0]):
                    self.next = self.previous
                    LOG.info("[Q21] Reused matching first negative prediction")
                    return hit
        except _ERRORS as e:
            LOG.info("[Q21] Initial prediction unavailable: %s", e)
            return original(*args, **kwargs)
        out = original(*args, **kwargs)
        if data is None:
            return out
        try:
            if _result(out, args[0]):
                self.next = _Entry(key, out.detach().to(device="cpu", copy=True))
                LOG.info("[Q21] Retained initial negative prediction, %.1f KiB", out.nbytes / 1024)
        except _ERRORS:
            LOG.debug("[Q21] Could not retain initial prediction")
        return out


@contextmanager
def reuse(patcher, layouts, enabled):
    owner = OWNER.get()
    if not (
        enabled
        and owner is not None
        and os.getenv("Q21_RELOAD_CACHE") == "1"
        and os.getenv("Q21_NEGATIVE_CACHE") == "1"
        and os.getenv("Q21_FIRST_STEP", "1") == "1"
    ):
        yield
        return
    pool = None
    try:
        net = patcher.model.diffusion_model
        previous = _store.pop(owner, None)
        if _ready(patcher, net):
            weights = _weights(net)
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Q21-verify")
            trial = _Probe(layouts, pool.submit(reload_cache.fingerprint, weights), previous)
            del weights
    except _ERRORS as exc:
        if pool is not None:
            pool.shutdown()
        pool = None
        LOG.info("[Q21] First-step verification skipped: %s", exc)
    if pool is None:
        yield
        return
    original = net._forward

    @wraps(original)
    def run(*a, **kw):
        return trial.call(original, *a, **kw)

    try:
        net._forward = run
        yield
        if trial.next is not None and vars(net).get("_forward") is run:
            _store[owner] = trial.next
    finally:
        if vars(net).get("_forward") is run:
            del net._forward
        pool.shutdown()
