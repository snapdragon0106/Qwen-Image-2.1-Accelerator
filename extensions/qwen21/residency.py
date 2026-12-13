"""Limit denoiser weights on the accelerator using ComfyUI's native offloader."""

from contextlib import contextmanager
from functools import wraps
import inspect
import logging
import math
import os

GIB = 1024**3
LOG = logging.getLogger("qwen21")


def choose_limit(setting, total, size, profiled, *, external=None, reference=True, guided=False):
    """The budget covers resident weights only, excluding activations and the VAE."""
    if setting == "auto":
        if not profiled or not 15 * GIB <= total <= 17 * GIB or size < 6 * GIB:
            return None
        # Windows ROCm can report memory held by other applications as free.
        # Leave headroom for attention, reference tokens, VAE and ROCm buffers.
        budget = 8704 * 1024**2
        if external is not None:
            # The counter already includes ROCm memory outside the PyTorch pool.
            scratch = int((3.5 if reference else 1.75) * GIB)
            if reference and guided:
                # Separate positive and negative prefixes can occupy over 2 GiB
                # each for a 1024 reference. Keep the native cache precision.
                scratch = 6 * GIB
            budget = max(GIB, min(budget, total - external - scratch))
        return budget if size > budget else None
    value = float(setting)
    if not math.isfinite(value) or value < 0 or (value and value * GIB < 1):
        raise ValueError("Q21_RESIDENT_GIB must be auto, 0 or a positive GiB value")
    if not value or value >= min(size, total) / GIB:
        return None
    return int(value * GIB)


def external_usage(model):
    try:
        import torch
        from .win_memory import dedicated_usage

        if torch.cuda.device_count() != 1:
            return None
        used = dedicated_usage()
        if used is not None:
            other = max(0, used - torch.cuda.memory_reserved(model.load_device))
            LOG.info("[Q21] Estimated VRAM outside PyTorch %.1f MiB", other / 2**20)
            return other
    except (AttributeError, ImportError, RuntimeError, OSError, TypeError, ValueError) as exc:
        LOG.debug("[Q21] No VRAM counters: %s", exc)
    return None


def encoder_limit(total, external):
    """Avoid spilling an 8.1 GiB visual encoder into shared graphics memory."""
    if not 15 * GIB <= total <= 17 * GIB or external is None:
        return None
    remaining = total - external
    if remaining >= 12 * GIB:
        return None
    return max(4 * GIB, min(7 * GIB, remaining - 3 * GIB))


def guided_encoder_limit(patcher):
    if os.getenv("Q21_ENCODER_BUDGET") == "0" or os.getenv("Q21_RESIDENT_GIB") == "0":
        return None
    try:
        import comfy.model_management as mm

        if patcher.model_size() < 8 * GIB or patcher.is_dynamic():
            return None
        return encoder_limit(mm.get_total_memory(patcher.load_device), external_usage(patcher))
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError):
        return None


def model_limit(model, profiled, reference=True, *, guided=False):
    setting = os.getenv("Q21_RESIDENT_GIB", "auto")
    if setting == "0" or (setting == "auto" and not profiled):
        return None
    try:
        import comfy.model_management as mm

        if (
            type(model).__name__ != "GGUFModelPatcher"
            or model.is_dynamic()
            or model.load_device.type not in ("cuda", "xpu")
            or model.offload_device.type != "cpu"
            or model.forced_hooks
            or model.current_hooks
            or model.weight_wrapper_patches
            or model.injections
            or tuple(inspect.signature(model.partially_load).parameters)
            != ("device_to", "extra_memory", "force_patch_weights")
        ):
            return None
        total, size = mm.get_total_memory(model.load_device), model.model_size()
        external = None
        if profiled and setting == "auto" and 15 * GIB <= total <= 17 * GIB and size >= 6 * GIB:
            external = external_usage(model)
        return choose_limit(
            setting, total, size, profiled, external=external, reference=reference, guided=guided
        )
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        LOG.warning("[Q21] Using ComfyUI's default memory policy: %s", exc)
        return None


@contextmanager
def limit_weights(model, limit, *, label="Denoiser"):
    """Scope the cap to one sample. Preserve smaller budgets and eviction requests."""
    if limit is None or "partially_load" in vars(model):
        yield
        return
    original = model.partially_load

    @wraps(original)
    def bounded(device_to, extra_memory=0, force_patch_weights=False):
        if device_to == model.load_device:
            extra_memory = min(extra_memory, limit - model.loaded_size())
        result = original(device_to, extra_memory, force_patch_weights=force_patch_weights)
        if device_to == model.load_device:
            LOG.info(
                "[Q21] %s weights %.1f MiB resident (budget %.1f MiB)",
                label,
                model.loaded_size() / 2**20,
                limit / 2**20,
            )
        return result

    model.partially_load = bounded
    try:
        yield
    finally:
        if vars(model).get("partially_load") is bounded:
            del model.partially_load
