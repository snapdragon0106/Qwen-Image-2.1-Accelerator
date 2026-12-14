"""Limit denoiser weights on the accelerator using ComfyUI's native offloader."""

from contextlib import contextmanager
from functools import wraps
import inspect
import logging
import math
import os
from . import omni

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
    # Driver allocations can grow by more than 2 GiB after this first
    # measurement. Keep room for both those allocations and the FP32 workspace.
    scratch = 3 * GIB
    if remaining < 11 * GIB and os.getenv("Q21_ENCODER_HEADROOM", "1") == "1":
        scratch = 4 * GIB
    return max(4 * GIB, min(7 * GIB, remaining - scratch))


def guided_encoder_limit(patcher, *, reuse=False, turbo=False, replay=False, direct_uc=False):
    if os.getenv("Q21_ENCODER_BUDGET") == "0" or os.getenv("Q21_RESIDENT_GIB") == "0":
        return None
    try:
        import comfy.model_management as mm

        if patcher.model_size() < 8 * GIB or patcher.is_dynamic():
            return None
        total = mm.get_total_memory(patcher.load_device)
        external = omni.with_adapter(external_usage(patcher), turbo)
        if direct_uc and not turbo and fit_encoder(total, external, patcher.model_size(), replay):
            LOG.info("[Q21] Full Q8 encoder budget within dedicated memory")
            return None
        if reuse:
            LOG.info("[Q21] Encoder including unused head: %.1f MiB", patcher.model_size() / 2**20)
        if reuse and can_restore_full(total, external, patcher.model_size(), replay=replay):
            LOG.info("[Q21] Retaining native encoder budget for a reference reuse candidate")
            return None
        return encoder_limit(total, external)
    except (ImportError, AttributeError, TypeError, RuntimeError, ValueError):
        return None


def fit_encoder(total, external, size, replay):
    # The verified encoder temporarily hides its unused 594 MiB head. Budget
    # for 8324 MiB of actual parameters, plus space for FP32 intermediates.
    # A replay hint can miss. Leave room for the vision tower in either case.
    return (
        os.getenv("Q21_COMPACT_Q8", "1") == "1"
        and os.getenv("Q21_FIT_Q8", "1") == "1"
        and 15 * GIB <= total <= 17 * GIB
        and external is not None
        and 8917 << 20 <= size < 8918 << 20
        and total - external >= (10560 if replay else 10752) << 20
    )


def can_restore_full(total, external, size, *, replay=False):
    # A vision hit avoids the vision tower's intermediate buffers. The hint can
    # precede weight verification, so leave headroom for a cold fallback too.
    # After omitting the 594 MiB language head, 11 GiB leaves over 2.8 GiB free.
    # Never raise ComfyUI's own allocation limit or relax any cache identity check.
    floor = 11264 if replay and os.getenv("Q21_FIT_Q8", "1") == "1" else 11776
    return (
        15 * GIB <= total <= 17 * GIB
        and external is not None
        and 8900 * 2**20 <= size <= 8920 * 2**20
        and total - external >= floor * 2**20
    )


def model_limit(model, profiled, reference=True, *, guided=False, turbo=False):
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
            or (not omni.verified_injection(model) if turbo else bool(model.injections))
            or tuple(inspect.signature(model.partially_load).parameters)
            != ("device_to", "extra_memory", "force_patch_weights")
        ):
            return None
        total, size = mm.get_total_memory(model.load_device), model.model_size()
        external = None
        if profiled and setting == "auto" and 15 * GIB <= total <= 17 * GIB and size >= 6 * GIB:
            external = omni.with_adapter(external_usage(model), turbo)
            if turbo:
                LOG.info("[Q21] Reserved 768 MiB for 224 Omni bypass adapters and scratch")
        return choose_limit(
            setting, total, size, profiled, external=external, reference=reference, guided=guided
        )
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
        LOG.warning("[Q21] Using ComfyUI's default memory policy: %s", exc)
        return None


def host_ready(cache_bytes, *, direct_uc=False):
    """Leave ComfyUI's RAM headroom intact even after allocating both BF16 slots."""
    from comfy import memory_management, system_memory

    from .prefix import verified_module

    if verified_module() is None:
        return False
    reserve = max(2 * GIB, memory_management.RAM_CACHE_HEADROOM // 2)
    target = cache_bytes + reserve + GIB
    # The 7.2 GiB UC file is paged in *after* this measurement. A free
    # 7-8 GiB now can become < 1 GiB on the next encode if ComfyUI keeps
    # CLIP alive. Ask the native cache to leave upload space, but still
    # allow native host slots when only our original minimum can be met.
    preferred = target
    if direct_uc and os.getenv("Q21_UPLOAD_HEADROOM", "1") == "1":
        preferred = max(target, cache_bytes + 8 * GIB)
    available = system_memory.virtual_memory_available()
    LOG.info(
        "[Q21] Host RAM available %.0f MiB, prefix needs %.0f MiB (%.0f MiB with headroom)",
        available / 2**20,
        cache_bytes / 2**20,
        target / 2**20,
    )
    if available >= preferred:
        return True
    release = getattr(memory_management, "extra_ram_release", None)
    if (
        callable(release)
        and callable(getattr(memory_management, "extra_ram_release_callback", None))
        and os.getenv("Q21_RAM_RETRY", "1") == "1"
    ):
        import gc

        # At KSampler entry the encoder is finished. ComfyUI retains pending
        # graph dependencies independently of its reusable node outputs.
        for active in (False, True):
            release(preferred, free_active=active)
            if active:
                gc.collect()
            # Eviction estimates do not include all of CLIP's backing storage.
            available = system_memory.virtual_memory_available()
            LOG.info(
                "[Q21] RAM after %s cache release %.0f MiB",
                "current" if active else "inactive",
                available / 2**20,
            )
            if available >= preferred:
                return True
    if available >= target:
        return True
    LOG.info("[Q21] Keeping original prefix placement: insufficient host RAM")
    return False


def prefix_bytes(base, args, *, region=False):
    """Recognize the stock sampler's two single-image conditioning lists."""
    import torch

    sampler = "er_sde" if omni.ACTIVE.get() == "standard" else "euler"
    if len(args) != 8 or args[2] <= 1 or args[3:5] != (sampler, "simple"):
        return None
    if base.get_dtype_inference() is not torch.bfloat16:
        return None
    diffusion = base.diffusion_model
    blocks = diffusion.transformer_blocks
    if len(blocks) != 32 or diffusion.inner_dim != 4096:
        return None
    if blocks[0].attn.to_q.weight.tensor_type.name != "Q8_0":
        return None
    shape = args[7]["samples"].shape
    if len(shape) != 4 or shape[:2] != (1, 64):
        return None
    if shape[2] * shape[3] not in (4096, 4128) and not (region and shape[2:] == (48, 48)):
        return None
    lengths = []
    for branch in args[5:7]:
        if len(branch) != 1:
            return None
        text, metadata = branch[0]
        refs = metadata["reference_latents"]
        if len(refs) != 1 or refs[0].shape != shape:
            return None
        if len(text.shape) != 3 or text.shape[0] != 1 or not 1 <= text.shape[1] <= 512:
            return None
        lengths.append(text.shape[1])
    # Equal lengths may be batched together depending on available VRAM.
    # Leave that decision and the original arithmetic shapes untouched.
    if lengths[0] == lengths[1]:
        return None
    tokens = 2 * shape[2] * shape[3] + sum(lengths)
    # K and V, two bytes per element. No change to the native cache dtype.
    return tokens * len(blocks) * diffusion.inner_dim * 2 * 2


@contextmanager
def sampling_budget(model, limit, args, *, direct_uc=False):
    """Use ComfyUI's own host cache and staging buffers only on a verified guided path."""
    key = "qwen_image21_cache"
    settings = getattr(model, "model_options", None)
    options = settings.get("transformer_options") if isinstance(settings, dict) else None
    # A 2 GiB cutoff made a few MiB of desktop VRAM decide whether both
    # 2 GiB prefixes competed with the model on the GPU. At 1.5 GiB we still
    # have 7.5 GiB usable (the guided limit subtracts 6 GiB before this).
    minimum = 1536 << 20 if os.getenv("Q21_HOST_PRESSURE", "1") == "1" else 2 * GIB
    enabled = (
        limit is not None
        and minimum <= limit < 6 * GIB
        and os.getenv("Q21_RESIDENT_GIB", "auto") == "auto"
        and os.getenv("Q21_HOST_PREFIX", "1") == "1"
        and os.getenv("Q21_PREFIX") != "0"
        and os.getenv("Q21_REFERENCE") != "0"
        and isinstance(options, dict)
        and key not in options
        and "optimized_attention_override" not in options
    )
    try:
        size = prefix_bytes(model.model, args, region=direct_uc) if enabled else None
        use_host = size is not None and host_ready(size, direct_uc=direct_uc)
    except (
        AttributeError,
        ImportError,
        IndexError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        use_host = False
    if not use_host:
        yield limit
        return

    # The guided limit reserves 6 GiB for activations and both K/V slots.
    # With both slots in RAM, normally retain 4 GiB for scratch and staging.
    # A 7.5 GiB ceiling can fit the whole Q8_0 denoiser on an idle 16 GiB card.
    ceiling_mib = 7680 if os.getenv("Q21_HOST_WEIGHTS", "1") == "1" else 4608
    budget = min(limit + 2 * GIB, ceiling_mib * 2**20)
    # Only the exact UC Q8 route with two host slots can use the smaller
    # reserve. Leave 3200 MiB for scratch. The post-load counter independently
    # gates both local K/V layers and transfer buffers.
    floor = 6472 if os.getenv("Q21_COMPACT_Q8", "1") == "1" else 6984
    if direct_uc and floor << 20 <= budget < 7368 << 20 and os.getenv("Q21_FIT_Q8", "1") == "1":
        LOG.info("[Q21] Completing UC Q8 residency from %.1f MiB", budget / 2**20)
        budget = 7368 << 20
    policy = {"device": "cpu", "dtype": "default"}
    options[key] = policy
    try:
        LOG.info("[Q21] Native host prefix cache, unchanged precision")
        if os.getenv("Q21_GPU_PREFIX", "1") == "1" and (
            budget >= 7368 * 2**20 or os.getenv("Q21_HOST_STREAM", "1") == "1"
        ):
            from .window import tiered_prefix

            with tiered_prefix(model, allow_layers=budget >= 7368 * 2**20):
                yield budget
        else:
            yield budget
    finally:
        if options.get(key) is policy:
            del options[key]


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


def local_layers(block_bytes, free):
    if not free or block_bytes <= 0:
        return 0
    return max(0, min(10, (free - 1536 * 2**20) // (2 * block_bytes)))
