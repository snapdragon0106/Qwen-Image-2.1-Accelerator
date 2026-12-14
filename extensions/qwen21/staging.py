"""Avoid round trips for read-only parts of the stock Qwen 2.1 encoder."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path


LOG = logging.getLogger("qwen21")


@lru_cache(maxsize=1)
def _known_comfy(root):
    # Skipping a module depends on which parts forward() reads. Reusing the
    # original parameter depends on _quantized_apply replacing it on .to().
    sources = {
        "text_encoders/qwen_image21.py": "c64016aa703f913859c9afb7efe5d1e5120c8fa2820f9f7acc00792987d39136",
        "text_encoders/qwen3vl.py": "86c9edf603f53fa0c6bab43ce6ec3d908948c50a7060fc706f8481585d7ea890",
        "text_encoders/qwen35.py": "88adfaabb76b135ca520bb8858fbd4bc7bc624738fd6db45a33393c316223599",
        "text_encoders/qwen_vl.py": "b56da194e3488f73b1511d4d7d37e1b5f9fa76d1ff4c01d08e6df3cf2aa18c39",
        "text_encoders/llama.py": "630a9d0f66448ae1b8de53041fde7dc2c4df1e7a16f29fab8ed6c9bb44ff7fdd",
        "model_patcher.py": "7edc88d9eae6a88637625d257dc73684cfc012a29446bf88e70d22e3a6be3994",
        "ops.py": "a0b8c7f32a146b383a795363bef35e480ffa84b5b3e9c9503f323b1446876f45",
    }
    return all(
        hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
        for name, digest in sources.items()
    )


def _supported(clip):
    try:
        model = clip.cond_stage_model
        if os.name != "nt" or type(model).__name__ != "QwenImage21TEModel_":
            return False
        import torch
        import comfy.model_patcher as mp

        p = clip.patcher
        if (
            not torch.version.hip
            or not torch.is_inference_mode_enabled()
            or type(p) is not mp.ModelPatcher
            or p.model is not model
            or type(model).__module__ != "comfy.text_encoders.qwen_image21"
            or p.load_device.type != "cuda"
            or p.offload_device.type != "cpu"
            or p.loaded_size()
            or p.patches
            or p.hook_patches
            or p.forced_hooks
            or p.current_hooks
            or p.weight_wrapper_patches
            or p.injections
            or p.backup
            or p.pinned
            or p.object_patches != {"manual_cast_dtype": torch.float32}
            or any(p.callbacks.values())
            or any(p.wrappers.values())
            or torch.cuda.get_device_properties(p.load_device).gcnArchName.split(":")[0] != "gfx1200"
        ):
            return False
        tf = model.qwen3vl_8b.transformer
        return (
            tf.model_type == "qwen3vl_8b"
            and tf.visual is not None
            and _known_comfy(Path(mp.__file__).parent)
            and all(t.device.type == "cpu" for t in model.parameters())
            and all(t.device.type == "cpu" for t in model.buffers())
            and not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
        )
    except (ImportError, AttributeError, OSError, TypeError, RuntimeError):
        return False


def _can_reuse(*, mapped_only=False):
    if os.environ.get("Q21_CLIP_REUSE") == "0":
        return False
    try:
        from importlib.metadata import version

        import psutil

        if version("torch") != "2.9.1+rocm7.2.1" or version("comfy-kitchen") != "0.2.37":
            return False
        # Keep references to existing CPU pages only. Don't clone large tensors
        # or pin their memory, so the OS can still evict file-backed pages.
        return mapped_only or psutil.virtual_memory().available >= 3 * 1024**3
    except (ImportError, OSError):
        return False


def release_vae(mm, clip, vae):
    """Reference latents are complete by the time positive encoding starts."""
    patcher = getattr(vae, "patcher", None)
    if (
        patcher is not None
        and getattr(patcher, "load_device", None) == clip.patcher.load_device
        and getattr(getattr(patcher, "offload_device", None), "type", None) == "cpu"
        and callable(getattr(patcher, "loaded_size", None))
        and patcher.loaded_size() > 0
    ):
        mm.unload_model_and_clones(patcher)
        LOG.info("[Q21] Released reference VAE before CLIP")


@contextmanager
def fast_clip(clip, has_images, *, weight_name=None):
    """Run inside stage_models, immediately before its unconditional unload."""
    if not _supported(clip):
        yield False
        return

    model = clip.cond_stage_model
    tf = model.qwen3vl_8b.transformer
    clip.patcher.model_size()  # Cache the full size before hiding either branch.
    unused = []
    if not has_images:
        unused.append((tf, "visual", tf.visual))
    if getattr(tf.model, "lm_head", None) is not None:
        unused.append((tf.model, "lm_head", tf.model.lm_head))
    skipped = sum(t.nbytes for _, _, branch in unused for t in branch.state_dict().values())
    saved = []
    try:
        for parent, name, _ in unused:
            setattr(parent, name, None)
        normal = _can_reuse()
        mapped = None
        if (
            not normal
            and weight_name == "qwen-image-2.1-UC-Q8_0.gguf"
            and os.getenv("Q21_MAPPED_CLIP", "1") == "1"
            and _can_reuse(mapped_only=True)
        ):
            # If RAM is tight, keep views of the already mapped weights only.
            # Copying ~6 GiB from VRAM to fresh private host buffers on unload
            # is considerably more expensive, especially near the commit limit.
            from .win_memory import mapped_pages

            mapped = mapped_pages()
        if normal or mapped is not None:
            for layer in tf.model.modules():
                w = layer._parameters.get("weight")
                if (
                    getattr(layer, "quant_format", None) == "int8_tensorwise"
                    and type(w).__name__ == "QuantizedTensor"
                    and not w.requires_grad
                    and getattr(w, "_qdata", None) is not None
                    and (normal or mapped(w._qdata))
                ):
                    saved.append((layer, w))
        LOG.info("[Q21] CLIP omitted %.1f MiB, CPU weights retained: %d", skipped / 2**20, len(saved))
        if os.getenv("Q21_READ_AHEAD") != "0":
            from . import prefetch

            import torch

            # Only opt in for the direct UC path. The worker owns its
            # original CPU storages through upload, including on interruption.
            q8 = weight_name == "qwen-image-2.1-UC-Q8_0.gguf"
            uc_text = (
                weight_name == "qwen-image-2.1-UC-Q4_K_M.gguf"
                or (q8 and os.getenv("Q21_Q8_UPLOAD", "1") == "1")
            ) and os.getenv("Q21_TEXT_UPLOAD", "1") == "1"
            if (
                (has_images or uc_text)
                and torch.__version__ == "2.9.1+rocm7.2.1"
                and os.getenv("Q21_UPLOAD_HINT", "1") == "1"
            ):
                with prefetch.upload_hint(model, True, label="Encoder", parallel=q8) as started:
                    # Preserve the synchronous text hint if RAM is too tight for a worker.
                    if not has_images and not started:
                        prefetch.request(model)
                    yield True
                return
            prefetch.request(model)
        yield True
    finally:
        for parent, name, branch in unused:
            setattr(parent, name, branch)
        if saved and not model.model_lowvram:
            reused = 0
            for layer, cpu in saved:
                current = layer._parameters.get("weight")
                if (
                    type(current) is type(cpu)
                    and current.device.type == "cuda"
                    and cpu.device.type == "cpu"
                ):
                    layer._parameters["weight"] = cpu
                    reused += cpu._qdata.nbytes
            LOG.info("[Q21] CLIP restored %.1f MiB from original CPU tensors", reused / 2**20)
