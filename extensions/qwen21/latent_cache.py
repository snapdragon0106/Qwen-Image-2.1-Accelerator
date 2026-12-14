"""One exact, CPU-only reference latent per live stock Qwen 2.1 VAE."""

from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
from weakref import WeakKeyDictionary, ref

import torch


LOG = logging.getLogger("qwen21")
_entries = WeakKeyDictionary()
_ERRORS = (ImportError, AttributeError, TypeError, RuntimeError, ValueError, MemoryError, OSError)


@lru_cache(maxsize=1)
def _known_sources(root):
    # Only the 4D WanVAE path returns the mean directly without sampling.
    sources = {
        "sd.py": "99ac1b53d523c2295acd036af3550d0dc07f3df7b87729380813ad8003778556",
        "ldm/wan/vae2_2.py": "a211180534d08b9cdc487697f151333d710d74bff145754c815c30a7816fff41",
        "ldm/wan/vae.py": "b18fdd6d95d9c7093fbc8f2c831dfb36322aa1951c2dd17d32733dac53d689e4",
    }
    return all(
        hashlib.sha256((root / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
        for path, digest in sources.items()
    )


def _stock(vae):
    import comfy.sd as sd
    from comfy.ldm.wan.vae2_2 import WanVAE
    from comfy.model_patcher import ModelPatcher

    return (
        type(vae) is sd.VAE
        and type(vae.first_stage_model) is WanVAE
        and type(vae.patcher) is ModelPatcher
        and torch.__version__ == "2.9.1+rocm7.2.1"
        and _known_sources(Path(sd.__file__).parent)
    )


def _key(vae, pixels):
    if (
        type(pixels) is not torch.Tensor
        or pixels.device.type != "cpu"
        or pixels.layout != torch.strided
        or pixels.dtype != torch.float32
        or pixels.ndim != 4
        or pixels.shape[0] != 1
        or pixels.shape[-1] not in (3, 4)
        or pixels.shape[1] % 32
        or pixels.shape[2] % 32
        or not 0 < pixels.nbytes <= 64 << 20
        or pixels.is_neg()
        or not torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled("cuda")
        or not _stock(vae)
    ):
        return None
    p, model = vae.patcher, vae.first_stage_model
    if (
        vae.latent_dim != 2
        or vae.latent_channels != 64
        or vae.downscale_ratio != 16
        or vae.output_channels != 4
        or vae.extra_1d_channel is not None
        or vae.handles_tiling
        or vae.format_encoded is not None
        or vae.output_device.type != "cpu"
        or vae.vae_dtype != torch.bfloat16
        or vae.vae_output_dtype() != torch.float32
        or vae.device.type != "cuda"
        or vae.device != p.load_device
        or p.model is not model
        or p.patches_uuid is None
        or p.patches
        or p.object_patches
        or p.hook_patches
        or p.forced_hooks
        or p.current_hooks
        or p.weight_wrapper_patches
        or p.injections
        or any(p.callbacks.values())
        or any(p.wrappers.values())
        or "encode" in vars(model)
        or {"encode", "encode_tiled_", "vae_encode_crop_pixels"} & vars(vae).keys()
        or any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    ):
        return None
    # The vision tower composites alpha over white. Hash the original, resized
    # input here, since the VAE also sees RGB values behind transparent pixels.
    digest = hashlib.sha256(pixels.detach().contiguous().view(torch.uint8).numpy()).digest()
    return (
        ref(model),
        ref(p),
        p.patches_uuid,
        vae.device,
        ref(vae.process_input),
        vae.crop_input,
        vae.pad_channel_value,
        pixels.shape,
        pixels.stride(),
        digest,
        torch.backends.cudnn.enabled,
        torch.are_deterministic_algorithms_enabled(),
        torch.get_float32_matmul_precision(),
    )


class _ReferenceVAE:
    """Local proxy so a tiled OOM retry is never recorded as a full encode."""

    def __init__(self, vae):
        self.vae = vae
        self.tiled = False

    def __getattr__(self, name):
        return getattr(self.vae, name)

    def encode_tiled_(self, *args, **kwargs):
        self.tiled = True
        return self.vae.encode_tiled_(*args, **kwargs)

    def encode(self, pixels):
        vae = self.vae
        try:
            key = _key(vae, pixels)
            entry = _entries.get(vae)
            if key is not None and entry is not None and key == entry[0]:
                result = entry[1].clone()
                LOG.info("[Q21] Reference latent cache hit")
                return result
        except _ERRORS:
            LOG.debug("[Q21] Could not check reference latent", exc_info=True)
            key = None
        if key is None:
            return vae.encode(pixels)
        result = type(vae).encode(self, pixels)
        try:
            if (
                not self.tiled
                and type(result) is torch.Tensor
                and result.device.type == "cpu"
                and result.dtype == torch.float32
                and result.shape == (1, 64, pixels.shape[1] // 16, pixels.shape[2] // 16)
                and result.is_contiguous()
                and result.nbytes <= 8 << 20
                and key == _key(vae, pixels)
            ):
                _entries[vae] = key, result.clone()
                LOG.info("[Q21] Reference latent cache stored")
        except _ERRORS:
            LOG.debug("[Q21] Could not cache reference latent")
        return result


def reference_vae(vae, images):
    if os.getenv("Q21_LATENT_CACHE") == "1" and os.getenv("Q21_REFERENCE") != "0" and len(images) == 1:
        return _ReferenceVAE(vae)
    return vae
