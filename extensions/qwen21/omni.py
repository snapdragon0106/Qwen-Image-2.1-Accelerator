"""Recognize only the local Omni Q8_0 graphs. Never merge or replace LoRA weights."""

from contextvars import ContextVar
from functools import lru_cache
import hashlib
import inspect
import os
from pathlib import Path

MODEL = "qwen-image-2.1-step90000-Q8_0.gguf"
ACTIVE = ContextVar("q21_omni", default=None)
_LORA = "LoraLoaderBypassModelOnly"
_SHIFT = "ModelSamplingFlux"


def with_adapter(external, turbo):
    # FP32 adapters (640 MiB) plus scratch space. An ejected bypass hook may
    # still own tensors that PyTorch reserved but ComfyUI doesn't count.
    return external + (768 << 20) if turbo and external is not None else external


def route(graph):
    """Validate the sampler chain before checking the shared direct-graph rules."""
    from .engine import direct_cfg

    if os.getenv("Q21_OMNI", "1") != "1":
        return None
    try:
        kinds = {}
        for key, node in graph.items():
            kinds.setdefault(node["class_type"], []).append(key)
        (sampler,) = kinds["KSampler"]
        (loader,) = kinds["UnetLoaderGGUF"]
        (clip,) = kinds["CLIPLoader"]
        (encoder,) = kinds["TextEncodeQwenImage21"]
        if (
            graph[loader]["inputs"] != {"unet_name": MODEL}
            or graph[clip]["inputs"]
            != {
                "clip_name": "qwen3vl_8b_int8_convrot.safetensors",
                "type": "qwen_image",
                "device": "default",
            }
            or graph[encoder]["inputs"]["resolution"] != 1024
            or len(kinds.get("LoadImage", [])) > 1
        ):
            return None
        inputs = graph[sampler]["inputs"]
        cfg, steps = inputs["cfg"], inputs["steps"]
        if (
            type(cfg) not in (int, float)
            or type(steps) is not int
            or type(inputs["denoise"]) not in (int, float)
            or inputs["denoise"] != 1
            or inputs["scheduler"] != "simple"
        ):
            return None
        projected = graph.copy()
        if steps in (4, 8) and cfg == 1 and inputs["sampler_name"] == "euler":
            (lora,) = kinds[_LORA]
            (shift,) = kinds[_SHIFT]
            if (
                inputs["model"] != [shift, 0]
                or type(graph[lora]["inputs"]["strength_model"]) not in (int, float)
                or graph[shift]["inputs"]
                != {
                    "model": [lora, 0],
                    "max_shift": 0.6935483870967742,
                    "base_shift": 0.5,
                    "width": 1024,
                    "height": 1024,
                }
                or graph[lora]["inputs"]
                != {
                    "model": [loader, 0],
                    "strength_model": 1.0,
                    "lora_name": f"chatrlabs-omni-turbo-{steps}step-fp32.safetensors",
                }
            ):
                return None
            del projected[lora], projected[shift]
            kind = "turbo"
        elif (
            steps == 35
            and cfg == 5
            and inputs["sampler_name"] == "er_sde"
            and inputs["model"] == [loader, 0]
        ):
            kind = "standard"
        else:
            return None
        # Validation only. ComfyUI executes the unmodified graph and original sampler.
        projected[sampler] = {
            "class_type": "KSampler",
            "inputs": dict(inputs, model=[loader, 0], sampler_name="euler"),
        }
        return kind if direct_cfg(projected) == cfg else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


@lru_cache(maxsize=4)
def _known_turbo(lora, flux):
    from comfy.weight_adapter import bypass
    import comfy.sd as sd

    for obj, digest in (
        (lora.load_lora_model_only, "c6d4fcd992248435066be075662a94984223b9ed9b7b53e9c66e1db047c8d080"),
        (flux.patch, "34c5065756d925791c7a238f084eefd5ff912e1e84976a2dbe94432deea8ffcc"),
        (bypass, "689de19c5cfda2a13568ae76c69f3b68d348fdb0e0f7d58e92ebc97468e55c09"),
        (sd, "99ac1b53d523c2295acd036af3550d0dc07f3df7b87729380813ad8003778556"),
    ):
        data = Path(inspect.getfile(obj)).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            return False
    return lora.__name__ == _LORA and flux.__name__ == _SHIFT


def verified_route(graph, nodes):
    selected = route(graph)
    if selected == "turbo":
        try:
            if not _known_turbo(nodes[_LORA], nodes[_SHIFT]):
                return None
        except (AttributeError, ImportError, KeyError, OSError, TypeError):
            return None
    return selected


def verified_injection(model):
    """Allow a VRAM cap only on the stock single manager with all 224 adapters."""
    try:
        if set(model.injections) != {"bypass_lora"}:
            return False
        (injection,) = model.injections["bypass_lora"]
        manager = inspect.getclosurevars(injection.inject).nonlocals["self"]
        from comfy.weight_adapter.bypass import BypassInjectionManager

        return (
            type(manager) is BypassInjectionManager
            and inspect.getclosurevars(injection.eject).nonlocals["self"] is manager
            and manager.get_hook_count() == 224
        )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError):
        return False
