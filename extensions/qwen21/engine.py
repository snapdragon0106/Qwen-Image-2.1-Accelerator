"""Scoped optimizations for the stock ComfyUI Qwen Image 2.1 pipeline."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
import hashlib
import inspect
import logging
import os
from pathlib import Path
from time import perf_counter
from . import omni

LOG = logging.getLogger("qwen21")
ENCODE = "TextEncodeQwenImage21"
DIRECT_CFG = ContextVar("qwen21_direct_cfg", default=None)
HAS_REFERENCE = ContextVar("qwen21_has_reference", default=True)
MODEL_WEIGHT = ContextVar("qwen21_model_weight", default=None)
UC_Q8 = "qwen-image-2.1-UC-Q8_0.gguf"
DIRECT_QUANTS = {
    UC_Q8: "Q8_0",
    "qwen-image-2.1-UC-Q4_K_M.gguf": "Q4_K",
    omni.MODEL: "Q8_0",
}
ALLOWED = {
    "UnetLoaderGGUF",
    "CLIPLoader",
    "VAELoader",
    "LoadImage",
    ENCODE,
    "KSampler",
    "VAEDecode",
    "SaveImage",
    "SaveImageAdvanced",
    "PreviewImage",
}
REGION_NODES = {
    "ImageScale",
    "ImageCrop",
    "SolidMask",
    "FeatherMask",
    "ImageCompositeMasked",
    "ImagePadForOutpaint",
    "EmptyImage",
}
PIXEL_GRAPH = ALLOWED | REGION_NODES
KINDS = {"Q4_K", "Q6_K", "Q8_0", "BF16"}
DECODERS = {}


def known_cfg_path(nodes, base):
    """Only optimize the exact direct sampler and encoder verified locally."""
    import comfy.samplers

    try:
        loader = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]
        if nodes.NODE_CLASS_MAPPINGS["KSampler"] is not nodes.KSampler:
            return False
        for obj, digest in (
            (base.execute, "54ce02aa9e167c0b497ce026ac6b558f539427d2d1ed4fc1fcc2ec8e6bc529da"),
            (
                comfy.samplers.sampling_function,
                "f2c264ca9d394612f828e3ffe167c856a278a10e1711b269f0ba65dccb66393f",
            ),
            (loader.load_unet, "d7094657ac6b2f85235e2c5d54ce8e54737357f911f921fe7dc17a89d543e472"),
        ):
            data = Path(inspect.getfile(obj)).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(data).hexdigest() != digest:
                return False
        return True
    except (KeyError, AttributeError, OSError, TypeError):
        return False


@contextmanager
def stage_models(mm, clip, has_images=True):
    """Keep 8.9 GiB CLIP and the denoiser from competing for 16 GiB VRAM."""
    patcher = getattr(clip, "patcher", None)
    device = getattr(patcher, "load_device", None)
    if (
        getattr(device, "type", None) not in ("cuda", "xpu")
        or not hasattr(mm, "unload_model_and_clones")
        or mm.get_total_memory(device) > 20 * 1024**3
    ):
        yield
        return
    for previous in mm.loaded_models():
        diffusion = getattr(getattr(previous, "model", None), "diffusion_model", None)
        if (
            type(diffusion).__name__ == "QwenImage21Transformer2DModel"
            and previous.load_device == device
        ):
            mm.unload_model_and_clones(previous)
    start = perf_counter()
    try:
        if os.getenv("Q21_FAST_CLIP") == "0" or os.getenv("Q21_BACKEND") == "portable":
            yield
        else:
            from .staging import fast_clip

            with fast_clip(clip, has_images, weight_name=MODEL_WEIGHT.get()) as active:
                yield active
    finally:
        mm.unload_model_and_clones(patcher)
    LOG.info("[Q21] Encoding and unloading CLIP took %.3fs", perf_counter() - start)


def execution_graph(graph, outputs):
    """Follow ComfyUI's requested output roots. Never guess roots when absent."""
    if not outputs or not isinstance(outputs, (list, tuple, set)):
        return graph
    pending = list(outputs)
    active = {}
    while pending:
        key = pending.pop()
        if not isinstance(key, str) or key not in graph:
            return {}
        if key in active:
            continue
        active[key] = graph[key]
        for value in graph[key].get("inputs", {}).values():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and isinstance(value[1], (int, float))
            ):
                pending.append(value[0])
    return active


def direct_cfg(graph):
    """Return the literal guidance value for a verified direct path, otherwise None."""
    if not all(n.get("class_type") in PIXEL_GRAPH for n in graph.values()):
        return None
    encoders = [k for k, n in graph.items() if n["class_type"] == ENCODE]
    samplers = [k for k, n in graph.items() if n["class_type"] == "KSampler"]
    if len(encoders) != 1 or len(samplers) != 1:
        return None
    enc, sampler = encoders[0], samplers[0]
    inputs = graph[sampler]["inputs"]
    cfg = inputs.get("cfg")
    if type(cfg) not in (int, float) or not 0 <= cfg <= 100:
        return None
    if any(
        inputs.get(k) != v
        for k, v in {
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": [enc, 0],
            "negative": [enc, 1],
            "latent_image": [enc, 2],
        }.items()
    ):
        return None
    for link, kind in [
        (inputs.get("model"), "UnetLoaderGGUF"),
        (graph[enc]["inputs"].get("clip"), "CLIPLoader"),
    ]:
        if (
            not isinstance(link, list)
            or len(link) != 2
            or link[1] != 0
            or graph.get(link[0], {}).get("class_type") != kind
        ):
            return None
    model_name = graph[inputs["model"][0]]["inputs"].get("unet_name")
    if not isinstance(model_name, str) or "qwen-image-2.1" not in model_name.lower():
        return None
    if any(n["class_type"] in REGION_NODES for n in graph.values()):
        # These built-in nodes operate only on pixels. Keep the direct sampler
        # topology and reject unknown crop paths or a different model.
        if model_name != UC_Q8 or os.getenv("Q21_REGION", "1") != "1":
            return None
        ref = graph[enc]["inputs"].get("images.image_1")
        # For a wider field of view only the IMAGE port of the stock padding
        # node is supported. An empty canvas is a compositing destination.
        types = [n["class_type"] for n in graph.values()]
        chain = ["ImageCrop", "ImageScale", "LoadImage"]
        if types.count("ImagePadForOutpaint") == 1:
            chain.insert(1, "ImagePadForOutpaint")
        elif "ImagePadForOutpaint" in types or "EmptyImage" in types:
            return None
        for kind in chain:
            if not isinstance(ref, list) or len(ref) != 2 or type(ref[0]) is not str or ref[1] != 0:
                return None
            node = graph.get(ref[0], {})
            if node.get("class_type") != kind:
                return None
            ref = node["inputs"].get("image")
    for key, node in graph.items():
        for name, link in node["inputs"].items():
            if link == [enc, 1] and (key, name) != (sampler, "negative"):
                return None
    return cfg


class ConditioningClip:
    """The stock Qwen node calls CLIP for the positive first, then negative."""

    def __init__(self, clip, before_encode=None, reference=False, *, positive_only, text_cache=False):
        self.clip = clip
        self.positive_only = positive_only
        self.positive = None
        self.before_encode = before_encode
        self.reference = reference
        self.text_cache = text_cache

    def tokenize(self, text, **kwargs):
        if not self.positive_only or self.positive is None:
            return self.clip.tokenize(text, **kwargs)
        return None

    def encode_from_tokens_scheduled(self, tokens):
        first = self.positive is None
        if not first and self.positive_only:
            return self.positive
        if first and self.before_encode:
            self.before_encode()
        start = perf_counter()
        if self.reference:
            from .negative_cache import encode_negative
            from .reference import reference_ops

            def encode():
                with reference_ops(self.clip, tokens) as ops:
                    invoke = partial(self.clip.encode_from_tokens_scheduled, tokens)
                    if first and MODEL_WEIGHT.get() == UC_Q8 and ops is not None:
                        from .causal import encode_positive

                        return encode_positive(self.clip, ops, invoke)
                    return invoke()

            result = encode() if first else encode_negative(self.clip, tokens, encode)
        elif self.text_cache:
            from .negative_cache import encode_negative
            from .reference import prompt_ops

            def encode_text():
                with prompt_ops():
                    return self.clip.encode_from_tokens_scheduled(tokens)

            result = (
                encode_negative(self.clip, tokens, encode_text, text=True)
                if not first
                else encode_text()
            )
        else:
            result = self.clip.encode_from_tokens_scheduled(tokens)
        if first:
            self.positive = result
        LOG.info(
            "[Q21] %s conditioning took %.3fs",
            "Positive" if first else "Negative",
            perf_counter() - start,
        )
        return result


def _kind(tensor):
    return getattr(getattr(tensor, "tensor_type", None), "name", None)


def text_wave_eligible(diffusion, args):
    """Restrict the text path to the tested single 1024-square Q8_0 sampler."""
    if os.getenv("Q21_TEXT_WAVE", "1") != "1" or len(args) != 8:
        return False
    try:
        blocks = diffusion.transformer_blocks
        return (
            args[7]["samples"].shape == (1, 64, 64, 64)
            and len(blocks) == 32
            and diffusion.inner_dim == 4096
            and all(_kind(b.attn.to_q.weight) == "Q8_0" for b in blocks)
        )
    except (AttributeError, KeyError, IndexError, TypeError):
        return False


@contextmanager
def scoped_weights(diffusion, decode, layouts=None):
    """Patch only this model for one sample, even if the user cancels."""
    changed = []
    linears = []
    try:
        for layer in diffusion.modules():
            if (
                _kind(getattr(layer, "weight", None)) in KINDS
                and callable(getattr(layer, "get_weight", None))
                and "get_weight" not in vars(layer)
                and getattr(layer, "dequant_dtype", None) is None
            ):
                layer.get_weight = partial(decode, layer, layer.get_weight)
                changed.append(layer)
                if (
                    layouts
                    and layouts.transpose
                    and _kind(layer.weight) != "BF16"
                    and type(layer).__qualname__ == "GGMLOps.Linear"
                    and "forward_ggml_cast_weights" not in vars(layer)
                ):
                    layer.forward_ggml_cast_weights = partial(
                        layouts.linear, layer, layer.forward_ggml_cast_weights
                    )
                    linears.append(layer)
        yield
    finally:
        for layer in linears:
            del layer.forward_ggml_cast_weights
        for layer in changed:
            del layer.get_weight


def make_decoder(device, dtype):
    import torch

    backend = os.environ.get("Q21_BACKEND", "auto")
    if (
        backend in ("auto", "hip")
        and torch.version.hip
        and device.type == "cuda"
        and dtype == torch.bfloat16
    ):
        try:
            from .hip import HipDecoder

            return HipDecoder(device)
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            LOG.warning("[Q21] HIPRTC unavailable: %s", exc)
    from .portable import PortableDecoder

    return PortableDecoder(device)


class Dispatch:
    def __init__(self, layouts=None):
        self.layouts = layouts
        self.calls = 0
        self.checked = set()
        self.disabled = set()
        self.backends = set()

    def __call__(self, layer, original, tensor, dtype):
        import torch

        kind = _kind(tensor)
        if (
            kind not in KINDS
            or getattr(tensor, "patches", None)
            or layer.dequant_dtype is not None
            or not torch.is_inference_mode_enabled()
            or tensor.dtype != torch.uint8
            or not tensor.is_contiguous()
            or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return original(tensor, dtype)
        key = tensor.device, dtype
        transpose = self.layouts is not None and self.layouts.target is layer
        tiled = transpose and self.layouts.tiled and kind == "Q8_0" and dtype == torch.bfloat16
        check = key + (kind, tuple(tensor.tensor_shape) if transpose else None, tiled)
        if check in self.disabled:
            return original(tensor, dtype)
        result = expected = None
        try:
            if kind == "BF16":
                from .bf16 import BF16Decoder

                decoder = BF16Decoder(tensor.device)
            else:
                if key not in DECODERS:
                    DECODERS[key] = make_decoder(*key)
                decoder = DECODERS[key]
            data = tensor.as_subclass(torch.Tensor)
            decode = (
                decoder.decode_transposed
                if transpose and hasattr(decoder, "decode_transposed")
                else decoder.decode
            )
            if tiled:
                result = self.layouts.wave.decode(data, tuple(tensor.tensor_shape))
            else:
                result = decode(data, kind, tuple(tensor.tensor_shape), dtype)
            if check not in self.checked:
                expected = original(tensor, dtype)
                if not torch.equal(result.contiguous().view(torch.uint8), expected.view(torch.uint8)):
                    LOG.error("[Q21] %s verification failed, keeping GGUF", kind)
                    self.disabled.add(check)
                    return expected
                self.checked.add(check)
                self.backends.add(type(decoder).__name__)
                LOG.info(
                    "[Q21] %s verified %s %s on %s", type(decoder).__name__, kind, dtype, tensor.device
                )
        except (ValueError, ImportError, AttributeError, RuntimeError, OSError) as exc:
            LOG.warning("[Q21] %s falling back to GGUF: %s", kind, exc)
            self.disabled.add(check)
            result = None
        if result is None:
            return expected if expected is not None else original(tensor, dtype)
        if transpose:
            self.layouts.applied = result.stride() == (1, result.shape[0])
        self.calls += 1
        return result


def direct_rows(name, diffusion, args, reference):
    """Known direct Euler workflows, independent of where ComfyUI stores the K/V cache."""
    if os.getenv("Q21_DIRECT_LAYOUT", "1") != "1" or len(args) != 8:
        return None
    try:
        kind = DIRECT_QUANTS.get(name)
        if kind is None or tuple(args[3:5]) != ("euler", "simple"):
            return None
        shape = args[7]["samples"].shape
        if shape == (1, 64, 48, 48):
            if not reference or name != UC_Q8 or os.getenv("Q21_REGION", "1") != "1":
                return None
        elif shape not in ((1, 64, 64, 64), (1, 64, 86, 48), (1, 64, 48, 86)):
            return None
        if reference:
            for branch in args[5:7]:
                if len(branch) != 1:
                    return None
                refs = branch[0][1]["reference_latents"]
                if len(refs) != 1 or refs[0].shape != shape:
                    return None
        blocks = diffusion.transformer_blocks
        if len(blocks) != 32 or diffusion.inner_dim != 4096:
            return None
        if all(_kind(b.attn.to_q.weight) == kind for b in blocks):
            return shape[2] * shape[3]
    except (AttributeError, KeyError, IndexError, TypeError):
        return None
    return None


def sampler_layouts(profiled, route, reference, model, diffusion, args, *, direct_weight=None):
    if not profiled:
        return None
    from .layout import Layouts

    square = text_wave_eligible(diffusion, args)
    if route == "turbo":
        # Keep every bypass hook on Linear.forward. Only optimize the inner
        # GGUF calculation on the verified, single-manager 224-adapter graph.
        if not square or os.getenv("Q21_TURBO_LAYOUT", "1") != "1" or not omni.verified_injection(model):
            return None
    layouts = Layouts()
    rows = direct_rows(direct_weight, diffusion, args, reference) if route is None else None
    if rows in (2304, 4096) and os.getenv("Q21_TEXT_WAVE", "1") == "1":
        square = True
    layouts.text_wave = not reference and square
    layouts.square_reference = (
        reference
        and square
        and (route in ("standard", "turbo") or rows in (2304, 4096))
        and os.getenv("Q21_SQUARE_REFERENCE", "1") == "1"
    )
    layouts.portrait_reference = reference and rows == 4128
    layouts.region = layouts.square_reference and rows == 2304
    if rows and (layouts.text_wave or layouts.square_reference or layouts.portrait_reference):
        if direct_weight == UC_Q8 and os.getenv("Q21_PREFIX_GEMM", "1") == "1":
            layouts.prefix_base = rows if reference else 0
        LOG.info("[Q21] Direct %s: checked layouts, %d image tokens", direct_weight, rows)
    elif layouts.square_reference or route == "turbo":
        LOG.info("[Q21] Omni %s: checked layouts, square reference=%s", route, layouts.square_reference)
    return layouts


def install():
    import execution
    import nodes

    original = nodes.common_ksampler
    if getattr(original, "_q21_enabled", False):
        return

    @wraps(original)
    def sample(model, *args, **kwargs):
        diffusion = getattr(getattr(model, "model", None), "diffusion_model", None)
        if (
            type(diffusion).__name__ != "QwenImage21Transformer2DModel"
            or getattr(model, "hook_patches", None)
            or getattr(model, "patches", None)
        ):
            return original(model, *args, **kwargs)
        from .layout import supported, tune_sampler
        from .residency import limit_weights, model_limit, sampling_budget

        start = perf_counter()
        cfg = DIRECT_CFG.get()
        profiled = cfg is not None and supported(model.load_device)
        route = omni.ACTIVE.get()
        turbo = route == "turbo"
        reference = HAS_REFERENCE.get()
        layouts = sampler_layouts(
            profiled, route, reference, model, diffusion, args, direct_weight=MODEL_WEIGHT.get()
        )
        from . import prefetch, first_step

        read_ahead = profiled and os.getenv("Q21_READ_AHEAD") != "0"
        dispatch = Dispatch(layouts)
        guided = cfg not in (None, 1)
        limit = model_limit(model, profiled, reference, guided=guided, turbo=turbo)
        host_args = args if profiled and reference and guided else ()
        turbo_upload = turbo and layouts is not None and reference
        uc = MODEL_WEIGHT.get() == UC_Q8 and layouts is not None
        text_upload = uc and not reference and os.getenv("Q21_Q8_UPLOAD", "1") == "1"
        overlap = (
            read_ahead
            and (bool(host_args) or turbo_upload or text_upload)
            and os.getenv("Q21_UPLOAD_HINT", "1") == "1"
        )
        checked_blocks = bool(
            layouts and (layouts.text_wave or layouts.square_reference or layouts.portrait_reference)
        )
        if read_ahead and not overlap:
            prefetch.request(diffusion)
        with (
            sampling_budget(
                model, limit, host_args, direct_uc=checked_blocks and MODEL_WEIGHT.get() == UC_Q8
            ) as budget,
            first_step.reuse(
                model,
                layouts,
                uc
                and checked_blocks
                and guided
                and (
                    (reference and budget != limit and budget >= (7368 << 20))
                    or (not reference and layouts.text_wave)
                ),
            ),
            prefetch.upload_hint(
                diffusion, overlap and (budget != limit or turbo_upload or text_upload), parallel=uc
            ) as uploading,
            limit_weights(model, budget),
            scoped_weights(diffusion, dispatch, layouts),
            tune_sampler(model, layouts, reference=reference, blocks=budget != limit or checked_blocks),
        ):
            if overlap and budget == limit and not turbo_upload and not uploading:
                prefetch.request(diffusion)
            output = original(model, *args, **kwargs)
        LOG.info("[Q21] %d accelerated calls via %s", dispatch.calls, sorted(dispatch.backends))
        LOG.info("[Q21] Sampling including model loading took %.3fs", perf_counter() - start)
        return output

    sample._q21_enabled = True
    nodes.common_ksampler = sample
    base = nodes.NODE_CLASS_MAPPINGS.get(ENCODE)
    if (
        base
        and os.environ.get("Q21_KEEP_NEGATIVE") != "1"
        and hasattr(base, "fingerprint_inputs")
        and known_cfg_path(nodes, base)
    ):
        execute = execution.PromptExecutor.execute

        @wraps(execute)
        def run(self, prompt, *args, **kwargs):
            outputs = kwargs.get("execute_outputs", args[2] if len(args) > 2 else None)
            graph = execution_graph(prompt, outputs)
            cfg = direct_cfg(graph)
            profile = omni.verified_route(graph, nodes.NODE_CLASS_MAPPINGS) if cfg is None else None
            if profile:
                cfg = 1 if profile == "turbo" else 5
                LOG.info("[Q21] Omni %s: verified sampler path", profile)
            # ComfyUI trusts a previous is_changed value on resubmitted nodes.
            # Recompute our fingerprint if guidance or output roots changed.
            stale = {
                key: {k: v for k, v in node.items() if k != "is_changed"}
                for key, node in prompt.items()
                if node.get("class_type") == ENCODE and "is_changed" in node
            }
            if stale:
                prompt = {**prompt, **stale}
            token = DIRECT_CFG.set(cfg)
            reference = HAS_REFERENCE.set(
                any(node.get("class_type") == "LoadImage" for node in graph.values())
            )
            name = None
            if profile:
                name = omni.MODEL
            elif cfg is not None:
                sampler = next(n for n in graph.values() if n["class_type"] == "KSampler")
                name = graph[sampler["inputs"]["model"][0]]["inputs"].get("unet_name")
            from . import first_step

            step_owner = first_step.OWNER.set(self if name == UC_Q8 else None)
            weight = MODEL_WEIGHT.set(name)
            route_token = omni.ACTIVE.set(profile)
            start = perf_counter()
            try:
                result = execute(self, prompt, *args, **kwargs)
                if cfg is not None:
                    LOG.info("[Q21] Workflow CFG=%g took %.3fs", cfg, perf_counter() - start)
                return result
            finally:
                omni.ACTIVE.reset(route_token)
                first_step.OWNER.reset(step_owner)
                MODEL_WEIGHT.reset(weight)
                HAS_REFERENCE.reset(reference)
                DIRECT_CFG.reset(token)

        class QwenEncoder(base):
            @classmethod
            def fingerprint_inputs(cls, **kwargs):
                # Prevent reuse if another graph needs a real negative condition.
                return "positive" if DIRECT_CFG.get() == 1 else "both"

            @classmethod
            def execute(cls, clip, prompt, negative_prompt, vae=None, resolution=1024, images=None):
                from .layout import supported
                from .residency import guided_encoder_limit, limit_weights
                from .reload_cache import share_results
                from .prefetch import warm_weight
                from .hip import prepare

                cfg = DIRECT_CFG.get()
                device = getattr(getattr(clip, "patcher", None), "load_device", None)
                if cfg == 1 or (cfg is not None and supported(device)):
                    import comfy.model_management as mm

                    LOG.info(
                        "[Q21] Direct CFG=%g, encoding %s", cfg, "positive only" if cfg == 1 else "both"
                    )
                    with (
                        stage_models(mm, clip, has_images=bool(images)) as active,
                        prepare(active and MODEL_WEIGHT.get() == UC_Q8),
                        share_results(
                            clip,
                            vae if active else None,
                            images,
                            resolution,
                            overlap=MODEL_WEIGHT.get() == UC_Q8
                            and os.getenv("Q21_PARALLEL_REPLAY", "1") == "1",
                        ) as cached,
                        warm_weight(MODEL_WEIGHT.get() if active and not images else None),
                    ):
                        before_encode = None
                        if active and images and vae is not None:
                            from .latent_cache import reference_vae
                            from .staging import release_vae

                            before_encode = partial(release_vae, mm, clip, vae)
                            vae = reference_vae(vae, images)
                        turbo = omni.ACTIVE.get() == "turbo"
                        budget = (
                            guided_encoder_limit(
                                clip.patcher,
                                reuse=bool(cached),
                                turbo=turbo,
                                replay=MODEL_WEIGHT.get() == UC_Q8 and "vision" in cached,
                                direct_uc=MODEL_WEIGHT.get() == UC_Q8
                                and len(images) == 1
                                and (
                                    resolution == 1024
                                    or (
                                        resolution == 0
                                        and getattr(next(iter(images.values())), "shape", ())
                                        == (1, 768, 768, 3)
                                    )
                                )
                                and os.getenv("Q21_RELOAD_CACHE") == "1",
                            )
                            if active and images and (cfg != 1 or turbo)
                            else None
                        )
                        with limit_weights(getattr(clip, "patcher", None), budget, label="Encoder"):
                            return base.execute(
                                ConditioningClip(
                                    clip,
                                    before_encode,
                                    reference=bool(active and images),
                                    positive_only=cfg == 1,
                                    text_cache=bool(
                                        active and not images and MODEL_WEIGHT.get() == UC_Q8
                                    ),
                                ),
                                prompt,
                                negative_prompt,
                                vae=vae,
                                resolution=resolution,
                                images=images,
                            )
                return base.execute(
                    clip, prompt, negative_prompt, vae=vae, resolution=resolution, images=images
                )

        execution.PromptExecutor.execute = run
        nodes.NODE_CLASS_MAPPINGS[ENCODE] = QwenEncoder
        LOG.info("[Q21] Direct guidance optimization enabled")
    LOG.info("[Q21] Engine loaded; backend=%s; Beta 17 preview", os.environ.get("Q21_BACKEND", "auto"))
