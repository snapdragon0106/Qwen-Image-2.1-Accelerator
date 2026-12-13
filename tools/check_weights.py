"""Compare dequantization against the installed ComfyUI-GGUF on actual weights."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comfy", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=("auto", "hip", "portable"), default="auto")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    import gguf
    import torch
    from extensions.qwen21.hip import HipDecoder
    from extensions.qwen21.layout import MATRICES
    from extensions.qwen21.portable import PortableDecoder

    path = args.comfy / "custom_nodes" / "ComfyUI-GGUF" / "dequant.py"
    spec = importlib.util.spec_from_file_location("gguf_reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    import launch

    detected = launch.detect(torch)
    device = torch.device(
        ("cuda" if detected == "rocm" else detected) if args.device == "auto" else args.device
    )
    if device.type in ("cuda", "xpu") and device.index is None:
        device = torch.device(device.type, getattr(torch, device.type).current_device())
    dtype = getattr(torch, args.dtype)
    can_hip = device.type == "cuda" and torch.version.hip and dtype == torch.bfloat16
    if args.backend == "auto":
        args.backend = "hip" if can_hip else "portable"
    if args.backend == "hip" and not can_hip:
        parser.error("HIP requires a ROCm GPU and bfloat16")
    decoder = (HipDecoder if args.backend == "hip" else PortableDecoder)(device)
    seen = {}
    transposed = {}
    count = 0
    with torch.inference_mode():
        for weight in gguf.GGUFReader(str(args.model)).tensors:
            kind = weight.tensor_type.name
            if kind not in ("Q4_K", "Q6_K") or (not args.all and kind in seen):
                continue
            data = torch.from_numpy(weight.data.copy()).to(device)
            shape = tuple(int(n) for n in weight.shape[::-1])
            expected = ref.dequantize(data, weight.tensor_type, shape).to(dtype)
            actual = decoder.decode(data, kind, shape, dtype)
            bits = torch.int32 if dtype == torch.float32 else torch.int16
            if not torch.equal(actual.view(bits), expected.view(bits)):
                wrong = actual.view(bits) != expected.view(bits)
                raise RuntimeError(
                    f"{weight.name} {kind} {wrong.sum().item()} mismatches, "
                    f"{actual[wrong][:5]} vs {expected[wrong][:5]}"
                )
            count += expected.numel()
            seen[kind] = seen.get(kind, 0) + 1
            if args.backend == "hip" and shape in MATRICES:
                actual = decoder.decode_transposed(data, kind, shape, torch.bfloat16)
                if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                    raise RuntimeError(f"{weight.name} {kind} transposed mismatch")
                transposed[kind] = transposed.get(kind, 0) + 1
            del data, expected, actual
    if len(seen) != 2:
        raise RuntimeError("Both Q4_K and Q6_K are required for this check")
    name = (
        getattr(torch, device.type).get_device_name(device)
        if device.type in ("cuda", "xpu")
        else str(device)
    )
    print(
        json.dumps(
            {
                "identical": seen,
                "transposed": transposed,
                "elements": count,
                "device": name,
                "dtype": args.dtype,
                "backend": args.backend,
            }
        )
    )


if __name__ == "__main__":
    main()
