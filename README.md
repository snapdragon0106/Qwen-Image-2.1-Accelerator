# Qwen Image 2.1 for Radeon

[日本語](README.ja.md) · [简体中文](README.zh.md) · [Benchmarks](BENCHMARKS.md) · [Contributing](CONTRIBUTING.md)

A ComfyUI extension for Qwen Image 2.1 GGUF generation and reference editing. It accelerates Q4_K and Q6_K weight decoding with HIP, manages VRAM between stages and reuses visual features when the same image is edited again. It keeps your sampling steps, resolution and model files intact.

**Beta · tested on Windows 11 with a Radeon RX 9060 XT 16 GB.** This is an independent project. [NVIDIA CUDA, Intel XPU and Linux setup](PLATFORMS.md) is experimental. GPU generation on those targets still needs hardware testing.

## Start with a working ComfyUI setup

1. Confirm that [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) can run your Qwen Image 2.1 workflow. The loader directory must be named `custom_nodes/ComfyUI-GGUF`. Use your own compatible weights. See [tested versions and filenames](BENCHMARKS.md).
2. Download the [beta source](https://github.com/snapdragon0106/qwen-image-21-radeon/releases) and extract the repository **beside** `ComfyUI_windows_portable`. If using another location, set `Q21_HOME` to the directory containing that portable folder.
3. Once existing jobs finish, close the other ComfyUI server. Run `Start-QwenImage-Fast.cmd`. The launcher uses your embedded Python and loads the extension only for this process. No package installation or model downloads are performed.
4. Open [local ComfyUI](http://127.0.0.1:8188/). Drag in [text to image](workflows/qwen21_normal.json) or [reference edit](workflows/qwen21_image_edit.json). Select your own model filenames in the loaders. For editing, choose an input image. Queue the workflow and check the console for `[Q21]` messages and the decoder name.
5. Stop with Ctrl+C after jobs finish. Your normal launcher still runs without this extension. Do not also copy the extension into custom_nodes.

### Other Python environments

Activate the ComfyUI environment and run from this repository. Adjust the path as needed.

```sh
python launch.py --comfy ../ComfyUI --check
python launch.py --comfy ../ComfyUI --backend auto
```

The launcher binds to localhost. `--check` validates paths and reports the PyTorch runtime. `--probe` checks the decoder without model files. Try `--backend portable` to bypass HIPRTC or `--keep-negative` to retain both conditioning passes. Use `--port 8189` if needed.

### Scope and limitations

The direct CFG 1 optimization requires a recognized stock graph with Euler and simple scheduling. Source hashes guard version-specific paths. Custom graphs, patched models or updates can disable optimizations. The Radeon reference optimizations target the tested gfx1200 configuration. Output equality was checked on a limited sample and is not guaranteed for other inputs.

For one reference image, up to 96 MiB of CPU memory per live encoder can hold the latest image features. Set `Q21_VISION_CACHE=0` before launch on shared servers to prevent cross-session reuse. `Q21_REFERENCE=0` disables the new reference operations and cache. `Q21_FAST_CLIP=0` disables encoder staging optimizations. `Q21_LAYOUT=0` disables layout tuning.

## License

[GPL-3.0-only](LICENSE) for this project. ComfyUI, ComfyUI-GGUF, PyTorch, ROCm and model weights are separate dependencies under their respective terms. No model weights or user images are distributed.
