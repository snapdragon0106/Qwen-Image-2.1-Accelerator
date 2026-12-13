# Reproducing a comparison

Tested on Windows 11, RX 9060 XT 16 GB (gfx1200), Python 3.12, PyTorch 2.9.1+rocm7.2.1, ComfyUI 0.41.0, comfy-kitchen 0.2.37 and ComfyUI-GGUF 373048b. The example workflows use the following filenames. Select your own legally obtained files or update the workflow inputs to match.

| Loader | Example file |
|---|---|
| UnetLoaderGGUF | qwen-image-2.1-UC-Q4_K_M.gguf |
| CLIPLoader | qwen3vl_8b_int8_convrot.safetensors |
| VAELoader | qwen_image_2.1_vae_bf16.safetensors |

## Run your own test

Place your own reference at `ComfyUI/input/qwen_edit_example_teapot.png`. The sample prompts describe a teapot. For different inputs, edit both API workflow files in workflows before running either mode. Use the same ComfyUI Python environment for both. Run the following from the repository root with other GPU jobs idle.

```sh
python tools/benchmark.py --comfy ../ComfyUI --workflows workflows --out metrics/run1 --modes stock hip
python tools/benchmark.py --comfy ../ComfyUI --workflows workflows --out metrics/run2 --modes hip stock
python tools/compare.py metrics/run2/stock metrics/run2/hip
```

Each mode starts a separate local server and actually generates two images. Always use a fresh output directory. Inspect `console.log` for the backend, any fallback and feature checks. Keep the metrics directory private. It contains prompts, images and local paths.

## One machine, two runs per mode

These earlier measurements used the same engine code with a portrait prompt and a fixed portrait for a green coat edit. The sample teapot workflows exercise the same paths with different content. The original inputs are not distributed. Do not expect the same timings.

| Task | Stock ComfyUI (s) | HIP (s) | Mean time ratio | Different RGB pixels |
|---|---|---|---|---|
| Text only, 1024×1024 | 149.489 / 165.786 | 56.974 / 54.768 | 2.82× | 0 |
| One reference, 768×768 | 617.539 / 619.254 | 42.779 / 41.537 | 14.67× | 0 |

Seed 20261017, Euler, simple, CFG 1, 25 steps. Timings include execution through saving, excluding queue and server startup. The text job ran first. Editing reused the three loader nodes in both modes. Vision feature cache misses were verified. One stock edit with competing GPU activity was excluded and rerun after a fresh text job. Windows display and system work continued.

The stock edit was unusually slow. One sample showed 14,335 MiB dedicated and 1,202 MiB shared GPU memory for the stock process. Memory pressure may have contributed. This ratio describes the complete workflow in this configuration, not a kernel speedup or a prediction for other machines.
