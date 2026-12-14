# Qwen Image 2.1 for Radeon

[Download Beta 17](https://github.com/snapdragon0106/Qwen-Image-2.1-Accelerator/archive/refs/tags/v0.3.0-beta.17.zip) · [Benchmark details](BENCHMARKS.md#beta-17) · [日本語](README.ja.md) · [简体中文](README.zh.md)

**93.20s → 80.44s per repeat portrait edit. All 21 test pairs matched pixel for pixel.**

Beta 17 cut repeat edit time by 13.7% and new text prompt time by 19.1% versus Beta 16 on a 16 GB RX 9060 XT. Both medians cover six pairs at 25 steps. Run with `--reuse-reference` and change the prompt.

![Stock ComfyUI vs Beta 9, 15, 16 and 17](beta17-en.svg)

### Earlier results · Beta 16

**107.00s → 92.61s for a repeat edit on a 16 GB Radeon. Every RGB pixel matched across 10 paired tests.**

On an RX 9060 XT, Beta 16 cut median UC Q8_0 edit time by 13.4% versus Beta 15 when we reused a portrait and changed the coat color (two pairs). First edits saved 6.6%.

### Earlier results · Beta 15

**9m 02s → 2m 18s. Same 25 steps. Every RGB pixel matched.**

On an RX 9060 XT 16 GB under VRAM pressure, Beta 14 missed a memory cutoff by 5.5 MiB. Beta 15 kept more weights on the GPU and overlapped transfers with computation. This was one UC Q8_0 edit. Background load varied. [See all three comparisons and the text-only change we dropped](BENCHMARKS.md#beta-15).

### Earlier results · Beta 14

**A 35-step edit went from 4m 33s to 2m 58s on a 16 GB Radeon.** The two PNGs decoded to identical RGB pixels. We changed how ComfyUI runs the math and moves weights, keeping the model, seed, resolution and all 35 steps fixed.

![Beta 13 vs Beta 14. Standard edit 273.03 to 177.54 seconds, Turbo edit 123.03 to 103.55, Turbo text 32.96 to 31.73.](beta14.svg)

These are small, hardware-specific tests. The text improvement was just 0.35 s in the second pair. [See individual runs and limitations](BENCHMARKS.md#beta-14-vs-beta-13).

## Try the same edit

1. Start with a working Qwen Image 2.1 installation using [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF). Extract the ZIP beside `ComfyUI_windows_portable`. Leave your existing custom nodes in place.
2. Close the previous server after jobs finish. Run `Start-QwenImage-Fast.cmd --reuse-reference` from a terminal in the extracted folder. Look for `[Q21] Engine loaded` and `Beta 17 preview`. Your usual launcher still works independently.
3. Drag [35-step edit](workflows/omni-35-edit.json), [Turbo 8 edit](workflows/omni-8-edit.json) or [Turbo 4 text](workflows/omni-4-text.json) into ComfyUI. For edits, choose your own input. The sample asks for a red teapot to turn blue. Original Japanese prompts are retained for reproducibility.
4. Use [Omni step 90000 Q8_0](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized), Qwen3-VL 8B INT8 ConvRot and the Qwen 2.1 BF16 VAE. Turbo also needs the matching [4- or 8-step adapter](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1) and ComfyUI's bypass LoRA loader. Keep the filenames in the examples for automatic detection. Weights are separate downloads.

### What changed

Beta 14 enables checked WMMA attention, tiled Q8 projections and SwiGLU on supported 4096-token square edits. Turbo keeps the LoRA hooks in place. Each new layout is compared with the original on first use for that shape. Unsupported configurations fall back. These kernels target **Windows 11, RX 9060 XT (gfx1200), PyTorch 2.9.1+rocm7.2.1**. [Other platforms](PLATFORMS.md) remain experimental.

- `--reuse-reference` opts into in-memory reuse for repeated edits. Optional `blake3` enables checking weights across encoder reloads.
- `--persist-history` opts into local Windows job history. Prompts, workflow data and output paths persist in plaintext under `%LOCALAPPDATA%\QwenImage\history-PORT.sqlite3`. Use only on a private machine. The database does not contain your saved image files. Keep it private.
- [Contribute a benchmark](CONTRIBUTING.md) with your GPU, OS, versions, elapsed time and pixel comparison. Please omit private inputs and logs.

## Earlier results and general setup



A ComfyUI extension for Qwen Image 2.1 GGUF generation and reference editing. It accelerates Q4_K, Q6_K and Q8_0 decoding with HIP, reads BF16 weights directly, manages VRAM between stages and reuses visual features when you edit the same image again. It keeps your sampling steps, resolution and model files intact.

**Beta 9 vs. stock ComfyUI-GGUF with Q8_0** — On one RX 9060 XT 16 GB, text-to-image ran **9.98×** faster and reference editing **9.75×** faster. Decoded RGB pixels matched exactly in both pairs. [One timed run per configuration, settings and limitations](BENCHMARKS.md#beta-9-vs-stock-comfyui-gguf-with-q8_0).

**Beta · tested on Windows 11 with a Radeon RX 9060 XT 16 GB.** This is an independent project. [NVIDIA CUDA, Intel XPU and Linux setup](PLATFORMS.md) is experimental. GPU generation on those targets still needs hardware testing.

## Start with a working ComfyUI setup

1. Confirm that [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) can run your Qwen Image 2.1 workflow. The loader directory must be named `custom_nodes/ComfyUI-GGUF`. Use your own compatible weights. See [tested versions and filenames](BENCHMARKS.md).
2. Download the [v0.3.0-beta.17 ZIP](https://github.com/snapdragon0106/Qwen-Image-2.1-Accelerator/archive/refs/tags/v0.3.0-beta.17.zip) and extract the repository **beside** `ComfyUI_windows_portable`. If using another location, set `Q21_HOME` to the directory containing that portable folder.
3. Once existing jobs finish, close the other ComfyUI server. Run `Start-QwenImage-Fast.cmd`. The launcher uses your embedded Python and loads the extension only for this process. No package installation or model downloads are performed.
4. Open [local ComfyUI](http://127.0.0.1:8188/). Drag in [text to image](workflows/qwen21_normal.json) or [reference edit](workflows/qwen21_image_edit.json). Select your own model filenames in the loaders. For editing, choose an input image. Queue the workflow and check the console for `[Q21]` messages and the decoder name.
5. Stop with Ctrl+C after jobs finish. Your normal launcher still runs without this extension. Do not also copy the extension into custom_nodes.

### Beta 9 reference edits

Launch from the new folder and look for `Beta 17 preview` in the `[Q21] Engine loaded` line. To try the optimized paths on the tested Windows Radeon, select Q8_0 in `UnetLoaderGGUF` and use the [Beta 8 edit profile](#beta-8-reference-edits). The engine enables each optimization separately when the input shape and available memory allow it.

| What changes | Set before launch to disable |
|---|---|
|The Qwen3-VL encoder uses a HIP kernel that follows the tested PyTorch build's FP32 multiply-add order for selected vision and text projections.|`Q21_ENCODER_GEMM=0`|
|WMMA attention converts softmax weights to BF16 in groups, retaining the FP32 denominator. The Beta 8 attention requirements still apply.|`Q21_VECTOR=0`|
|When part of the reference cache stays on the GPU, two buffers let the next BF16 block transfer from RAM while the current block runs.|`Q21_STREAM=0`|
|With enough RAM, Windows can read ahead in the encoder and denoiser weights while they upload to the GPU.|`Q21_UPLOAD_HINT=0`|

`Q21_BLOCKS=0` disables the Beta 7 and 8 kernels, including vectorized WMMA. The FP32 encoder, buffered transfers and Windows read-ahead have independent switches. `Q21_UPLOAD_HINT=0` restores read-ahead before upload. Use `Q21_READ_AHEAD=0` to turn off all weight read-ahead. See [eligibility and logs](PLATFORMS.md#beta-9-reference-edits) and [benchmarks](BENCHMARKS.md).

### Beta 8 reference edits

Beta 8 uses the same profile as Beta 7. It targets guided, single-reference Q8_0 edits with 4128 image tokens, such as 768×1376, on Windows with a 16 GB gfx1200 Radeon and PyTorch `2.9.1+rocm7.2.1`. The engine must select the automatic host cache and adjust the weight budget.

- **Attention** uses Radeon WMMA instructions for the query–key product and the weighted sum of values, with online softmax in between. Set `Q21_WAVE_ATTN=0` to disable it.
- **Q8_0 projections** unpack, transpose and reorder weight tiles before a standard PyTorch matrix multiplication. Set `Q21_WAVE_GEMM=0` to disable this layout.

Set `Q21_WAVE=0` before launch to use the Beta 7 attention and projection paths. Set `Q21_BLOCKS=0` to disable both Beta 7 and Beta 8 kernels while retaining the earlier cache policy. The engine checks the first output for each operation and shape byte for byte and falls back on a mismatch. See [requirements and log messages](PLATFORMS.md#beta-8-radeon-kernels) and [benchmarks](BENCHMARKS.md).

### Beta 7 reference edits

Beta 7 introduced two HIP kernels. One joins cached and current attention keys and values directly in head order. The other computes the SwiGLU product using PyTorch's BF16 SiLU values, preserving the intermediate rounding.

### Beta 6.1 reference edits

On the verified 16 GB Windows Radeon setup, eligible Q8_0 edits can keep reference keys and values on the GPU for **up to 10 layers** per condition, starting at the first layer. The remaining layers stay in system RAM. Both positive and negative caches retain BF16 precision. Keeping 10 layers per condition uses about 1.3 GiB of additional dedicated VRAM in total and reduces transfers during sampling.

The engine checks available dedicated VRAM after loading the denoiser. Look for `[Q21] GPU prefix layers per slot` to see how many layers it selected per condition. If there is too little room, it keeps the Beta 6 RAM placement. Set `Q21_GPU_PREFIX=0` before launch to select that placement manually.

### Beta 6 reference edits

In the earlier Beta 6 comparison on the RX 9060 XT, two Q8_0 edits averaged 167.93 seconds, down 9.0% from 184.60 seconds with the internal Beta 5.1 build. Both edits matched the earlier outputs pixel for pixel. Text-only timing was similar.

Beta 6 incorporated the memory changes from Beta 5 and 5.1. ComfyUI can keep both reference caches in system RAM at BF16 precision, leaving room for up to 7.5 GiB of denoiser weights on the GPU. The log shows `[Q21] Native host prefix cache, unchanged precision` and the actual `Denoiser weights` in MiB. Longer edits with 1281–1558 combined image and text rows use tiled FP32 projections when the first byte comparison for that shape passes.

The automatic cache placement requires a verified Windows Radeon configuration, Q8_0, a direct Euler / simple sampler, CFG above 1, batch 1 and a single reference matching the output latent shape. The image must have 4096 or 4128 tokens. Encoded positive and negative text lengths must differ and each must be at most 512 tokens. The initial automatic weight budget must be at least 2 GiB and below 6 GiB.

Allow about 4 GiB of free system RAM for the cache plus at least 3 GiB of headroom. If RAM runs low, the engine asks ComfyUI to release inactive cache entries, then reusable outputs from the current run if needed. Later runs may reload models or recompute nodes. Saved images and workflows stay intact. If RAM remains low or you set a manual weight budget, the engine keeps the original cache placement.

Set these environment variables before launch to troubleshoot memory pressure.

| Setting | Effect |
|---|---|
|`Q21_HOST_WEIGHTS=0`|Restore the 4.5 GiB ceiling while keeping the system RAM cache. Try this if other apps compete for VRAM.|
|`Q21_RAM_RETRY=0`|Skip cache eviction and the RAM recheck.|
|`Q21_HOST_PREFIX=0`|Disable automatic placement of the reference cache in system RAM and the associated weight budget change.|

### Attention and encoder controls

On the tested Windows Radeon, Beta 4 changes how cached reference keys and values are joined during attention. It keeps the token order, data type and sampling settings. A log line starting with `[Q21] Verified layout ('prefix', 4128` confirms a byte comparison for that shape. The current fast path covers a 768×1376 target and a single matching reference with up to 512 extra context rows. Other shapes keep their existing attention path.

For guided edits under VRAM pressure, the encoder can load in parts. Look for `[Q21] Encoder weights`. Set `Q21_PREFIX=0` to disable the attention change and automatic reference cache placement, or `Q21_ENCODER_BUDGET=0` to disable the encoder cap. See [memory controls](PLATFORMS.md#gguf-memory-controls).

For repeated edits on a private machine, `Q21_NEGATIVE_CACHE=1` opts into keeping one negative conditioning (up to 16 MiB on the CPU) per live CLIP. It requires a fully loaded, unmodified encoder and the same reference, negative token sequence and model state. Partial encoder loading bypasses this cache. Leave it off on shared servers. The 25-step measurements used the default, off.

### Larger GGUF models

Select your Q4_K_M, Q8_0 or BF16 denoiser in `UnetLoaderGGUF`. You can keep the same text encoder and VAE. On the tested 16 GB Windows Radeon setup the direct sampler path estimates available VRAM before sampling. It leaves more working space for guided reference edits. When the denoiser exceeds the budget, ComfyUI moves some layers from RAM on demand. Check the log for `loaded partially` and `[Q21] Denoiser weights`. CPU transfers can slow down sampling.

See [memory controls and validation](PLATFORMS.md#gguf-memory-controls) for manual tuning. The benchmark tool accepts `--uncached` to disable both node and reference feature reuse.

### Other Python environments

Activate the ComfyUI environment and run from this repository. Adjust the path as needed.

```sh
python launch.py --comfy ../ComfyUI --check
python launch.py --comfy ../ComfyUI --backend auto
```

The launcher binds to localhost. `--check` validates paths and reports the PyTorch runtime. `--probe` checks the decoder without model files. Try `--backend portable` to bypass HIPRTC or `--keep-negative` to retain both conditioning passes. Use `--port 8189` if needed.

### Scope and limitations

The engine checks the active inputs to the requested outputs, including `SaveImageAdvanced`. It needs a recognized direct connection to one Euler sampler with simple scheduling. Disconnected branches can stay in the workflow. Source hashes guard version-specific paths. Custom graphs, patched models or updates can disable optimizations.

Only CFG 1 can skip negative conditioning. On the verified Windows gfx1200 setup, `[Q21] Direct CFG=4, encoding both` means the two prompts are encoded separately. They can share the same reference image features. The log reports conditioning times and sampling time including model loading. Output equality was checked on a limited sample and is not guaranteed for other inputs.

For one reference image, up to 96 MiB of CPU memory per live encoder can hold the latest image features. Set `Q21_VISION_CACHE=0` before launch on shared servers to prevent cross-session reuse. `Q21_REFERENCE=0` disables reference operations and caching. `Q21_FAST_CLIP=0` disables encoder transfer optimizations. `Q21_LAYOUT=0` disables layout tuning, the automatic weight budget and the new guided encoder path.

## License

[GPL-3.0-only](LICENSE) for this project. ComfyUI, ComfyUI-GGUF, PyTorch, ROCm and model weights are separate dependencies under their respective terms. No model weights or user images are distributed.
