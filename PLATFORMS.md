# Accelerator setup and validation

Use a ComfyUI environment that already runs your workflow on the intended device. This repository does not install drivers, change PyTorch packages or switch the GPU exposed to ComfyUI. Run commands in the same Python environment as ComfyUI. The [PyTorch installation selector](https://pytorch.org/get-started/locally/) and [Intel GPU guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) cover runtime setup.

| Target | Runtime check | Decoder | Validation scope |
|---|---|---|---|
| NVIDIA | `--device cuda` | Portable PyTorch CUDA | Experimental, no NVIDIA hardware result yet |
| Intel GPU | `--device xpu` | Portable PyTorch XPU | Experimental, no Intel hardware result yet |
| AMD | `--device rocm` | HIP for BF16 when available, otherwise portable | RX 9060 XT on Windows, Linux GPU unverified |
| CPU | `--device cpu` | Portable PyTorch | Linux CI exercises decoding and the launcher, not full image generation |

## Check before loading models

```sh
python launch.py --probe
python launch.py --device cuda --probe
python launch.py --device xpu --probe
```

Run the first command for auto detection or choose one matching your GPU. The probe checks synthetic Q4_K, Q6_K, Q8_0 and BF16 data at three output precisions against a CPU reference. It returns a nonzero status on mismatch. This does not measure generation speed or validate your model.

The requested runtime is a guard. A mismatch stops startup. PyTorch exposes ROCm under torch.cuda, so the launcher checks the HIP build flag as well. XPU takes priority when both APIs are visible. Use a separate environment per vendor. DirectML is outside this path. CPU-only generation requires an explicit CPU flag.

## Launch

Activate your ComfyUI virtual environment. On Linux, the default ComfyUI location is a sibling of this repository. For a different location use the actual path on your machine.

```sh
./start-linux.sh --probe
COMFYUI_DIR="$HOME/ComfyUI" ./start-linux.sh --device cuda
COMFYUI_DIR="$HOME/ComfyUI" ./start-linux.sh --device xpu
```

Choose one launch command. After extracting a ZIP you can use `bash start-linux.sh` if the executable bit is missing. Set `Q21_PYTHON` to an interpreter path to override the active Python.

Windows portable users can pass the same flags to `Start-QwenImage-Fast.cmd`. On either system you can run `python launch.py --comfy ../ComfyUI --device auto`. Use your existing workflow and check the console for a verified decoder on the expected device. Radeon-specific transfer and layout tuning stays restricted to the known Windows configuration.

## Verify on your hardware

For the portable path, run these commands from the repository root after adjusting the paths and filenames. The model checker uses the installed ComfyUI-GGUF code, so only point it to a trusted installation.

```sh
python tools/check_weights.py ../ComfyUI "$MODEL" --backend portable --device auto --dtype float16 --all
python tools/benchmark.py --comfy ../ComfyUI --workflows workflows --out metrics/portable1 --modes stock portable
python tools/benchmark.py --comfy ../ComfyUI --workflows workflows --out metrics/portable2 --modes portable stock
```

Set MODEL to the GGUF file first. The checker also accepts `cuda:0`, `xpu:0` and `cpu`. Choose float16, bfloat16 or float32 to match the workflow. The [benchmark guide](BENCHMARKS.md) explains how to supply an input and compare RGB pixels. The GPU portable path splits large weight tensors into tiles of up to 32,768 blocks to bound temporary allocations. Full output and verification buffers still need memory. If a live comparison fails, the affected operation returns to the original GGUF path. Decoder checks do not guarantee end-to-end equivalence on a different GPU.

[Report results](https://github.com/snapdragon0106/qwen-image-21-radeon/issues/new/choose) with your GPU, driver, OS, PyTorch build, decoder log, paired timings and RGB difference count. Do not upload personal images or raw histories.

## GGUF memory controls

On the verified Windows gfx1200 profile, a guided reference edit can also cap a stock encoder of at least 8 GiB on a 15–17 GiB adapter. When the measured memory outside PyTorch leaves less than 12 GiB for PyTorch, Beta 4 subtracts 3 GiB for temporary buffers and clamps resident encoder weights to 4–7 GiB. The cap is scoped to encoding and preserves any lower native budget. It is independent of the denoiser weight limit. It trades some layer transfers for a smaller working set. The cap is skipped if the counter is unavailable, `Q21_ENCODER_BUDGET=0` or `Q21_RESIDENT_GIB=0`.

The new reference attention path requires the verified Qwen and PyTorch attention sources, 32 heads, BF16, batch 1 and 4128 target rows with a 4128–4640 row prefix. Custom attention backends and preexisting overrides keep their own behavior. `Q21_PREFIX=0` disables just this path. `Q21_PACK_KV=0` also disables the earlier attention layout optimization.

The automatic weight budget is scoped to one sampling call on the verified Windows gfx1200 layout path with about 16 GiB of VRAM. It applies to compatible GGUF denoisers of at least 6 GiB on recognized direct Euler / simple graphs. It uses the largest adapter memory counter on single-GPU ROCm setups and discounts PyTorch's reserved pool. This estimate can change as applications start or stop. Without a usable counter, the profile limits resident weights to 8.5 GiB. The loader can choose less.

With a usable counter, the budget leaves 1.75 GiB for text-only generation, 3.5 GiB for CFG 1 reference edits and 6 GiB for other supported reference edits, subject to a 1 GiB minimum and an 8.5 GiB maximum for resident weights. Guided edits may need separate positive and negative reference caches. The engine preserves their precision. These figures are estimates and cannot guarantee that the driver will avoid shared memory.

- Set `Q21_RESIDENT_GIB=0` before launch to remove the additional weight limit. The default is `auto`. A positive value sets a per-denoiser budget in GiB on compatible CPU-offload patchers. Activations, caches, transfer buffers, CLIP and the VAE require additional space. This setting does not guarantee that a workflow will fit.
- Use `--reserve-vram 3` to set ComfyUI's general reserve to 3 GiB. The Radeon launcher still defaults to 1.5 GiB.
- Run `tools/check_weights.py` with `--all` to check every supported two-dimensional weight matrix against the installed ComfyUI-GGUF. The BF16 path uses a read-only view of the stored bits during inference. It does not recover information lost in a quantized checkpoint.
- For timing, keep the graph, seed, sampler, text encoder, VAE and input image fixed. Pass `--uncached --reserve-vram 3` to `tools/benchmark.py` to reproduce the cache and reserve settings used in the precision tests. Compare RGB equality only within one model and one workflow.
