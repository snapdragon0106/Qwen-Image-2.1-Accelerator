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

[Report results](https://github.com/snapdragon0106/Qwen-Image-2.1-Accelerator/issues/new/choose) with your GPU, driver, OS, PyTorch build, decoder log, paired timings and RGB difference count. Do not upload personal images or raw histories.

## Beta 9 reference edits

Start from the extracted Beta 9 folder. Check that `[Q21] Engine loaded` includes `Beta 9`. On the verified Windows gfx1200 setup each of the following optimizations has its own eligibility check. Set the environment variables before launching ComfyUI.

| Setting | Effect |
|---|---|
|`Q21_ENCODER_GEMM=0`|Use the previous FP32 encoder projections, including the earlier tiled path where eligible.|
|`Q21_VECTOR=0`|Use the original Beta 8 WMMA softmax when WMMA attention is active.|
|`Q21_STREAM=0`|Use ComfyUI's native reference transfers while keeping the existing RAM and GPU cache placement.|
|`Q21_UPLOAD_HINT=0`|Restore the earlier Windows read-ahead request before weight upload. To disable both forms of weight read-ahead, use `Q21_READ_AHEAD=0`.|

**Encoder projections.** On the checked Qwen3-VL encoder and PyTorch `2.9.1+rocm7.2.1`, selected linear layers use a HIP kernel that follows the FP32 multiply-add order of this PyTorch build. It keeps a single accumulator per output. Supported shapes include 1070–1558 combined image and text rows for the language model and 4128 rows for the vision model. The first result for each shape is checked byte for byte against the previous path. Look for `Verified layout ('FP32'`. A mismatch restores the previous implementation for that shape.

**WMMA attention.** The [Beta 8 requirements](#beta-8-radeon-kernels) still apply. The vector kernel rounds eight softmax weights to BF16 together, keeps the denominator in FP32 and skips rescaling only when every running maximum in the wave is unchanged. `WMMA vector softmax enabled` indicates kernel selection. Check for `Verified layout ('WMMA'` to confirm use on a particular shape.

**Reference transfers.** When the [Beta 6.1 memory policy](#gguf-memory-controls) selects at least one GPU layer per slot, the engine can use a dedicated stream on cache hits. It alternates between two buffers to upload the next BF16 block from RAM while the current layer runs. The buffers use up to 145 MiB of pinned RAM and 145 MiB of VRAM in total across both slots, before allocator rounding. The engine checks RAM again after the cache is populated. If the reserve plus 1 GiB is unavailable, allocation fails or the first byte comparison for a shape fails, the engine uses native transfers. Look for `Verified BF16 prefix transfer` and `Streamed` in the log. Setting `Q21_GPU_PREFIX=0` also bypasses this optimization.

**Windows weight read-ahead.** During a reference edit, a background thread can ask Windows to prefetch CPU weight pages while ComfyUI uploads weights. The thread also reads one byte per 4 KiB page from a read-only view of the selected CPU storage to bring those pages into the process working set. The encoder and denoiser are checked separately. The denoiser also requires the automatic host cache to change the weight budget. Each request requires available RAM at least equal to the selected CPU weight ranges plus 5 GiB. The log shows `Encoder read-ahead during upload` or `Denoiser read-ahead during upload` when the request completes.

`Q21_BLOCKS=0` and `Q21_WAVE=0` both bypass vectorized WMMA. Neither switch disables the FP32 encoder kernel, prefix transfers or Windows weight read-ahead.

## Beta 8 Radeon kernels

Beta 8 and Beta 7 share the same requirements. Both target Windows, 16 GB Radeon gfx1200, PyTorch `2.9.1+rocm7.2.1` and BF16 inference without autocast. They require HIPRTC and the verified ComfyUI Qwen and attention implementations. The portable backend skips these kernels.

Use Q8_0 with one matching reference, batch 1, a direct Euler / simple sampler, CFG above 1 and 4128 image tokens (for example, 768×1376). Leave `Q21_RESIDENT_GIB=auto`. The [host cache conditions](#gguf-memory-controls) must be met and the weight budget must change. Check for `[Q21] Native host prefix cache, unchanged precision`. The 4096-token case can still use that cache. The kernels described here require 4128 target rows.

| Log entry | Operation |
|---|---|
|`Verified layout ('WMMA'`|Packs keys and values, then computes scaled query–key products, online softmax and the weighted sum of values. Both matrix products use Radeon WMMA instructions with BF16 operands and FP32 accumulators. The output is BF16.|
|`Verified layout ('Q8 tile'`|Unpacks, transposes and reorders Q8_0 weights in 256×32 tiles. The decoder preserves the FP16 scale multiplication and BF16 rounding. PyTorch performs the standard matrix multiplication. Supported weight shapes are 4096×4096, 12288×4096 and 4096×12288.|

At first use for each operation and shape in a sampling run, the engine checks every output byte against the previous implementation. A mismatch disables that optimization for the shape. These checks apply to individual operations. See [benchmarks](BENCHMARKS.md) for comparisons of decoded images.

Set these environment variables before starting ComfyUI.

| Setting | Effect |
|---|---|
|`Q21_WAVE_ATTN=0`|Disable WMMA attention only.|
|`Q21_WAVE_GEMM=0`|Disable the tiled Q8_0 weight layout only.|
|`Q21_WAVE=0`|Restore the Beta 7 attention and Q8_0 projection paths.|
|`Q21_BLOCKS=0`|Disable both Beta 7 and Beta 8 kernels without changing cache placement.|

The separate `Q21_GPU_PREFIX=0` switch disables the partial GPU cache introduced in Beta 6.1. Both versions' kernels can still run when all reference blocks are in system RAM. Disabling the host policy with `Q21_HOST_PREFIX=0` also bypasses the Beta 7 and Beta 8 kernels.

## Beta 7 Radeon kernels

| Log entry | Operation |
|---|---|
|`Verified layout ('join'`|Copies the BF16 bits of the 4128–4640 cached rows and the 4128 current rows directly into head order, preserving token order for each of the 32 attention heads.|
|`Verified layout ('SwiGLU'`|Looks up PyTorch's SiLU result for each BF16 gate value, preserving BF16 rounding before the FP32 multiply and the final conversion to BF16. This requires the stock, unfused feed-forward module.|

## GGUF memory controls

On the verified Windows gfx1200 profile, a guided reference edit can also cap a stock encoder of at least 8 GiB on a 15–17 GiB adapter. When the measured memory outside PyTorch leaves less than 12 GiB for PyTorch, Beta 4 subtracts 3 GiB for temporary buffers and clamps resident encoder weights to 4–7 GiB. The cap is scoped to encoding and preserves any lower native budget. It is independent of the denoiser weight limit. It trades some layer transfers for a smaller working set. The cap is skipped if the counter is unavailable, `Q21_ENCODER_BUDGET=0` or `Q21_RESIDENT_GIB=0`.

The reference attention path requires the verified Qwen and PyTorch attention sources, 32 heads, BF16, batch 1 and 4128 target rows with a 4128–4640 row prefix. Custom attention backends and preexisting overrides keep their own behavior. `Q21_PREFIX=0` disables both the prefix layout and the host cache policy below. `Q21_PACK_KV=0` disables the attention layout optimizations but leaves the host cache policy available.

The automatic weight budget is scoped to one sampling call on the verified Windows gfx1200 layout path with about 16 GiB of VRAM. It applies to compatible GGUF denoisers of at least 6 GiB on recognized direct Euler / simple graphs. It uses the largest adapter memory counter on single-GPU ROCm setups and discounts PyTorch's reserved pool. This estimate can change as applications start or stop. Without a usable counter, the profile limits resident weights to 8.5 GiB. The loader can choose less.

With a usable counter, the initial budget leaves 1.75 GiB for text-only generation, 3.5 GiB for CFG 1 reference edits and 6 GiB for other supported reference edits, subject to a 1 GiB minimum and an 8.5 GiB maximum for resident weights. These figures are estimates. Other applications can still cause the driver to use shared memory.

Beta 6 can move the two reference caches to system RAM at the native BF16 precision. This requires the verified Q8_0 model, one matching reference, batch 1, Euler / simple, CFG above 1, 4096 or 4128 image tokens and distinct positive and negative text lengths up to 512 tokens each. The initial automatic weight budget must be at least 2 GiB and below 6 GiB. When the host cache fits, the engine can spend up to 2 GiB more on weights, capped at 7.5 GiB. `Q21_HOST_WEIGHTS=0` restores the 4.5 GiB cap. `Q21_HOST_PREFIX=0` disables the host policy altogether.

The host cache needs about 4 GiB plus at least 3 GiB of headroom. When RAM is tight, the engine first asks ComfyUI to release inactive cache entries. If necessary it can also release reusable outputs of the current graph, so the next run may reload models or recompute nodes. It checks available memory after each attempt and retains the original placement if RAM is still insufficient. Set `Q21_RAM_RETRY=0` to skip eviction and use only immediately available RAM.

Beta 6.1 checks dedicated GPU memory again after loading the verified Q8_0 denoiser. With a weight budget of at least 7368 MiB and at least 7367 MiB of loaded weights, the engine may keep a BF16 prefix of up to ten blocks per slot on the GPU. It budgets for two conditioning slots and reserves an estimated 2.25 GiB for working space including first-block allocations. Per-slot allocations are contiguous. The log line `GPU prefix layers per slot` gives the planned count. The native cache handles all remaining blocks. If a buffer allocation fails, that slot uses native storage.

The policy requires the verified Qwen, attention and cache implementations. The extra GPU memory can be counterproductive if another application starts using the GPU during sampling. Set `Q21_GPU_PREFIX=0` to restore Beta 6 placement. This optimization does not share reference data across sampling runs.

- Set `Q21_RESIDENT_GIB=0` before launch to remove the additional weight limit. The default is `auto`. A positive value sets a per-denoiser budget in GiB on compatible CPU-offload patchers. Activations, caches, transfer buffers, CLIP and the VAE require additional space. This setting does not guarantee that a workflow will fit.
- Use `--reserve-vram 3` to set ComfyUI's general reserve to 3 GiB. The Radeon launcher still defaults to 1.5 GiB.
- Run `tools/check_weights.py` with `--all` to check every supported two-dimensional weight matrix against the installed ComfyUI-GGUF. The BF16 path uses a read-only view of the stored bits during inference. It does not recover information lost in a quantized checkpoint.
- For timing, keep the graph, seed, sampler, text encoder, VAE and input image fixed. Pass `--uncached --reserve-vram 3` to `tools/benchmark.py` to reproduce the cache and reserve settings used in the precision tests. Compare RGB equality only within one model and one workflow.
