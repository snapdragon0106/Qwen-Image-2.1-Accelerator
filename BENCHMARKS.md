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

## Reference attention and encoder memory on Radeon, v0.3.0-beta.4

The test changed a coat color in one synthetic portrait. Each pair used the same input bytes and graph, with Q8_0, a single reference at resolution 1024, 768×1376 output, batch 1, 25 Euler steps, simple scheduling, CFG 4, denoise 1 and a 1.5 GiB VRAM reserve. We changed the seed for the second pair and reversed the version order. Each run used a fresh server, with no node cache hits and no negative conditioning reuse. Timing includes loading, encoding, sampling and two PNG saves. Server startup and queue time are excluded.

| Run order | Beta 3 (s) | Beta 4 (s) | Time saved | Changed RGB pixels |
|---|---:|---:|---:|---:|
| Seed 20261017, 3 then 4 | 408.751 | 259.326 | 36.6% | 0 |
| Seed 20261018, 4 then 3 | 354.068 | 287.560 | 18.8% | 0 |
| Mean | 381.410 | 273.443 | 28.3% | 0 |

The ratio of mean times was 1.39×. Encoding through CLIP unload averaged 85.27 s and 41.86 s respectively. Sampling including denoiser loading averaged 292.21 s and 226.36 s. Beta 4 checked both attention shapes on every run. For each seed, every RGB byte matched across versions for both SaveImage and SaveImageAdvanced. Different seeds produced different images. This small sample cannot guarantee other timings or identical output on other inputs.

Windows GPU counters were sampled about once per second on the RX 9060 XT. The sum of other application engine activity stayed below 5% in all 1,363 samples (observed peak 1.66%). This excludes the benchmark process and Windows desktop/system processes. No other compute job was detected. Trials with sustained background activity were excluded. An idle ComfyUI server remained open in both conditions, holding about 2.2 GiB of dedicated VRAM. A machine with more available memory may benefit less from partial encoder loading.

In a separate functional check of the optional negative cache, we changed only the positive prompt for the second edit. Both Beta 4 runs used a fully loaded encoder, a 384×672 output and one step. With caching enabled, the second edit logged a hit. Both edits matched the cache-disabled outputs byte for byte in RGB. The input image and three loaders were reused on the second edit in both runs. This was a correctness check only. It contributes no timing data to the table.

To test your own reference, use the same local input in both versions, reverse their order on a second seed, and compare decoded pixels. Use separate output directories and check the logs for `Verified layout ('prefix'` and `Encoder weights`. The public teapot example uses different content and may exercise different shapes.

## Guided reference edits on Radeon, v0.3.0-beta.3

Beta 3 recognizes the direct Euler / simple graph for guidance values such as CFG 4. It runs both text conditions and reuses only the common vision features. It releases the reference VAE before CLIP and unloads CLIP before sampling. On the profiled 16 GiB card the weight budget leaves room for two reference prefixes. The 4128-patch projection and 4128-row BF16 layout now cover 768×1376 images. For 1070–1280 combined image and text rows the FP32 linear path uses 512 output columns, with a byte check at first use per shape per encode.

We used one synthetic portrait and changed the color of a coat. Both versions used the same reference, prompts, Q8_0 model, 1024 reference resolution, 768×1376 output, batch 1, 25 Euler steps, simple scheduling, CFG 4, denoise 1 and a 1.5 GiB VRAM reserve. We fixed the seed and repeated that input with the version order reversed. Each run started a fresh process and loaded all three models. Timing starts at execution and includes both PNG saves, excluding queue time and server startup.

| Order | Beta 2 (s) | Beta 3 (s) | Changed RGB pixels |
|---|---:|---:|---:|
| Beta 2 then Beta 3 | 772.737 | 285.934 | 0 |
| Beta 3 then Beta 2 | 1166.959 | 275.151 | 0 |

Mean time went from 969.848 to 280.543 seconds (3.46×, 71.1% less time). All eight PNGs from the two save nodes across four runs decoded to the same RGB bytes. No node outputs were reused. Both Beta 3 runs logged a vision cache miss for the positive prompt and a hit for the negative prompt.

An idle second ComfyUI server remained open. Desktop GPU activity varied and was higher in both Beta 2 runs. The second Beta 2 run overlapped substantial activity from other applications. The ratios cannot isolate the effect of the code change. Sampled peak shared GPU memory for the test process was 8484 and 9266 MiB on Beta 2 and 2692 MiB on both Beta 3 runs. This is a whole-workflow result for a single input under memory pressure. The two repetitions do not establish a typical speedup, faster individual sampling steps or output equality on other prompts.

## Long reference edits on Radeon, v0.3.0-beta.2

Beta 1 split FP32 output channels into blocks of 512. At some combined image and text lengths, ROCm produced different low bits than the original linear operation. The byte check caught the difference and used the original operation. Beta 2 uses 1024 columns at 576 rows, 512 at 577–704, and 128 at 705–768. It keeps the first-call byte check per shape per encode. Outside this range the reference linear operation stays unchanged. The row count includes image features and cannot be inferred from the prompt length alone.

On the Windows Radeon setup above, we compared Beta 1 and Beta 2 with a single 1024×1024 reference, Q8_0, 734 combined rows and 768×768 output. Each fresh process ran one excluded warm-up, then two edits with node and vision caches disabled. We used 25 Euler steps, simple scheduling, CFG 1 and a 3 GiB VRAM reserve. We ran Beta 1 then Beta 2, then reversed both version and seed order.

| Pair | Seed | Beta 1 (s) | Beta 2 (s) | Different RGB pixels |
|---|---:|---:|---:|---:|
| A | 20261017 | 59.780 | 56.202 | 0 |
| A | 20261018 | 59.672 | 56.302 | 0 |
| B | 20261018 | 58.225 | 55.260 | 0 |
| B | 20261017 | 58.086 | 55.200 | 0 |

Mean time through saving fell from 58.94 to 55.74 seconds (5.4%). The encoder stage including CLIP unloading fell from 20.17 to 17.11 seconds (15.1%). Other desktop GPU activity was higher during the Beta 1 runs, so the observed difference includes background noise. These four pairs cover two unique seeds and one edit. They do not establish a speedup or pixel equality for other inputs.

All 12 affected shape checks fell back in Beta 1 and passed in Beta 2. On synthetic FP32 inputs, the new tiled result matched the original byte for byte for each of 193 lengths and three weight shapes. To run the boundary regression on the tested Radeon setup, set `Q21_TEST_HIP=1` and run `python -m unittest discover -s tests -p test_reference.py`. For real edits look for `Verified layout ('reference', 734, ...)` with the actual combined row count. Do not suppress mismatch warnings.

## One machine, two runs per mode

These earlier measurements used the same engine code with a portrait prompt and a fixed portrait for a green coat edit. The sample teapot workflows exercise the same paths with different content. The original inputs are not distributed. Do not expect the same timings.

| Task | Stock ComfyUI (s) | HIP (s) | Mean time ratio | Different RGB pixels |
|---|---|---|---|---|
| Text only, 1024×1024 | 149.489 / 165.786 | 56.974 / 54.768 | 2.82× | 0 |
| One reference, 768×768 | 617.539 / 619.254 | 42.779 / 41.537 | 14.67× | 0 |

Seed 20261017, Euler, simple, CFG 1, 25 steps. Timings include execution through saving, excluding queue and server startup. The text job ran first. Editing reused the three loader nodes in both modes. Vision feature cache misses were verified. One stock edit with competing GPU activity was excluded and rerun after a fresh text job. Windows display and system work continued.

The stock edit was unusually slow. One sample showed 14,335 MiB dedicated and 1,202 MiB shared GPU memory for the stock process. Memory pressure may have contributed. This ratio describes the complete workflow in this configuration, not a kernel speedup or a prediction for other machines.
