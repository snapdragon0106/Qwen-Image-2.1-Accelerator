# Reproducing a comparison

## Beta 17

**Every repeat portrait edit finished in under 90 seconds** (79.58–82.08 s). The 21 paired runs covered 22,102,016 pixels with zero RGB differences. All 25 steps ran in each comparison.

![Generation times with and without the accelerator](beta17-en.svg)

The upper chart uses the same 0–1,100 s scale throughout. Stock and Beta 9 come from the Beta 9 study, Beta 15 from the Beta 16 study, and Beta 16 and 17 from this study. Prompts, references, free VRAM and background activity varied between studies. The lower chart shows only within-study comparisons. This is why Beta 16 has two sets of first-run times. A direct stock-to-17 speedup cannot be inferred from these studies.

| UC Q8_0 workload | Pairs | Beta 16 median | Beta 17 median | Time saved |
|---|---:|---:|---:|---:|
| First text prompt, 1024×1024 | 3 | 77.47 s | 69.56 s | 10.2% |
| Changed text prompt | 6 | 76.27 s | 61.69 s | 19.1% |
| First portrait edit, 768×1376 | 3 | 103.81 s | 96.91 s | 6.7% |
| Changed portrait instruction | 6 | 93.20 s | 80.44 s | 13.7% |
| First short portrait prompt | 1 | 103.96 s | 95.30 s | 8.3% |
| First square edit, 1024×1024 | 1 | 101.10 s | 90.81 s | 10.2% |
| Changed square edit | 1 | 90.41 s | 78.42 s | 13.3% |

[Trial data](beta17-trials.json) · Windows, RX 9060 XT 16 GB, PyTorch 2.9.1+rocm7.2.1, Euler/simple, CFG 4, denoise 1, seed 20261017. Run each version separately with `--reuse-reference`. Start a fresh server for each first run, then change the instruction while retaining the same photo. We measured ComfyUI execution through saving, excluding startup and queue time. Cached nodes matched within pairs. Other app GPU samples stayed below 0.45% excluding OS compositing and system processes. The original photos are private.

Beta 17 combines Q8 projections, tunes attention and reuses verified portions of the reference encoder and initial negative prediction. Gains depend on the device and available memory.

### Keep the face unchanged during a clothing edit

For a 941×1672 portrait in the ComfyUI input directory, this example protects the top 778 rows. Adjust the boundary below the chin for your own photo. Use Python with Pillow and load the generated JSON in ComfyUI.

```sh
python tools/portrait_workflow.py ComfyUI/input/reference.png --keep-top 778 --out shirt-edit.json
```

The workflow generates a 768×768 lower crop and blends it into the original. The protected 732,098 pixels matched the input. Initial edits took a median 58.75 s and repeat edits 47.70 s (four runs each). This changes the generation area and is excluded from the full-frame chart. A fixed crop can cut off wrists or cross long hair. Use full-frame editing when the head or camera moves.

## Beta 16

**107.00s → 92.61s for a repeat edit on a 16 GB Radeon. Every RGB pixel matched across 10 paired tests.**

We changed the requested coat color from green to burgundy while keeping the photo and negative prompt fixed. Beta 16 saved 14.39 seconds per edit at the median. The sampler still ran all 25 steps.

| UC Q8_0 workload | Pairs | Beta 15 median | Beta 16 median | Time saved |
|---|---:|---:|---:|---:|
| Text only, 1024×1024 | 3 | 80.69 s | 78.19 s | 3.1% |
| Teapot recolor, 1024×1024 | 2 | 105.69 s | 100.02 s | 5.4% |
| First portrait edit, 768×1376 | 2 | 110.65 s | 103.38 s | 6.6% |
| Same portrait, new coat color | 2 | 107.00 s | 92.61 s | 13.4% |
| Same portrait, new negative prompt | 1 | 108.16 s | 96.78 s | 10.5% |

Beta 16 tunes encoder matrix multiplication on gfx1200, attention K/V layout, first-step Q8 processing and VRAM budgeting. To test repeated edits, launch with `Start-QwenImage-Fast.cmd --reuse-reference` and change the prompt while keeping the reference fixed.

Windows, RX 9060 XT 16 GB, PyTorch 2.9.1+rocm7.2.1, Euler/simple, CFG 4, denoise 1, seed 20261017. We compared decoded RGB pixels for matching workflows. Small samples, especially the single negative-prompt pair, limit how well these numbers predict other runs. Text-only timings varied.

[Trial data](beta16-trials.json)

## Beta 15

One fresh server per run, 1024×1024, seed 20261017, 1.5 GiB VRAM reserve, RX 9060 XT 16 GB. We generated a red teapot or edited it to blue. Times cover job execution through saving. The graphs matched within each pair, with no cached nodes. All decoded RGB pixels matched.

| Task | Beta 14 | Beta 15 | Time saved |
|---|---:|---:|---:|
| UC Q8_0 edit, Euler 25, CFG 4 | 542.111 s | 138.393 s | 74.5% |
| UC Q4_K_M text, Euler 25, CFG 4 | 94.634 s | 84.315 s | 10.9% |
| Omni Q8_0 Turbo 4 edit, CFG 1 | 71.374 s | 64.734 s | 9.3% |

Another ComfyUI server was idle. Background GPU usage averaged 6.86% vs 4.39% during the UC edit. Its unusually large gain reflects a memory threshold. Beta 14 had a 2042.5 MiB weight budget, below the 2048 MiB cutoff. Beta 15 accepts 1536 MiB with enough host RAM, kept 3869.9 MiB of weights resident and streamed 1488 BF16 blocks. Checked attention and square vision kernels also ran. Individual contributions were not isolated.

UC Q8_0 text keeps the Beta 14 loading path. Two experimental variants took 93.942 vs 93.225 s and 99.726 vs 96.974 s, so neither shipped. [Trial data and RGB hashes](beta15-trials.json) include both rejected trials as 5-uc-a and 5-uc-b.

Tested on Windows 11, RX 9060 XT 16 GB (gfx1200), Python 3.12, PyTorch 2.9.1+rocm7.2.1, ComfyUI 0.41.0, comfy-kitchen 0.2.37 and ComfyUI-GGUF 373048b. The example workflows use the following filenames. Select your own legally obtained files or update the workflow inputs to match.

| Loader | Example file |
|---|---|
| UnetLoaderGGUF | qwen-image-2.1-UC-Q4_K_M.gguf |
| CLIPLoader | qwen3vl_8b_int8_convrot.safetensors |
| VAELoader | qwen_image_2.1_vae_bf16.safetensors |

## Beta 14 vs Beta 13

Windows 11, RX 9060 XT 16 GB, ComfyUI 0.41.0, PyTorch 2.9.1+rocm7.2.1, Omni step 90000 Q8_0, 1024×1024, seed 20261017, 1.5 GiB VRAM reserve. Run each linked README workflow in a fresh server with `--reuse-reference`. Measure execution start through successful save, excluding server startup. Use the same reference and graph in both runs. The edit changed a teapot from red to blue. The private input is not bundled.

| Workflow | Beta 13 seconds | Beta 14 seconds | Time saved | RGB pixels changed |
|---|---:|---:|---:|---:|
| Standard edit, 35 steps, er_sde / simple, CFG 5 | 273.032 | 177.539 | 35.0% | 0 |
| Turbo edit, 8 steps, Euler / simple, CFG 1 | 123.029 | 103.546 | 15.8% | 0 |
| Turbo text, 4 steps, Euler / simple, CFG 1 | 33.058, 32.853 | 30.956, 32.501 | 3.7% mean | 0 in both pairs |

Each edit ran once per version. Text ran twice in opposite orders. A second idle ComfyUI server retained some VRAM and background rendering varied. On the standard edit, sampling including model loading went from 242.933 to 147.652 seconds. Comparisons use the local Beta 13 build. Beta 13 has no public release. To isolate the new paths on Beta 14, disable both `Q21_SQUARE_REFERENCE=0` and `Q21_TURBO_LAYOUT=0`. This is a diagnostic approximation. The older stock comparison below uses a different model and workflow.



## Run your own test

Place your own reference at `ComfyUI/input/qwen_edit_example_teapot.png`. The sample prompts describe a teapot. For different inputs, edit both API workflow files in workflows before running either mode. Use the same ComfyUI Python environment for both. Run the following from the repository root with other GPU jobs idle.

```sh
python tools/benchmark.py --comfy ../ComfyUI --workflows workflows --out metrics/run1 --modes stock hip
python tools/benchmark.py --comfy ../ComfyUI --workflows workflows --out metrics/run2 --modes hip stock
python tools/compare.py metrics/run2/stock metrics/run2/hip
```

Each mode starts a separate local server and actually generates two images. Always use a fresh output directory. Inspect `console.log` for the backend, any fallback and feature checks. Keep the metrics directory private. It contains prompts, images and local paths.

## Beta 9 vs stock ComfyUI-GGUF with Q8_0

On the RX 9060 XT 16 GB above, we ran the same workflow within each pair with this extension disabled (stock) and enabled (Beta 9). Each cell represents one accepted run. Times include model loading, encoding, sampling, decoding and saving, excluding server startup and queue time.

| Task | Stock | Beta 9 | Speedup | Time saved | RGB pixels changed |
|---|---:|---:|---:|---:|---:|
| Text to image, 1024 × 1024, red ceramic teapot | 1,016.281 s | 101.821 s | 9.98× | 89.98% | 0 / 1,048,576 |
| One reference, 768 × 1376, portrait clothing edit | 1,082.756 s | 111.070 s | 9.75× | 89.74% | 0 / 1,056,768 |

Use Qwen Image 2.1 UC Q8_0 with the encoder and VAE above, seed 20261017, 25 steps, CFG 4, Euler, simple scheduler and denoise 1.0. Restart the test server before each run. Keep the same PyTorch attention, disabled pinned memory, disabled async offload and 1.5 GiB VRAM reserve on both sides. For stock, omit the extension's extra model paths configuration and check that the engine does not load. Keep ComfyUI-GGUF enabled. Compare decoded RGB arrays, since PNG metadata can differ.

We sampled Windows GPU engine counters roughly every 1.3 seconds, excluding the test process, System, dwm and csrss. We rejected runs when other applications reached 2% combined usage in any sample. The highest accepted sample was 1.21%. Sampling can miss short bursts. A separate idle ComfyUI server remained open throughout.

These ratios apply to these two inputs and this memory configuration. During sampling in the text-only test, shared GPU memory snapshots showed about 1.96 GiB for stock and 0.24 GiB for Beta 9. Memory pressure may have amplified the difference. These snapshots are not peaks. The two exact matches do not establish parity for all inputs. Private reference material is excluded.

## Radeon reference edits with Chrome minimized and visible, v0.3.0-beta.9

Beta 9 uses FP32 HIP matrix multiplication in the Qwen3-VL encoder, vectorized BF16 rounding in WMMA attention, two staging buffers for reference transfers and concurrent weight read-ahead. See [requirements and switches](PLATFORMS.md#beta-9-reference-edits).

| Condition | Beta 8 (s) | Beta 9 (s) | Saved (s) | Time saved | Changed RGB pixels |
|---|---:|---:|---:|---:|---:|
| Chrome minimized | 146.359 | 116.613 | 29.746 | 20.3% | 0 |
| Chrome visible | 142.064 | 113.557 | 28.507 | 20.1% | 0 |

| Condition | Encoder 8 (s) | Encoder 9 (s) | Sampling 8 (s) | Sampling 9 (s) |
|---|---:|---:|---:|---:|
| Chrome minimized | 40.823 | 24.142 | 101.353 | 88.307 |
| Chrome visible | 40.292 | 23.332 | 97.836 | 86.262 |

Total time starts at workflow execution and ends after PNG saving. It excludes server startup and queue time. Encoding includes CLIP unload. Sampling includes denoiser loading. Each run started a fresh ComfyUI process with no cached node outputs. Both baselines preceded the release candidate. After fixing the read-ahead worker’s memory lifetime, we retested Beta 9 with Chrome visible and then minimized. Earlier development trials are excluded. There was one run per version and condition using the same 807-character clothing and background edit. Both save nodes produced the same RGB bytes in all four runs.

- Windows 11, RX 9060 XT 16 GB, 32 GB system RAM, PyTorch 2.9.1+rocm7.2.1, Q8_0, one reference at resolution 1024, 768×1376 output, seed 20261017, batch 1, CFG 4, 25 Euler steps, simple schedule, denoise 1, 1.5 GiB VRAM reserve.
- Windows GPU engine counters excluded desktop and system activity. Per-engine readings of 0.005% or less were counted as zero. With Chrome minimized, other applications peaked at 0.024% on Beta 8 and 0.401% on Beta 9. With Chrome visible, its mean activity was 0% and 0.001%, respectively. Chrome was in the foreground for 149/149 and 118/118 samples. No competing compute job was detected. This was an open page without scripted interaction or video playback tests.
- Both Beta 9 runs verified twelve FP32 layouts and two attention lengths on first use. They streamed 1056 and 1056 reference blocks, respectively. Timings are for this workflow only. They do not predict text-only speeds, heavy browser activity or other GPUs.

To compare on your hardware, put the [Beta 8](https://github.com/snapdragon0106/Qwen-Image-2.1-Accelerator/releases/tag/v0.3.0-beta.8) and [Beta 9](https://github.com/snapdragon0106/Qwen-Image-2.1-Accelerator/releases/tag/v0.3.0-beta.9) folders beside the same ComfyUI installation. Start one launcher at a time. Use your own portrait-oriented reference and set the direct reference workflow to Q8_0 and the settings above. Fix the seed and check the output dimensions. Restart between runs, repeat with the same Chrome page visible, and record both execution times and decoded RGB differences. The example workflow defaults above use a different model and prompt.

## Q8_0 reference editing on Radeon, v0.3.0-beta.8

Beta 8 uses Radeon WMMA instructions for both matrix products inside attention, with an online softmax. Another HIP kernel dequantizes and transposes Q8_0 weights in 256×32 tiles before PyTorch's linear operation. Both attention lengths and all three projection shapes passed first-use byte comparisons in each edit. Set `Q21_WAVE=0` before launch to return to Beta 7 operations.

| Prompt and seed | Sampling 7 (s) | Sampling 8 (s) | Total 7 (s) | Total 8 (s) | Total time saved | Changed RGB pixels |
|---|---:|---:|---:|---:|---:|---:|
| 1162 chars, 20261018 | 117.452 | 102.172 | 163.199 | 149.723 | 8.3% | 0 |
| 807 chars, 20261017 | 117.175 | 100.890 | 162.179 | 145.414 | 10.3% | 0 |
| Mean | 117.31 | 101.53 | 162.69 | 147.57 | 9.3% | 0 |

Sampling includes denoiser loading. Mean sampling time fell by 15.78 s (13.5%). Total time covers execution through PNG saving, excluding server startup and queue time. Encoding and other stages also vary, so the full 15.12 s difference cannot be attributed to the kernels. There was one run per version per input.

The two edits changed the clothing color and background in the same portrait. Each pair used identical inputs, graph and seed. Both save nodes matched across versions after RGB decoding. The longer prompt ran on Beta 7 first, the shorter on Beta 8 first. Each run started one fresh ComfyUI process without reusing node outputs.

- Windows 11, RX 9060 XT 16 GB, 32 GB system RAM, PyTorch 2.9.1+rocm7.2.1, Q8_0, one reference at resolution 1024, output 768×1376, batch 1, CFG 4, 25 Euler steps, simple schedule, denoise 1, 1.5 GiB VRAM reserve.
- Both versions kept 7367.9 MiB of denoiser weights and ten reference blocks per conditioning slot on the GPU. Median dedicated memory in table order was 12236 → 12067 MiB, 12396 → 12228 MiB from 75 s after start to 7 s before completion.
- Across 653 GPU samples, other applications peaked at 1.35% excluding Windows desktop and system activity. No competing GPU compute job was detected.
- The new kernels target eligible reference edits only. This test does not measure text-only generation.

### Isolated operator checks

From the repository root, run `python tools/bench_wave.py` with the same Windows ROCm Python and attention settings as the launcher. The script uses synthetic tensors, verifies BF16 bytes before timing and prints median times with alternating order. It also tests a separate WMMA matrix multiplication for the last 32 projection rows. Even with both weight orders already available, splitting the full projection did not consistently improve latency. Only the benchmark loads `gemm_probe.hip`. The production projection uses PyTorch for the product.

The following synthetic measurements were taken separately, after the monitored image runs. Each time is the median of eight synchronized groups of four calls, divided by four. All eight pairs matched bit for bit. These isolated calls have different memory and clock conditions from a full generation.

| Operation | Baseline (ms) | Candidate (ms) |
|---|---:|---:|
| Attention including K/V packing, 4368 prefix rows | 22.666 | 15.143 |
| Attention including K/V packing, 4245 prefix rows | 22.394 | 15.222 |
| Attention including K/V packing, 4303 prefix rows | 22.156 | 15.292 |
| Q8_0 decode and linear, 4096×4096 | 3.390 | 3.222 |
| Q8_0 decode and linear, 12288×4096 | 11.868 | 10.274 |
| Q8_0 decode and linear, 4096×12288 | 8.287 | 7.101 |
| Experimental projection, last 32 rows only | 0.157 | 0.129 |
| Full 4128-row projection vs experimental split | 2.634 | 2.749 |

## Q8_0 reference editing on Radeon, v0.3.0-beta.7

Beta 7 combines the key/value join with the attention layout change. A second HIP kernel uses PyTorch's BF16 SiLU values to preserve the intermediate rounding in SwiGLU. Both operations passed the first-use byte comparisons during both edits. Set `Q21_BLOCKS=0` before launch to keep the Beta 6.1 operations and the same cache policy.

| Prompt and seed | Sampling 6.1 (s) | Sampling 7 (s) | Total 6.1 (s) | Total 7 (s) | Total time saved | Changed RGB pixels |
|---|---:|---:|---:|---:|---:|---:|
| 1162 chars, 20261018 | 119.275 | 116.996 | 165.302 | 160.836 | 2.7% | 0 |
| 807 chars, 20261017 | 118.820 | 115.967 | 163.488 | 161.261 | 1.4% | 0 |
| Mean | 119.05 | 116.48 | 164.40 | 161.05 | 2.0% | 0 |

Sampling includes denoiser loading. Mean sampling time fell by 2.57 s (2.2%). Total time covers execution through PNG saving, excluding server startup and queue time. Encoding and other stages also vary, so the full 3.35 s difference cannot be attributed to the kernels. There was one run per version per input.

The two edits changed the clothing color and background in the same portrait. Each pair used identical inputs, graph and seed. Both save nodes matched across versions after RGB decoding. The longer prompt ran on Beta 6.1 first, the shorter on Beta 7 first. Each run started one fresh ComfyUI process without reusing node outputs.

- Windows 11, RX 9060 XT 16 GB, 32 GB system RAM, PyTorch 2.9.1+rocm7.2.1, Q8_0, one reference at resolution 1024, output 768×1376, batch 1, CFG 4, 25 Euler steps, simple schedule, denoise 1, 1.5 GiB VRAM reserve.
- Both versions kept 7367.9 MiB of denoiser weights and ten reference blocks per conditioning slot on the GPU. Median dedicated memory in table order was 12180 → 12236 MiB, 12138 → 12396 MiB from 75 s after start to 7 s before completion.
- Across 686 GPU samples, other applications peaked at 1.455% excluding Windows desktop and system activity. No competing GPU compute job was detected.
- The new kernels target eligible reference edits only. This test does not measure text-only generation.

## Q8_0 reference editing on Radeon, v0.3.0-beta.6.1

With enough dedicated VRAM available after loading the denoiser, Beta 6.1 keeps up to ten blocks of BF16 keys and values per conditioning slot on the GPU. The remaining blocks stay in host RAM. The GPU allocation uses one contiguous buffer per slot. Set `Q21_GPU_PREFIX=0` before launching to restore the Beta 6 placement policy.

| Reference edit | Beta 6 (s) | Beta 6.1 (s) | Time saved | Changed RGB pixels |
|---|---:|---:|---:|---:|
| 1162 characters, seed 20261018 | 170.041 | 165.307 | 2.8% | 0 |
| 807 characters, seed 20261017 | 166.873 | 165.013 | 1.1% | 0 |
| **Mean** | **168.46** | **165.16** | **2.0%** | **0 in both pairs** |

We ran both versions again on the same RX 9060 XT 16 GB with 32 GB of RAM. The two portrait edits used the same conditions as the Beta 6 tests below. Beta 6 ran before Beta 6.1 for both reported pairs. The shorter input also ran on Beta 6.1 before Beta 6. That 164.175 s trial matched every pixel but was excluded from the timing summary because GPU sampling had a 3.875 s gap. We repeated that trial. Each run used a fresh ComfyUI process with no other server running. Both save nodes matched pixel for pixel within each pair. Times cover execution through PNG saving. One run per version per input cannot establish a typical speedup.

For the longer instruction, median dedicated GPU memory rose from 10829 to 12180 MiB. For the shorter instruction it rose from 10797 to 12138 MiB. Median shared GPU memory stayed at 103 MiB in all four runs, measured from 75 seconds after the start until 7 seconds before the end. Other applications peaked at 2.83% GPU usage across 699 samples, excluding Windows desktop and system activity. No other GPU compute workload was detected. This change targets compatible reference workflows only.

## Q8_0 reference editing on Radeon, v0.3.0-beta.6

Beta 6 includes the system RAM cache introduced in the internal Beta 5 build and the memory recheck from Beta 5.1. The table compares **Beta 6 with the internal Beta 5.1 build**. Beta 4 was the previous public release. The older measurements below used different workloads and memory conditions, so their percentages cannot be combined with this comparison.

| Test | Beta 5.1 (s) | Beta 6 (s) | Time saved | Changed RGB pixels |
|---|---:|---:|---:|---:|
| Reference A, 807 characters, seed 20261017 | 182.598 | 167.210 | 8.4% | 0 |
| Reference B, 1162 characters, seed 20261018 | 186.604 | 168.651 | 9.6% | 0 |
| **Reference mean** | **184.60** | **167.93** | **9.0%** | **0 in both pairs** |
| Text only, 1024×1024, CFG 1 | 59.419 | 58.787 | 1.1% | 0 |

Each pair used the same workflow, model files and seed. The two edits changed clothing color and background in the same portrait. We checked the reference file hash across runs. Both edits used a single reference at resolution 1024, 768×1376 output, batch 1 and CFG 4. A ran Beta 5.1 first and B ran Beta 6 first. Both save nodes produced identical decoded RGB pixels within each pair. The text-only still life was a separate check. One run per version gives too little evidence to attribute a 0.632-second difference to the engine.

The system above had 32 GB of RAM. Each of the six included runs used a single fresh ComfyUI process, automatic placement, a 1.5 GiB VRAM reserve, Q8_0, 25 Euler steps, simple scheduling and denoise 1. We measured execution through PNG saving, excluding startup and queue time. No node outputs were reused. Windows GPU counters sampled about once per second showed a peak of 0.532% for other applications, excluding the test process and Windows desktop and system activity. No other GPU compute job was detected. Two additional Beta 5.1 runs of B (187.531 and 185.747 seconds) were excluded because browser activity briefly pushed other applications above 5%. Desktop rendering and file read times still vary.

Beta 6 kept 7367.9 MiB of denoiser weights on the GPU in both edits, up from 4549.9 MiB. Sampling including model loading fell from 138.360 to 122.067 seconds for A and from 136.793 to 122.545 seconds for B. Median shared GPU memory for the process was 103 MiB in all four edits, measured from 75 seconds after execution started until 7 seconds before it ended. Beta 6 briefly reached 2692 MiB near completion. In B, 1286 combined image and text rows exceeded the previous limit of 1280. Beta 6 verified three FP32 projection shapes against the original computation byte for byte.

To check placement, leave `Q21_RESIDENT_GIB=auto` and look for `[Q21] Native host prefix cache, unchanged precision` and `[Q21] Denoiser weights`. The first line indicates that both BF16 reference caches use system RAM. If RAM is low, ComfyUI may evict reusable node outputs and the engine measures available RAM again. Set `Q21_RAM_RETRY=0` to skip eviction or `Q21_HOST_PREFIX=0` to disable automatic host placement. Setting `Q21_HOST_WEIGHTS=0` restores the 4.5 GiB weight ceiling while retaining the new encoder optimizations. It does not recreate the complete Beta 5.1 build.

The public example workflows use Q4_K_M by default. To test this configuration, select Q8_0, use a qualifying reference and CFG, and compare fresh runs with matching settings. See the [eligibility criteria](README.md#beta-6-reference-edits). The original inputs are not included. Timings and output equality apply only to the tested cases.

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
