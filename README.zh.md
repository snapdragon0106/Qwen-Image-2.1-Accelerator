# Qwen Image 2.1 Radeon 版

[English](README.md) · [测试与复现](BENCHMARKS.md) · [参与开发](CONTRIBUTING.md)

**同一张照片再次编辑从 93.20 秒缩短到 80.44 秒，21 组对照测试的所有像素完全一致。**

[Beta 17 实测](BENCHMARKS.md#beta-17)在 RX 9060 XT 16 GB 上，相比 Beta 16，再次编辑耗时降低 13.7%，更换文生图提示词耗时降低 19.1%（各 6 组的中位数）。使用 `Start-QwenImage-Fast.cmd --reuse-reference` 启用参考图复用。

![未启用引擎与 Beta 9、15、16、17 的耗时对比](beta17-zh.svg)

这是一个支持文生图和参考图编辑的 ComfyUI 扩展。测试版已在 Windows 11 和 Radeon RX 9060 XT 16 GB 上验证。[NVIDIA CUDA、Intel XPU 和 Linux 支持](PLATFORMS.md)处于实验阶段，尚未在这些环境中验证 GPU 图像生成。

**Beta 9 与未安装本扩展的 ComfyUI-GGUF 对比**　在一张 RX 9060 XT 16 GB 上使用 Q8_0 时，文生图和参考图编辑的速度分别为原来的 **9.98 倍**和 **9.75 倍**。两组输出的每个像素的 RGB 值均完全一致。[每种配置各计时一次，详见测试条件与局限](BENCHMARKS.md#beta-9-vs-stock-comfyui-gguf-with-q8_0)。

在 ComfyUI 的 Python 环境中运行 `python launch.py --device cuda --probe` 或 `python launch.py --device xpu --probe` 即可检查设备和解码结果。Linux 用户可以运行 `./start-linux.sh --probe` 进行检查，再运行 `./start-linux.sh` 启动。

1. 确保现有的 ComfyUI 和 ComfyUI-GGUF 能运行 Qwen Image 2.1。扩展目录应为 `custom_nodes/ComfyUI-GGUF`。请自行准备模型。
2. 下载 [v0.3.0-beta.17 源码压缩包](https://github.com/snapdragon0106/Qwen-Image-2.1-Accelerator/archive/refs/tags/v0.3.0-beta.17.zip)，将解压后的目录放在 `ComfyUI_windows_portable` 的同级目录。
3. 等待现有任务完成后关闭原服务，运行 `Start-QwenImage-Fast.cmd`。无需重新安装依赖。
4. 在[本地界面](http://127.0.0.1:8188/)中导入 workflows 目录下的 `qwen21_normal.json` 或 `qwen21_image_edit.json`。选择本地模型和参考图。运行后查看控制台中的 `[Q21]` 日志。
5. 任务完成后按 Ctrl+C 退出。使用原启动程序即可恢复普通模式。

仅在 CFG 为 1 且满足条件时才会省略负向提示词。使用经过验证的 Windows gfx1200 配置和直接连接的 Euler / simple 采样器时，日志中的 `[Q21] Direct CFG=4, encoding both` 表示正向和负向提示词分别编码，可共用同一张参考图的图像特征。共享环境可在启动前设置 `Q21_VISION_CACHE=0` 禁用图像特征缓存。像素一致性仅在测试样本中得到验证。

**[Beta 16](BENCHMARKS.md#beta-16)** 使用 UC Q8_0 对同一张照片更改外套颜色时，耗时中位数从 107.00 秒降至 92.61 秒（2 组）。5 种场景共 10 组对照测试的 RGB 像素全部一致。

**[Beta 15](BENCHMARKS.md#beta-15)** UC Q8_0 参考图编辑从 542 秒缩短至 138 秒。25 步，RGB 像素完全一致。显存紧张时每个版本各测一次。

Beta 14 · [Omni](README.md#try-the-same-edit) · [273 s → 178 s](BENCHMARKS.md#beta-14-vs-beta-13)

## Beta 9 参考图编辑

从新解压的目录启动，确认 `[Q21] Engine loaded` 日志行中出现 `Beta 9`。要在已验证的 Windows Radeon 环境中尝试这四项优化，请在 `UnetLoaderGGUF` 中选择 Q8_0，并按下文 Beta 8 的条件进行参考图编辑。程序根据输入形状和可用内存分别启用各项优化。

|改进内容|启动前设置以下变量可关闭对应优化|
|---|---|
|Qwen3-VL 编码器的部分图像和文本投影使用 HIP 内核，按已验证的 PyTorch 版本的顺序执行 FP32 乘加运算。|`Q21_ENCODER_GEMM=0`|
|WMMA 注意力在计算 softmax 时保留 FP32 分母，批量将权重转换为 BF16。适用条件与 Beta 8 相同。|`Q21_VECTOR=0`|
|当部分参考图缓存驻留显存时，程序交替使用两个缓冲区，在计算当前层的同时从系统内存传输下一层的 BF16 数据。|`Q21_STREAM=0`|
|系统内存充足时，程序在向 GPU 传输编码器或去噪模型权重的同时，请求 Windows 预读权重。|`Q21_UPLOAD_HINT=0`|

`Q21_BLOCKS=0` 可关闭 Beta 7 和 Beta 8 的内核以及 WMMA 向量化。FP32 编码器优化、双缓冲传输和 Windows 预读分别由独立的开关控制。`Q21_UPLOAD_HINT=0` 可恢复传输前预读，`Q21_READ_AHEAD=0` 可关闭所有权重预读。详见[适用条件与日志说明](PLATFORMS.md#beta-9-reference-edits)和[测试结果](BENCHMARKS.md)。

## Beta 8 参考图编辑

适用条件与 Beta 7 相同。环境为 Windows、Radeon 16 GB（gfx1200）和 PyTorch `2.9.1+rocm7.2.1`。使用 Q8_0 和一张参考图编辑时，CFG 须大于 1，图像标记数为 4128，例如输出 768×1376。程序还须自动选用系统内存缓存并调整权重上限。

- **注意力计算**使用 Radeon WMMA 指令计算查询与键的矩阵乘积，以及值的加权和。两次矩阵乘法之间采用在线 softmax。设置 `Q21_WAVE_ATTN=0` 可单独关闭此优化。
- **Q8_0 线性投影**按块解码、转置并重排权重，再调用 PyTorch 标准矩阵乘法。设置 `Q21_WAVE_GEMM=0` 可单独关闭此布局优化。

启动前设置 `Q21_WAVE=0` 可恢复 Beta 7 的注意力计算和 Q8_0 线性投影方式。设置 `Q21_BLOCKS=0` 可同时关闭 Beta 7 和 Beta 8 的内核，并保留原有缓存策略。程序会逐字节核对每种操作和形状的首次计算结果，如不一致则恢复原有算法。详见[适用条件与日志说明](PLATFORMS.md#beta-8-radeon-kernels)和[测试结果](BENCHMARKS.md)。

## Beta 7 参考图编辑

Beta 7 引入了两个 HIP 内核。一个将参考图缓存与当前图像的键和值直接按注意力头的顺序拼接。另一个使用 PyTorch 的 BF16 SiLU 结果计算 SwiGLU 乘积，保留中间步骤的舍入。

## Beta 6.1 引入的参考图缓存布局

在经过验证的 Windows Radeon 16 GB 配置上，使用 Q8_0 编辑参考图并满足条件时，程序可将正负条件各自的参考图键值缓存从第一层起**最多保留 10 层**在显存中。其余层保留在系统内存中，所有缓存均保持 BF16 精度。正负条件各保留 10 层时，合计额外占用约 1.3 GiB 专用显存，可减少采样期间的数据传输。

程序在加载去噪模型后检查专用显存余量，并在 `[Q21] GPU prefix layers per slot` 日志中显示每个条件选用的层数。若显存不足，则沿用 Beta 6 的系统内存布局。启动前设置 `Q21_GPU_PREFIX=0` 也可恢复此布局。

## 旧版 Beta 6 测试结果与适用条件

在 RX 9060 XT 上使用 Q8_0 测试两组参考图编辑时，平均耗时从内部版本 Beta 5.1 的 184.60 秒降至 Beta 6 的 167.93 秒，缩短了 9.0%。两组输出的所有像素 RGB 值均与旧版一致。文生图耗时基本相同。

Beta 6 引入了内部版本 Beta 5 和 5.1 的内存管理改进。ComfyUI 可将正负条件的参考图键值缓存以 BF16 精度保存在系统内存中，根据显存余量让最多 7.5 GiB 的去噪模型权重常驻显存。日志中的 `[Q21] Native host prefix cache, unchanged precision` 表示已采用此配置，`Denoiser weights` 显示实际常驻量。图像和文本合计为 1281–1558 行时，程序也会尝试按输出列拆分对应的 FP32 矩阵乘法。每种形状首次计算时均须通过逐字节比对。

自动分配仅适用于经过验证的 Windows Radeon 配置，需使用 Q8_0 并直接连接 Euler / simple 采样器，CFG 大于 1，批量为 1，只有一张参考图且其潜变量形状与输出一致。图像标记数须为 4096 或 4128。编码后的正负文本长度须不同且各自不超过 512 个标记。调整前的自动权重上限须至少为 2 GiB 且低于 6 GiB。

系统内存需要约 4 GiB 用于缓存，另需至少 3 GiB 的可用空间。内存不足时，程序会先通过 ComfyUI 释放不再使用的缓存，必要时再释放本次运行中为后续复用而保留的节点输出。下次可能需要重新加载模型或重新计算部分节点。已保存的图片和工作流不受影响。若可用内存仍然不足或用户手动指定了权重上限，则保留原有缓存布局。

排查内存问题时，可在启动前设置以下环境变量。

|设置|效果|
|---|---|
|`Q21_HOST_WEIGHTS=0`|保留系统内存缓存，将显存中的权重上限恢复至最高 4.5 GiB。其他应用占用大量显存时可以尝试。|
|`Q21_RAM_RETRY=0`|跳过缓存释放和可用内存复查。|
|`Q21_HOST_PREFIX=0`|关闭参考图缓存的自动内存分配及相应的权重上限调整。|

## 注意力与编码器设置

Beta 4 引入了参考图注意力计算的内存布局优化。目标图像包含 4128 个图像标记且参考前缀长度在 4128 至 4640 之间时，程序会先逐字节核对计算结果。我们用一张 768×1376 的参考图进行了测试。显存紧张时，程序还可分批加载编码器权重。启动前设置 `Q21_PREFIX=0` 可关闭这项注意力优化及参考图缓存的自动分配，设置 `Q21_ENCODER_BUDGET=0` 可取消编码器权重上限。详见[内存设置](PLATFORMS.md#gguf-memory-controls)。

个人环境可设置 `Q21_NEGATIVE_CACHE=1`，在同一张参考图、相同负向标记序列和模型状态下复用负向条件。该功能仅适用于完整加载且未经修改的编码器，每个 CLIP 最多占用 16 MiB 主存。共享环境请保持默认关闭。25 步测试未开启此功能。

本项目采用 [GPL-3.0-only](LICENSE) 许可证。依赖软件和模型各自遵循其原有许可条款。
