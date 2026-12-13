# Qwen Image 2.1 Radeon 版

[English](README.md) · [测试与复现](BENCHMARKS.md) · [参与开发](CONTRIBUTING.md)

这是一个支持文生图和参考图编辑的 ComfyUI 扩展。测试版已在 Windows 11 和 Radeon RX 9060 XT 16 GB 上验证。[NVIDIA CUDA、Intel XPU 和 Linux 支持](PLATFORMS.md)处于实验阶段，尚未在这些环境中验证 GPU 图像生成。

在 ComfyUI 的 Python 环境中运行 `python launch.py --device cuda --probe` 或 `python launch.py --device xpu --probe` 即可检查设备和解码结果。Linux 用户可以运行 `./start-linux.sh --probe` 进行检查，再运行 `./start-linux.sh` 启动。

1. 确保现有的 ComfyUI 和 ComfyUI-GGUF 能运行 Qwen Image 2.1。扩展目录应为 `custom_nodes/ComfyUI-GGUF`。请自行准备模型。
2. 下载 [v0.3.0-beta.4 源码压缩包](https://github.com/snapdragon0106/qwen-image-21-radeon/archive/refs/tags/v0.3.0-beta.4.zip)，将解压后的目录放在 `ComfyUI_windows_portable` 的同级目录。
3. 等待现有任务完成后关闭原服务，运行 `Start-QwenImage-Fast.cmd`。无需重新安装依赖。
4. 在[本地界面](http://127.0.0.1:8188/)中导入 workflows 目录下的 `qwen21_normal.json` 或 `qwen21_image_edit.json`。选择本地模型和参考图。运行后查看控制台中的 `[Q21]` 日志。
5. 任务完成后按 Ctrl+C 退出。使用原启动程序即可恢复普通模式。

仅在 CFG 为 1 且满足条件时才会省略负向提示词。使用经过验证的 Windows gfx1200 配置和直接连接的 Euler / simple 采样器时，日志中的 `[Q21] Direct CFG=4, encoding both` 表示正向和负向提示词分别编码，可共用同一张参考图的图像特征。共享环境可在启动前设置 `Q21_VISION_CACHE=0` 禁用图像特征缓存。像素一致性仅在测试样本中得到验证。

Beta 4 在经过验证的 Windows Radeon 环境中优化了参考图注意力计算的内存布局。目标图像包含 4128 个图像标记且参考前缀长度在 4128 至 4640 之间时，程序会先逐字节核对计算结果。我们用一张 768×1376 的参考图进行了测试。显存紧张时，程序还可分批加载编码器权重。启动前设置 `Q21_PREFIX=0` 或 `Q21_ENCODER_BUDGET=0` 可分别关闭这两项优化。详见[测试结果](BENCHMARKS.md)。

个人环境可设置 `Q21_NEGATIVE_CACHE=1`，在同一张参考图、相同负向标记序列和模型状态下复用负向条件。该功能仅适用于完整加载且未经修改的编码器，每个 CLIP 最多占用 16 MiB 主存。共享环境请保持默认关闭。25 步测试未开启此功能。

本项目采用 [GPL-3.0-only](LICENSE) 许可证。依赖软件和模型各自遵循其原有许可条款。
