# Qwen Image 2.1 Radeon 版

[English](README.md) · [测试与复现](BENCHMARKS.md) · [参与开发](CONTRIBUTING.md)

这是一个支持文生图和参考图编辑的 ComfyUI 扩展。测试版已在 Windows 11 和 Radeon RX 9060 XT 16 GB 上验证。[NVIDIA CUDA、Intel XPU 和 Linux 支持](PLATFORMS.md)处于实验阶段，尚未在这些环境中验证 GPU 图像生成。

在 ComfyUI 的 Python 环境中运行 `python launch.py --device cuda --probe` 或 `python launch.py --device xpu --probe` 即可检查设备和解码结果。Linux 用户可以运行 `./start-linux.sh --probe` 进行检查，再运行 `./start-linux.sh` 启动。

1. 确保现有的 ComfyUI 和 ComfyUI-GGUF 能运行 Qwen Image 2.1。扩展目录应为 `custom_nodes/ComfyUI-GGUF`。请自行准备模型。
2. 下载 [v0.3.0-beta.3 源码压缩包](https://github.com/snapdragon0106/qwen-image-21-radeon/archive/refs/tags/v0.3.0-beta.3.zip)，将解压后的目录放在 `ComfyUI_windows_portable` 的同级目录。Beta 3 将 Radeon 优化扩展到 CFG 4 等参考图编辑场景，并保留了长提示词修复、Q8_0 加速解码和 BF16 直接读取功能。
3. 等待现有任务完成后关闭原服务，运行 `Start-QwenImage-Fast.cmd`。无需重新安装依赖。
4. 在[本地界面](http://127.0.0.1:8188/)中导入 workflows 目录下的 `qwen21_normal.json` 或 `qwen21_image_edit.json`。选择本地模型和参考图。运行后查看控制台中的 `[Q21]` 日志。
5. 任务完成后按 Ctrl+C 退出。使用原启动程序即可恢复普通模式。

仅在 CFG 为 1 且满足条件时才会省略负向提示词。使用经过验证的 Windows gfx1200 配置和直接连接的 Euler / simple 采样器时，日志中的 `[Q21] Direct CFG=4, encoding both` 表示正向和负向提示词分别编码，可共用同一张参考图的图像特征。共享环境可在启动前设置 `Q21_VISION_CACHE=0` 禁用图像特征缓存。像素一致性仅在测试样本中得到验证。

本项目采用 [GPL-3.0-only](LICENSE) 许可证。依赖软件和模型各自遵循其原有许可条款。
