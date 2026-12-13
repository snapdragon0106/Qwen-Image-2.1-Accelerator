# Contributing

Reports in English, Japanese and Chinese are welcome. A useful first contribution is a paired run on another GPU. Follow [the comparison guide](BENCHMARKS.md) and report failures as well as successes.

Fork the repository, create a focused branch and add tests for changes to dispatch, precision, memory or cache behavior. Keep fallback paths intact. Submit a pull request explaining the observed issue, changes, hardware, test results and any differences in output. Contributions are licensed under GPL-3.0-only.

Run CPU tests with Python 3.12, PyTorch, NumPy, Pillow and psutil installed.

```sh
python -m unittest discover -s tests
```

On the verified Radeon setup set `Q21_TEST_HIP=1` to include HIP tests. To include GGUF reference tests install gguf and set `QWEN_GGUF_DEQUANT` to the trusted local ComfyUI-GGUF/dequant.py file. This executes Python from that file.

Do not publish model files, personal inputs, credentials, local paths or raw execution histories. For sensitive security issues use private vulnerability reporting if available.
