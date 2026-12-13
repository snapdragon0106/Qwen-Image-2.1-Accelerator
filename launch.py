"""Run the installed ComfyUI with the local Qwen 2.1 engine."""

import argparse
from importlib.metadata import version
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "engine.yaml"


def detect(torch):
    """Match ComfyUI's XPU priority. PyTorch exposes ROCm via torch.cuda."""
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "rocm" if torch.version.hip else "cuda"
    return "cpu"


def resolve(requested, detected, backend):
    if requested not in ("auto", detected):
        raise ValueError(
            f"Requested {requested}, PyTorch detected {detected}. Check your driver and PyTorch build."
        )
    if backend == "hip" and detected != "rocm":
        raise ValueError("HIP requires PyTorch ROCm. Use --backend portable.")
    return backend if detected == "rocm" else "portable"


def command(
    comfy,
    port,
    *,
    radeon,
    stock=False,
    browser=True,
    output=None,
    run_dir=None,
    cpu=False,
    reserve_vram=None,
):
    if not 1 <= port <= 65535:
        raise ValueError("ポート番号が範囲外です")
    if reserve_vram is not None and (cpu or not math.isfinite(reserve_vram) or reserve_vram < 0):
        raise ValueError("--reserve-vram requires a GPU and a non-negative finite GiB value")
    cmd = [
        sys.executable,
        "-s",
        str(comfy / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--offline",
        "--auto-launch" if browser else "--disable-auto-launch",
    ]
    if os.name == "nt" and (comfy.parent / "python_embeded").is_dir():
        cmd.append("--windows-standalone-build")
    if cpu:
        cmd.append("--cpu")
    elif radeon:
        cmd.extend(
            [
                "--use-pytorch-cross-attention",
                "--disable-pinned-memory",
                "--disable-async-offload",
            ]
        )
        if reserve_vram is None:
            reserve_vram = 1.5
    if reserve_vram is not None:
        cmd.extend(["--reserve-vram", str(reserve_vram)])
    if output is not None:
        cmd.extend(["--output-directory", str(output)])
    if run_dir is not None:
        cmd.extend(["--user-directory", str(run_dir / "user"), "--temp-directory", str(run_dir / "tmp")])
    else:
        # ComfyUI cleans its temp folder on startup. Keep this session isolated.
        cmd.extend(["--temp-directory", str(ROOT / "local" / uuid.uuid4().hex)])
    if not stock:
        cmd.extend(["--extra-model-paths-config", str(CONFIG)])
    return cmd


def environment(backend):
    env = os.environ.copy()
    exe = Path(sys.executable).parent
    env.update(
        Q21_BACKEND=backend,
        PYTHONUTF8="1",
        PATH=os.pathsep.join([str(exe), str(exe / "Scripts"), env.get("PATH", "")]),
    )
    return env


def check_install(comfy):
    required = [
        comfy / "main.py",
        comfy / "comfy" / "ldm" / "qwen_image21" / "model.py",
        comfy / "custom_nodes" / "ComfyUI-GGUF" / "dequant.py",
        CONFIG,
        ROOT / "extensions" / "qwen21" / "dequant.hip",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"必要なファイルが見つかりません {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "xpu", "rocm", "cpu"),
        default="auto",
        help="Require a specific PyTorch runtime or use ComfyUI's default",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Check hardware and decode synthetic weights without ComfyUI",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--reserve-vram", type=float, help="GiB to reserve for other applications")
    parser.add_argument("--backend", choices=("auto", "hip", "portable"), default="auto")
    parser.add_argument("--radeon", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--keep-negative", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.cpu and args.device not in ("auto", "cpu"):
        parser.error("--cpu conflicts with the requested accelerator")
    requested = "cpu" if args.cpu else args.device
    import torch

    detected = "cpu" if requested == "cpu" else detect(torch)
    try:
        args.backend = resolve(requested, detected, args.backend)
    except ValueError as exc:
        parser.error(str(exc))
    if args.radeon and detected not in ("rocm", "cpu"):
        parser.error("--radeon requires ROCm")
    print(f"[Q21] PyTorch {torch.__version__}, device={detected}, backend={args.backend}", flush=True)
    if args.probe:
        sys.path.insert(0, str(ROOT))
        from extensions.qwen21.probe import probe

        probe(detected, args.backend)
        return 0
    if not args.comfy:
        parser.error("--comfy is required to launch ComfyUI")
    if detected == "cpu" and requested == "auto" and not args.check:
        parser.error("No supported GPU detected. Use --cpu explicitly to run on CPU.")
    comfy = args.comfy.resolve()
    check_install(comfy)
    torch_version = version("torch")
    radeon = detected == "rocm"
    cmd = command(
        comfy,
        args.port,
        radeon=radeon,
        browser=not args.no_browser,
        output=args.output.resolve() if args.output else None,
        cpu=detected == "cpu",
        reserve_vram=args.reserve_vram,
    )
    env = environment(args.backend)
    if args.keep_negative:
        env["Q21_KEEP_NEGATIVE"] = "1"
    print(f"Qwen Image 2.1 / PyTorch {torch_version} / {args.backend}", flush=True)
    if args.check:
        print("起動設定を確認しました", subprocess.list2cmdline(cmd), flush=True)
        return 0
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit(
                f"ポート {args.port} は使用中です。既存のComfyUIを終了してから起動してください。"
            )
    return subprocess.call(cmd, cwd=comfy.parent, env=env)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
