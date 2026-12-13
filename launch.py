"""Run the installed ComfyUI with the local Qwen 2.1 engine."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import socket
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "engine.yaml"


def command(comfy, port, *, radeon, stock=False, browser=True, output=None, run_dir=None, cpu=False):
    if not 1 <= port <= 65535:
        raise ValueError("ポート番号が範囲外です")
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
                "--reserve-vram",
                "1.5",
            ]
        )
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
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--backend", choices=("auto", "hip", "portable"), default="auto")
    parser.add_argument("--radeon", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--keep-negative", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    comfy = args.comfy.resolve()
    check_install(comfy)
    torch_version = version("torch")
    radeon = args.radeon or "rocm" in torch_version.lower()
    cmd = command(
        comfy,
        args.port,
        radeon=radeon,
        browser=not args.no_browser,
        output=args.output.resolve() if args.output else None,
        cpu=args.cpu,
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
