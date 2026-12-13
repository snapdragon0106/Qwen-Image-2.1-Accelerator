"""Benchmark the two local workflows in fresh, isolated ComfyUI processes."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch
from tools import compare


HIP_BASELINES = ("hip-base", "hip-no-ref")


def environment(mode, *, uncached=False):
    env = launch.environment("hip" if mode in HIP_BASELINES else mode)
    if mode == "hip-base":
        env.update(Q21_LAYOUT="0", Q21_FAST_CLIP="0")
    elif mode == "hip-no-ref":
        env.update(Q21_REFERENCE="0")
    if uncached:
        env.update(Q21_VISION_CACHE="0")
    return env


def verify_run(log, mode, expected_jobs=2, *, bf16_only=False):
    if mode == "stock":
        if "[Q21]" in log:
            raise RuntimeError("標準版に拡張が読み込まれています")
        return
    calls = re.findall(r"\[Q21\] ([0-9]+) accelerated calls via \[([^\]\n]*)\]", log)
    expected = "PortableDecoder" if mode == "portable" else "HipDecoder"
    if isinstance(bf16_only, bool):
        bf16_only = [bf16_only] * expected_jobs
    quantized = {f"'{expected}'", f"'BF16Decoder', '{expected}'"}
    if mode == "hip-base" and re.search(r"\[Q21\] (Verified layout|CLIP omitted|Read-ahead)", log):
        raise RuntimeError("比較用の旧経路で追加の最適化が有効になっています")
    if mode in HIP_BASELINES and re.search(
        r"\[Q21\] (Verified reference patch|Verified layout \('reference'|Vision cache)", log
    ):
        raise RuntimeError("比較用の旧経路で参照画像の最適化が有効になっています")
    if (
        expected_jobs < 1
        or len(calls) != expected_jobs
        or len(bf16_only) != expected_jobs
        or any(
            int(n) == 0 or (name != "'BF16Decoder'" if pure else name not in quantized)
            for (n, name), pure in zip(calls, bf16_only)
        )
        or "verification failed" in log
        or "falling back to GGUF" in log
        or "[Q21] Layout mismatch" in log
        or re.search(r"\[Q21\] Reference patch (mismatch|unavailable)", log)
        or re.search(r"\[Q21\] Layout .* unavailable:", log)
    ):
        raise RuntimeError(f"{mode} の全件での動作を確認できません。console.log を確認してください")


def request(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as response:
        return json.load(response)


def await_result(process, get, timeout):
    deadline = time.monotonic() + timeout
    while process.poll() is None and time.monotonic() < deadline:
        try:
            value = get()
        except OSError:
            value = None
        if value:
            return value
        time.sleep(1)
    raise RuntimeError("計測サーバーが終了したか、制限時間を超えました")


def run(comfy, folder, mode, graphs, radeon, *, reserve_vram=None, uncached=False):
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("user", "tmp", "output"):
        (folder / name).mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = launch.command(
        comfy,
        port,
        radeon=radeon,
        stock=mode == "stock",
        browser=False,
        output=folder / "output",
        run_dir=folder,
        reserve_vram=reserve_vram,
    )
    if uncached:
        cmd.append("--cache-none")
    log = folder / "console.log"
    print(mode, folder, flush=True)
    with log.open("xb") as stream:
        process = subprocess.Popen(
            cmd,
            cwd=comfy.parent,
            env=environment(mode, uncached=uncached),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            stats = await_result(process, lambda: request(url + "/system_stats"), 180)
            if str(folder / "output") not in stats["system"]["argv"]:
                raise RuntimeError("計測用のサーバーを識別できません")
            jobs = {
                name: request(url + "/prompt", {"prompt": graph})["prompt_id"]
                for name, graph in graphs.items()
            }
            for name, job in jobs.items():
                data = await_result(process, lambda: request(url + "/history/" + job), 1800)
                (folder / f"{name}-history.json").write_text(json.dumps(data), encoding="utf-8")
                result = compare.unpack(data)
                if uncached and result.cached:
                    raise RuntimeError("Unexpected cache reuse in an uncached run")
                print(mode, name, result.milliseconds / 1000, "s", flush=True)
        finally:
            # This is a dedicated private child, never the user's existing server.
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)
    bf16_only = []
    for graph in graphs.values():
        models = [
            node["inputs"]["unet_name"]
            for node in graph.values()
            if node["class_type"] == "UnetLoaderGGUF"
        ]
        bf16_only.append(bool(models) and all(name.lower().endswith("bf16.gguf") for name in models))
    verify_run(log.read_text(encoding="utf-8", errors="replace"), mode, len(graphs), bf16_only=bf16_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--workflows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("stock", *HIP_BASELINES, "hip", "portable"),
        default=["stock", "hip"],
    )
    parser.add_argument("--radeon", action="store_true")
    parser.add_argument("--reserve-vram", type=float)
    parser.add_argument(
        "--uncached", action="store_true", help="Disable node and reference feature reuse"
    )
    args = parser.parse_args()
    comfy = args.comfy.resolve()
    launch.check_install(comfy)
    graphs = {
        name: json.loads((args.workflows / f"qwen21_{name}_api.json").read_text(encoding="utf-8-sig"))
        for name in compare.MODES
    }
    (reference,) = [
        n["inputs"]["image"] for n in graphs["image_edit"].values() if n["class_type"] == "LoadImage"
    ]
    ref = (comfy / "input" / reference).resolve()
    if not ref.is_relative_to((comfy / "input").resolve()):
        raise ValueError("参照ファイルは ComfyUI/input 内に置いてください")
    digest = hashlib.sha256(ref.read_bytes()).hexdigest()
    root = args.out.resolve()
    radeon = args.radeon or "rocm" in version("torch").lower()
    for mode in args.modes:
        run(
            comfy,
            root / mode,
            mode,
            graphs,
            radeon,
            reserve_vram=args.reserve_vram,
            uncached=args.uncached,
        )
        if hashlib.sha256(ref.read_bytes()).hexdigest() != digest:
            raise RuntimeError("計測中に参照画像が変更されました")
        (root / mode / "reference.sha256").write_text(digest + "\n", encoding="ascii")
    if "stock" in args.modes:
        for mode in args.modes:
            if mode != "stock" and compare.main([str(root / "stock"), str(root / mode)]):
                raise SystemExit(1)
    elif "hip" in args.modes:
        for mode in HIP_BASELINES:
            if mode in args.modes and compare.main([str(root / mode), str(root / "hip")]):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
