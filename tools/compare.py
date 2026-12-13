"""ComfyUIの標準実行と高速実行の履歴・生成PNGを比較する。"""

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops

LOADERS = {"CLIPLoader", "VAELoader", "UnetLoaderGGUF"}
MODES = ("normal", "image_edit")


class Invalid(ValueError):
    """プロンプトや個人のパスを含まないエラーだけを出力する。"""


@dataclass
class Run:
    graph: dict
    cached: list
    milliseconds: int
    image: dict


def unpack(history):
    ((job, record),) = history.items()
    status = record["status"]
    if not status["completed"] or status["status_str"] != "success" or record["prompt"][1] != job:
        raise Invalid("正常に完了した実行の履歴が必要です")

    events = [
        event
        for event in status["messages"]
        if event[0] in ("execution_start", "execution_cached", "execution_success")
    ]
    if [name for name, _ in events] != [
        "execution_start",
        "execution_cached",
        "execution_success",
    ] or any(data["prompt_id"] != job for _, data in events):
        raise Invalid("実行イベントの記録に不備があります")
    ms = events[2][1]["timestamp"] - events[0][1]["timestamp"]
    if not isinstance(ms, int) or ms <= 0:
        raise Invalid("所要時間が不正です")

    graph = copy.deepcopy(record["prompt"][2])
    cached = sorted(events[1][1]["nodes"])
    if any(graph[node]["class_type"] not in LOADERS for node in cached):
        raise Invalid("モデル読み込み以外の処理がキャッシュされています")
    (saver,) = [node for node in graph if graph[node]["class_type"] == "SaveImage"]
    graph[saver]["inputs"].pop("filename_prefix", None)
    (image,) = record["outputs"][saver]["images"]
    return Run(graph, cached, ms, image)


def load(root, mode):
    history = root / f"{mode}-history.json"
    run = unpack(json.loads(history.read_text(encoding="utf-8-sig")))
    base = (root / "output").resolve()
    path = (base / run.image["subfolder"] / run.image["filename"]).resolve()
    if run.image["type"] != "output" or not path.is_relative_to(base):
        raise Invalid("出力先が不正です")
    with Image.open(path, formats=["PNG"]) as image:
        return run, image.convert("RGB")


def measure(stock, fast, left, right):
    if stock.graph != fast.graph or stock.cached != fast.cached:
        raise Invalid("生成条件またはモデル読み込みのキャッシュが異なります")
    if left.size != right.size:
        raise Invalid("画像サイズが異なります")
    r, g, b = ImageChops.difference(left, right).split()
    delta = ImageChops.lighter(ImageChops.lighter(r, g), b)
    changed = left.width * left.height - delta.histogram()[0]
    return {
        "stock_s": stock.milliseconds / 1000,
        "fast_s": fast.milliseconds / 1000,
        "speedup": round(stock.milliseconds / fast.milliseconds, 5),
        "cached_loaders": sorted(stock.graph[n]["class_type"] for n in stock.cached),
        "size": list(left.size),
        "identical": changed == 0,
        "different_pixels": changed,
        "max_channel_delta": delta.getextrema()[1],
        "stock_rgb_sha256": hashlib.sha256(left.tobytes()).hexdigest(),
        "fast_rgb_sha256": hashlib.sha256(right.tobytes()).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("fast", type=Path)
    args = parser.parse_args(argv)
    results = {}
    for mode in MODES:
        try:
            stock, left = load(args.stock, mode)
            fast, right = load(args.fast, mode)
            results[mode] = measure(stock, fast, left, right)
        except Invalid as exc:
            results[mode] = {"error": str(exc)}
        except (KeyError, ValueError, TypeError, OSError, AttributeError, IndexError):
            results[mode] = {"error": "履歴または画像を確認できません"}
    print(json.dumps(results, indent=2))
    return 0 if all(result.get("identical") for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
