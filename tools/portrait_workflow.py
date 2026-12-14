"""Fit the tested 768px lower-crop workflow to a local portrait, without editing its pixels."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image, ImageOps

TEMPLATE = Path(__file__).with_name("templates") / "uc-q8-portrait.json"
SIDE = 768
POSE_SHA256 = "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843"


def dimensions(path):
    """LoadImage applies EXIF orientation. Only read the header and orientation here."""
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("静止画を 1 枚指定してください。")
        if image.mode != "RGB" or "transparency" in image.info:
            raise ValueError("このテンプレートでは透過のない RGB 写真を指定してください。")
        w, h = image.size
        if image.getexif().get(274) in (5, 6, 7, 8):
            w, h = h, w
        return w, h


def protected_rows(width, height, faces):
    """Reject uncertain landmarks. These checks are for a single upright portrait."""
    import numpy as np

    error = "顎の位置を安定して検出できません。写真を確認して --keep-top を指定してください。"
    if (
        faces.shape != (3, 68, 3)
        or not np.isfinite(faces).all()
        or faces[:, :, 2].min() < 0.55
        or np.any(faces[:, :, :2] < 0)
        or np.any(faces[:, :, :2] >= (width, height))
    ):
        raise ValueError(error)
    xy = faces[:, :, :2]
    center = np.median(xy, axis=0)
    left = center[36:42].mean(axis=0)
    right = center[42:48].mean(axis=0)
    eyes = np.linalg.norm(right - left)
    mouth = center[48:68, 1].mean()
    if not (
        max(32, width * 0.08) <= eyes <= width * 0.5
        and left[0] < right[0]
        and abs(right[1] - left[1]) <= 0.35 * eyes
        and max(left[1], right[1]) < mouth < center[8, 1]
        and center[0, 0] < center[8, 0] < center[16, 0]
        and np.linalg.norm(xy - center, axis=2).max() <= 0.10 * eyes
    ):
        raise ValueError(error)
    # Use the lowest point of the entire jaw, including any tilt. The first
    # editable row starts below the estimate and the feather extends down.
    return math.ceil(float(xy[:, :17, 1].max())) + max(1, round(width / 1000))


def detect_boundary(path, model):
    """Estimate an edit seam with a known local DWPose graph. CPU only, no download."""
    if model.stat().st_size != 134399116:
        raise ValueError("対応する DWPose モデル dw-ll_ucoco_384.onnx を指定してください。")
    data = model.read_bytes()
    if hashlib.sha256(data).hexdigest() != POSE_SHA256:
        raise ValueError("検証した DWPose モデルと内容が異なります。")
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("自動判定には OpenCV、NumPy、ONNX Runtime が必要です。") from exc

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        w, h = image.size
        if not (64 <= w <= h <= 16384) or image.mode != "RGB":
            raise ValueError("自動判定には 1 人が正面を向いた縦長の RGB 写真を使ってください。")
        pixels = np.asarray(image)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
    center = np.array([144, 192])
    origin = np.array([w, h]) / 2
    faces = []
    for zoom in (1.0, 1.05, 1.12):
        scale = min(288 / w, 384 / h) / zoom
        matrix = np.eye(2, 3) * scale
        matrix[:, 2] = center - origin * scale
        sample = cv2.warpAffine(pixels, matrix, (288, 384))
        rgb = (sample.astype("float32") - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        x, y = session.run(None, {"input": rgb.transpose(2, 0, 1)[None].astype("float32")})
        # SimCC has two bins per input pixel. Indices 23 through 90 are facial landmarks.
        coords = np.stack([x.argmax(-1)[0], y.argmax(-1)[0]], axis=1) / 2
        confidence = np.minimum(x.max(-1)[0], y.max(-1)[0])
        face = np.column_stack(((coords - center) / scale + origin, confidence))
        faces.append(face[23:91])
    return protected_rows(w, h, np.stack(faces))


def make_workflow(width, height, keep_top, image_name="reference.png", *, prompt=None):
    """Keep rows [0, keep_top) as loaded. Feather only below the protected area."""
    if any(type(v) is not int for v in (width, height, keep_top)):
        raise ValueError("画像サイズと残す行数には整数を指定してください。")
    if not (1 <= width <= height <= 16384 and 0 < keep_top < height):
        raise ValueError("縦長写真を選び、画像の高さより小さい正の行数を指定してください。")
    path = PurePosixPath(image_name)
    if (
        not path.name
        or ".." in path.parts
        or path.is_absolute()
        or PureWindowsPath(image_name).drive
        or "\\" in image_name
        or image_name.endswith(("[output]", "[temp]", "[input]"))
    ):
        raise ValueError("ComfyUI の input 内で使える相対ファイル名を指定してください。")
    if prompt is not None and not prompt.strip():
        raise ValueError("変更したい内容を記入してください。")

    scaled_h = round(height * SIDE / (32 * width)) * 32
    if scaled_h > 4096:
        raise ValueError(
            "縦横比が大きすぎます。編集する範囲が下部の正方形に収まる写真を指定してください。"
        )
    crop_start = scaled_h - SIDE
    # The model sees extra context above the seam. Discard that strip before
    # compositing at the requested original pixel coordinate.
    context = round(keep_top * scaled_h / height) - crop_start
    if not 0 <= context <= SIDE - 64 or height - keep_top < 4:
        raise ValueError("下部の正方形に編集範囲全体が収まり、十分な高さが残る境界を選んでください。")

    lower = height - keep_top
    feather = max(1, min(lower // 4, round(width * 28 / SIDE)))
    graph = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    if prompt is not None:
        nodes[4]["widgets_values"][0] = prompt
    nodes[8]["widgets_values"][0] = path.as_posix()
    nodes[20]["widgets_values"] = ["lanczos", SIDE, scaled_h, "disabled"]
    nodes[21]["widgets_values"] = [SIDE, SIDE, 0, crop_start]
    nodes[22]["widgets_values"] = [1.0, width, lower]
    nodes[23]["widgets_values"] = [0, feather, 0, 0]
    nodes[24]["widgets_values"] = [SIDE, SIDE - context, 0, context]
    nodes[25]["widgets_values"] = [0, keep_top, False]
    nodes[25]["title"] = f"上部{keep_top}行を残して合成"
    nodes[26]["widgets_values"] = ["lanczos", width, lower, "disabled"]
    return graph


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="顔を残す UC Q8_0 用 ComfyUI ワークフローを作成します。"
    )
    parser.add_argument("image", type=Path, help="ComfyUI の input フォルダー内の写真")
    parser.add_argument("--input-dir", type=Path, help="サブフォルダーがある場合の input の場所")
    boundary = parser.add_mutually_exclusive_group(required=True)
    boundary.add_argument("--keep-top", type=int, help="上からそのまま残すピクセル数")
    boundary.add_argument("--pose-model", type=Path, help="顎の位置を調べる dw-ll_ucoco_384.onnx")
    parser.add_argument("--prompt", help="服や腕などの変更指示。省略時は服の色と腕組み")
    parser.add_argument("--out", type=Path, required=True, help="新しいワークフロー JSON の保存先")
    args = parser.parse_args(argv)
    try:
        path = args.image.resolve(strict=True)
        root = (args.input_dir or path.parent).resolve(strict=True)
        name = path.relative_to(root).as_posix()
        if args.out.suffix.lower() != ".json":
            raise ValueError("保存先の拡張子は .json を指定してください。")
        size = dimensions(path)
        keep = detect_boundary(path, args.pose_model) if args.pose_model is not None else args.keep_top
        graph = make_workflow(*size, keep, name, prompt=args.prompt)
        payload = json.dumps(graph, ensure_ascii=False, indent=2) + "\n"
        with args.out.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(payload)
    except FileExistsError:
        parser.error("同名のファイルがあります。新しい保存先を指定してください。")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{size[0]}×{size[1]}、上部 {keep} 行を保持。保存先 {args.out}")


if __name__ == "__main__":
    main()
