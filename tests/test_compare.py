import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from tools import compare


def history(ms=1200, prefix="before", cache=("1",)):
    graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "model.gguf"}},
        "4": {"class_type": "TextEncodeQwenImage21", "inputs": {"prompt": "private text"}},
        "5": {"class_type": "KSampler", "inputs": {"steps": 25, "seed": 1}},
        "6": {"class_type": "VAEDecode", "inputs": {}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix}},
    }
    return {
        "job": {
            "prompt": [0, "job", graph, {}, ["7"]],
            "outputs": {
                "7": {"images": [{"filename": "private.png", "subfolder": "", "type": "output"}]}
            },
            "status": {
                "completed": True,
                "status_str": "success",
                "messages": [
                    ["execution_start", {"timestamp": 10, "prompt_id": "job"}],
                    ["execution_cached", {"nodes": list(cache), "prompt_id": "job"}],
                    ["execution_success", {"timestamp": 10 + ms, "prompt_id": "job"}],
                ],
            },
        }
    }


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.a = history()
        self.b = history(600, prefix="after")
        self.img = Image.new("RGB", (3, 2), (0, 0, 0))

    def compare(self, img=None):
        return compare.measure(
            compare.unpack(self.a), compare.unpack(self.b), self.img, self.img if img is None else img
        )

    def test_prefix_and_loader_cache_are_accepted_without_leaking_input(self):
        result = self.compare()
        self.assertTrue(result["identical"])
        self.assertEqual(result["stock_s"], 1.2)
        self.assertEqual(result["fast_s"], 0.6)
        self.assertEqual(result["speedup"], 2.0)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(len(result["stock_rgb_sha256"]), 64)
        self.assertEqual(result["stock_rgb_sha256"], result["fast_rgb_sha256"])

    def test_counts_pixels_not_channels(self):
        changed = self.img.copy()
        changed.putpixel((2, 0), (1, 3, 2))
        changed.putpixel((0, 1), (0, 0, 6))
        result = self.compare(changed)
        self.assertFalse(result["identical"])
        self.assertEqual(result["different_pixels"], 2)
        self.assertEqual(result["max_channel_delta"], 6)
        self.assertNotEqual(result["stock_rgb_sha256"], result["fast_rgb_sha256"])

    def test_reject_different_shape(self):
        with self.assertRaises(ValueError):
            self.compare(Image.new("RGB", (2, 3)))

    def test_reject_changed_inputs(self):
        for node, name in [("4", "prompt"), ("5", "seed"), ("5", "steps")]:
            self.b = history()
            self.b["job"]["prompt"][2][node]["inputs"][name] = "other"
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.compare()

    def test_reject_cached_work_and_mismatched_loads(self):
        for cache in ((), ("4",), ("5",), ("6",), ("7",)):
            self.b = history(cache=cache)
            with self.subTest(cache=cache), self.assertRaises(ValueError):
                self.compare()

    def test_reject_incomplete_or_invalid_measurement(self):
        for ms in (0, -1):
            with self.assertRaises(ValueError):
                compare.unpack(history(ms))
        self.b["job"]["status"]["completed"] = False
        with self.assertRaises(ValueError):
            self.compare()
        self.b = history()
        self.b["job"]["status"]["messages"].pop()
        with self.assertRaises(ValueError):
            self.compare()

    def test_cli_reads_history_and_png_and_fails_on_one_pixel_difference(self):
        png = io.BytesIO()
        self.img.save(png, format="PNG")
        other = io.BytesIO()
        changed = self.img.copy()
        changed.putpixel((0, 0), (0, 0, 1))
        changed.save(other, format="PNG")
        read_png = Image.open
        for different in (False, True):

            def open_png(path, **options):
                edited = path.parent.parent.name == "fast" and different
                return read_png(other if edited else png, **options)

            output = io.StringIO()
            with (
                patch.object(Path, "read_text", return_value=json.dumps(self.a)),
                patch.object(Image, "open", open_png),
                redirect_stdout(output),
            ):
                code = compare.main(["stock", "fast"])
            self.assertEqual(code, int(different))
            summary = json.loads(output.getvalue())
            self.assertEqual(set(summary), {"normal", "image_edit"})
            self.assertEqual(summary["image_edit"]["different_pixels"], int(different))
            self.assertNotIn("private", output.getvalue())


if __name__ == "__main__":
    unittest.main()
