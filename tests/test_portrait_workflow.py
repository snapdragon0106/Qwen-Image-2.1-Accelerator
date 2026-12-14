import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from tools import portrait_workflow as portrait


class PortraitWorkflowTests(unittest.TestCase):
    def test_saved_portrait_is_exactly_the_benchmarked_template(self):
        graph = portrait.make_workflow(941, 1672, 778)
        self.assertEqual(graph, json.loads(portrait.TEMPLATE.read_text(encoding="utf-8")))
        self.assertEqual(len(graph["nodes"]), 15)
        nodes = {n["id"]: n for n in graph["nodes"]}
        self.assertEqual(nodes[8]["widgets_values"][0], "reference.png")
        self.assertEqual(nodes[1]["widgets_values"], ["qwen-image-2.1-UC-Q8_0.gguf"])
        self.assertEqual(nodes[5]["widgets_values"][2:], [25, 4.0, "euler", "simple", 1.0])
        for link, src, slot, dst, port, kind in graph["links"]:
            self.assertEqual(nodes[dst]["inputs"][port]["link"], link)
            self.assertEqual(nodes[dst]["inputs"][port]["type"], kind)
            self.assertIn(link, nodes[src]["outputs"][slot]["links"])

    def test_geometry_protects_the_requested_top_and_fits_the_original_canvas(self):
        for w, h, y in ((1080, 1920, 920), (1001, 1803, 881), (768, 768, 430), (941, 1672, 778)):
            graph = portrait.make_workflow(w, h, y, "photos/pic [2].png", prompt="服を青色に")
            n = {k["id"]: k["widgets_values"] for k in graph["nodes"]}
            self.assertEqual(n[4][0], "服を青色に")
            self.assertEqual(n[8][0], "photos/pic [2].png")
            self.assertEqual(n[21][:3], [768, 768, 0])
            self.assertEqual(n[21][3] + 768, n[20][2])
            self.assertEqual(n[24][1] + n[24][3], 768)
            self.assertAlmostEqual(n[21][3] + n[24][3], y * n[20][2] / h, delta=0.5)
            self.assertEqual(n[25], [0, y, False])
            self.assertEqual(n[26][1:3], [w, h - y])
            self.assertEqual(n[22][1:], [w, h - y])
            self.assertGreater(n[23][1], 0)
            self.assertLess(n[23][1], h - y)

    def test_unsafe_paths_and_impossible_crops_are_rejected(self):
        for name in ("", "C:/photos/portrait.png", "/raw.png", "../p.png", "p.png [temp]"):
            with self.assertRaises(ValueError):
                portrait.make_workflow(941, 1672, 778, name)
        for args in (
            (4, 4, 3),
            (800, 400, 200),
            (100, 5000, 4950),
            (941, 1672, 640),
            (941, 1672, 1660),
            (941, 1672, 0),
            (941, 1672, 1672),
            (941, 1672, True),
        ):
            with self.assertRaises(ValueError):
                portrait.make_workflow(*args)
        with self.assertRaises(ValueError):
            portrait.make_workflow(941, 1672, 778, prompt=" ")

    def test_dimensions_follow_loadimage_orientation_without_writing_the_source(self):
        img = MagicMock(size=(1672, 941), mode="RGB", n_frames=1, info={})
        img.getexif.return_value = {274: 6}
        with patch.object(portrait.Image, "open") as reader:
            reader.return_value.__enter__.return_value = img
            self.assertEqual(portrait.dimensions(Path("sample.png")), (941, 1672))
            img.n_frames = 2
            with self.assertRaises(ValueError):
                portrait.dimensions(Path("sample.png"))
            img.n_frames, img.mode = 1, "RGBA"
            with self.assertRaises(ValueError):
                portrait.dimensions(Path("sample.png"))
            img.save.assert_not_called()

    def test_command_cannot_overwrite_an_existing_file(self):
        with (
            patch.object(portrait, "dimensions", return_value=(941, 1672)),
            patch.object(portrait, "make_workflow", return_value={}),
            patch.object(Path, "open", side_effect=FileExistsError) as write,
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as chosen,
        ):
            portrait.main([__file__, "--out", "existing.json", "--keep-top", "778"])
        self.assertEqual(chosen.exception.code, 2)
        self.assertEqual(write.call_args.args[0], "x")

    @staticmethod
    def landmarks():
        face = np.zeros((3, 68, 3))
        face[:] = [450, 520, 0.96]
        face[:, 0, 0] = 235
        face[:, 16, 0] = 660
        face[:, 8, 1] = [775, 776.6, 775]
        face[:, 36:42, :2] = [342, 449]
        face[:, 42:48, :2] = [554, 449]
        face[:, 48:68, :2] = [443, 662]
        return face

    def test_automatic_boundary_includes_lowest_jaw_across_scales(self):
        points = self.landmarks()
        self.assertEqual(portrait.protected_rows(941, 1672, points), 778)
        points[:, 9, 1] = 779
        self.assertEqual(portrait.protected_rows(941, 1672, points), 780)

    def test_automatic_boundary_rejects_inconsistent_or_missing_face(self):
        for index, value in [
            ((1, 8, 1), 813),
            ((2, 7, 2), 0.1),
            ((1, 39, 0), float("nan")),
            ((slice(None), 16, 0), 960),
            ((slice(None), slice(42, 48), 0), 348),
            ((slice(None), 8, 1), 340),
        ]:
            points = self.landmarks()
            points[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                portrait.protected_rows(941, 1672, points)
        with self.assertRaises(ValueError):
            portrait.protected_rows(941, 1672, self.landmarks()[:1])

    def test_automatic_mode_requires_known_local_weights(self):
        with self.assertRaisesRegex(ValueError, "DWPose"):
            portrait.detect_boundary(Path("never-opened.png"), Path(__file__))

    def test_manual_and_automatic_boundary_are_exclusive(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as chosen:
            portrait.main(
                [__file__, "--pose-model", "model.onnx", "--keep-top", "778", "--out", "unused.json"]
            )
        self.assertEqual(chosen.exception.code, 2)
