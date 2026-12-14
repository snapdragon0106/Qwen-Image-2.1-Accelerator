import os
import unittest
from pathlib import Path
from unittest.mock import patch

import launch


class LaunchTests(unittest.TestCase):
    def test_reopen_only_the_same_local_engine(self):
        root = Path("ComfyUI").resolve()
        args = [
            str(root / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            "8188",
            "--extra-model-paths-config",
            str(launch.CONFIG),
        ]
        self.assertTrue(launch.same_server(root, 8188, args))
        self.assertFalse(launch.same_server(root, 8187, args))
        self.assertFalse(launch.same_server(root, 8188, args[:-1]))
        self.assertFalse(launch.same_server(root, 8188, args[:-1] + ["different.yaml"]))
        self.assertFalse(launch.same_server(root, 8188, ["other.py", *args[1:]]))
        self.assertFalse(launch.same_server(root, 8188, None))

    @patch.dict(os.environ, {}, clear=True)
    def test_reference_reuse_is_opt_in_and_child_only(self):
        default = launch.environment("auto")
        enabled = launch.environment("auto", reuse_reference=True)
        for name in ("Q21_LATENT_CACHE", "Q21_NEGATIVE_CACHE", "Q21_RELOAD_CACHE"):
            self.assertNotIn(name, default)
            self.assertEqual(enabled[name], "1")
            self.assertNotIn(name, os.environ)
            with patch.dict(os.environ, {name: "0"}):
                self.assertEqual(launch.environment("auto", reuse_reference=True)[name], "0")

    def test_reserve_override(self):
        for radeon in (True, False):
            cmd = launch.command(Path("ComfyUI"), 8188, radeon=radeon, reserve_vram=3.0)
            self.assertEqual(cmd.count("--reserve-vram"), 1)
            self.assertEqual(cmd[cmd.index("--reserve-vram") + 1], "3.0")
        for value in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                launch.command(Path("ComfyUI"), 8188, radeon=True, reserve_vram=value)
        with self.assertRaises(ValueError):
            launch.command(Path("ComfyUI"), 8188, radeon=False, cpu=True, reserve_vram=2.0)

    def test_explicit_cpu_does_not_force_hip(self):
        cmd = launch.command(Path("ComfyUI"), 8188, radeon=True, cpu=True)
        self.assertIn("--cpu", cmd)
        self.assertNotIn("--reserve-vram", cmd)

    def test_stock_and_fast_differ_only_by_extension(self):
        root = Path("ComfyUI")
        stock = launch.command(root, 18219, stock=True, browser=False, radeon=True, run_dir=root)
        fast = launch.command(root, 18219, stock=False, browser=False, radeon=True, run_dir=root)
        self.assertEqual(stock, fast[:-2])
        self.assertEqual(fast[-2], "--extra-model-paths-config")
        self.assertTrue(Path(fast[-1]).is_file())
        self.assertIn("--disable-async-offload", fast)
        self.assertIn("--disable-pinned-memory", fast)
        self.assertIn("--disable-auto-launch", fast)
        self.assertIn("--offline", fast)
        self.assertIn("127.0.0.1", fast)

    def test_no_radeon_overrides_on_cuda(self):
        args = launch.command(Path("ComfyUI"), 8188, radeon=False)
        self.assertNotIn("--disable-async-offload", args)
        self.assertNotIn("--reserve-vram", args)
        self.assertIn("--auto-launch", args)

    def test_invalid_port_rejected(self):
        for port in (0, -1, 65536):
            with self.assertRaises(ValueError):
                launch.command(Path("ComfyUI"), port, radeon=False)
