from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import exporter  # noqa: E402
import gpu  # noqa: E402
import hardware  # noqa: E402


class HardwareProfileTests(unittest.TestCase):
    def test_cuda_8gb_fp16_profile(self) -> None:
        profile = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=8192,
            compute_capability="8.9",
            ram_total_mb=32768,
            cpu_cores=8,
        )
        self.assertEqual(profile["device"], "cuda")
        self.assertEqual(profile["model"], "large-v3-turbo")
        self.assertEqual(profile["compute_type"], "float16")
        self.assertEqual(profile["batch_size"], 8)

    def test_cuda_12gb_large_v3_profile(self) -> None:
        profile = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=12288,
            compute_capability="8.6",
            ram_total_mb=32768,
            cpu_cores=8,
        )
        self.assertEqual(profile["model"], "large-v3")
        self.assertEqual(profile["batch_size"], 16)

    def test_cuda_pascal_sm6_avoids_fp16(self) -> None:
        profile = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=8192,
            compute_capability="6.1",
            ram_total_mb=16384,
            cpu_cores=4,
        )
        self.assertEqual(profile["device"], "cuda")
        self.assertNotEqual(profile["compute_type"], "float16")

    def test_cpu_only_recommends_int8_and_warns(self) -> None:
        profile = hardware.compute_recommended_profile(
            cuda_available=False,
            vram_total_mb=0,
            compute_capability=None,
            ram_total_mb=16384,
            cpu_cores=8,
        )
        self.assertEqual(profile["device"], "cpu")
        self.assertEqual(profile["compute_type"], "int8")
        self.assertEqual(profile["model"], "medium")
        warning = hardware.build_no_gpu_warning("cpu", 0, True)
        self.assertIsNotNone(warning)
        self.assertIn("lenta", warning.lower())

    def test_cpu_low_ram_recommends_small(self) -> None:
        profile = hardware.compute_recommended_profile(
            cuda_available=False,
            vram_total_mb=0,
            compute_capability=None,
            ram_total_mb=8192,
            cpu_cores=4,
        )
        self.assertEqual(profile["model"], "small")
        self.assertEqual(profile["batch_size"], 2)

    def test_gpu_monitor_cpu_fallback_snapshot(self) -> None:
        with mock.patch.object(gpu, "pynvml", None), mock.patch.object(
            gpu,
            "probe_torch_cuda",
            return_value={
                "torch_installed": False,
                "cuda_available": False,
                "device_name": "",
                "vram_total_mb": 0,
                "compute_capability": None,
                "rocm": False,
            },
        ):
            mon = gpu.GpuMonitor()
            snap = mon.snapshot()
            self.assertFalse(snap["available"])
            self.assertEqual(snap["backend"], "cpu")
            self.assertIsNotNone(snap["gpu_warning"])
            self.assertIn("recommended", snap)


class CrossPlatformHelpersTests(unittest.TestCase):
    def test_safe_filename_windows_reserved(self) -> None:
        self.assertEqual(exporter.safe_filename("CON"), "_CON")
        self.assertEqual(exporter.safe_filename("nul"), "_nul")
        self.assertEqual(exporter.safe_filename("Reunión... "), "Reunión")
        self.assertEqual(exporter.safe_filename("///"), "transcripcion")


if __name__ == "__main__":
    unittest.main()
