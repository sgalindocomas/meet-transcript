from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import db  # noqa: E402
import exporter  # noqa: E402
import gpu  # noqa: E402
import hardware  # noqa: E402
import pipeline  # noqa: E402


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


class ResilientPipelineAndDiagnosticsTests(unittest.TestCase):
    def test_safe_filename_windows_reserved(self) -> None:
        self.assertEqual(exporter.safe_filename("CON"), "_CON")
        self.assertEqual(exporter.safe_filename("nul"), "_nul")
        self.assertEqual(exporter.safe_filename("Reunión... "), "Reunión")
        self.assertEqual(exporter.safe_filename("///"), "transcripcion")

    def test_diarization_failure_keeps_segments_and_returns_warning(self) -> None:
        aligned = {
            "segments": [
                {"start": 0.0, "end": 2.5, "text": "Hola equipo, bienvenidos."},
                {"start": 2.6, "end": 5.0, "text": "Vamos a revisar el proyecto."},
            ]
        }

        class _BrokenDiarizer:
            def __init__(self, token: str, device: str) -> None:
                raise RuntimeError("401 Client Error: Unauthorized for url: https://huggingface.co/pyannote/speaker-diarization-3.1")

        out_res, warning = pipeline.run_diarization_safely(
            audio_path="dummy.wav",
            aligned_result=aligned,
            hf_token="hf_invalid_token",
            device="cpu",
            min_speakers=None,
            max_speakers=None,
            progress_callback=lambda _p: None,
            diarization_cls=_BrokenDiarizer,
            assign_speakers_fn=lambda _d, r: r,
        )
        self.assertEqual(len(out_res["segments"]), 2)
        self.assertIsNotNone(warning)
        assert warning is not None
        self.assertIn("sin diarización", warning.lower())
        self.assertIn("speaker-diarization-3.1", warning)

    def test_format_pipeline_error_translates_oom_and_dll(self) -> None:
        oom = pipeline.format_pipeline_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        self.assertIn("VRAM", oom)
        dll = pipeline.format_pipeline_error(RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"))
        self.assertIn("Diagnóstico del sistema", dll)

    def test_db_migrates_legacy_schema_and_stores_warning_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            # Simulate an older DB created before warning_message existed
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """
                CREATE TABLE sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_sec REAL DEFAULT 0,
                    mode TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    mic_audio_path TEXT,
                    system_audio_path TEXT,
                    language TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    phase TEXT DEFAULT 'queued',
                    progress REAL DEFAULT 0,
                    offset_ms INTEGER DEFAULT 0,
                    error_message TEXT,
                    raw_mic_segments_json TEXT,
                    raw_sys_segments_json TEXT
                );
                """
            )
            conn.commit()
            conn.close()

            store = db.TranscriptDB(db_path=db_path)
            sess = store.create_session(
                title="Prueba HF",
                mode="imported",
                audio_path="test.wav",
                language="es",
                model="small",
            )
            store.save_transcription_result(
                sess["id"],
                segments=[{"start": 0.0, "end": 1.2, "speaker": "SPEAKER_00", "text": "Probando"}],
                duration_sec=1.2,
                warning_message="Aviso de prueba de token HF",
            )
            detail = store.get_session_detail(sess["id"])
            self.assertIsNotNone(detail)
            assert detail is not None
            self.assertEqual(detail["status"], "done")
            self.assertEqual(detail["warning_message"], "Aviso de prueba de token HF")
            self.assertEqual(len(detail["segments"]), 1)

    def test_configure_native_runtime_paths_adds_torch_lib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "site-packages"
            torch_lib = sp / "torch" / "lib"
            torch_lib.mkdir(parents=True)
            with mock.patch.object(hardware, "_candidate_site_packages", return_value=[sp]):
                added = hardware.configure_native_runtime_paths()
                self.assertIn(str(torch_lib), added)
                self.assertIn(str(torch_lib), hardware.os.environ.get("PATH", ""))


if __name__ == "__main__":
    unittest.main()
