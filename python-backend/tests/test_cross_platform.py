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

    def test_cuda_blackwell_sm120_prefers_float16_over_int8(self) -> None:
        profile_8gb = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=8192,
            compute_capability="12.0",
            ram_total_mb=32768,
            cpu_cores=8,
        )
        self.assertEqual(profile_8gb["device"], "cuda")
        self.assertEqual(profile_8gb["model"], "large-v3-turbo")
        self.assertEqual(profile_8gb["compute_type"], "float16")

        profile_4gb = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=4096,
            compute_capability="12.0",
            ram_total_mb=16384,
            cpu_cores=8,
        )
        self.assertEqual(profile_4gb["compute_type"], "float16")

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

    def test_profile_respects_ctranslate2_compute_types_and_fw_version(self) -> None:
        # Older faster-whisper (<1.1.0) must avoid large-v3-turbo alias; limited compute types pick int8
        legacy_profile = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=8192,
            compute_capability="8.9",
            ram_total_mb=32768,
            cpu_cores=8,
            supported_compute_types=["int8", "float32"],
            faster_whisper_version="1.0.3",
        )
        self.assertEqual(legacy_profile["model"], "medium")
        self.assertEqual(legacy_profile["compute_type"], "int8")

        # Modern faster-whisper (>=1.1.0) with float16 keeps large-v3-turbo
        modern_profile = hardware.compute_recommended_profile(
            cuda_available=True,
            vram_total_mb=8192,
            compute_capability="8.9",
            ram_total_mb=32768,
            cpu_cores=8,
            supported_compute_types=["float16", "int8"],
            faster_whisper_version="1.2.0",
        )
        self.assertEqual(modern_profile["model"], "large-v3-turbo")
        self.assertEqual(modern_profile["compute_type"], "float16")

    def test_probe_torch_cuda_disables_cuda_when_ctranslate2_cuda_fails(self) -> None:
        import types

        fake_torch = types.ModuleType("torch")
        fake_torch.version = types.SimpleNamespace(cuda="12.8", hip=None)  # type: ignore[attr-defined]
        fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: True,
            get_device_name=lambda _idx: "NVIDIA GeForce RTX 4070",
            get_device_properties=lambda _idx: types.SimpleNamespace(total_memory=12 * 1024 * 1024 * 1024),
            get_device_capability=lambda _idx: (8, 9),
        )
        class _FakeTensor:
            def __add__(self, _other: int):
                return self

            def item(self) -> int:
                return 1

        fake_torch.zeros = lambda *_a, **_kw: _FakeTensor()  # type: ignore[attr-defined]

        fake_ct2 = types.ModuleType("ctranslate2")
        fake_ct2.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]

        def _broken_types(_dev: str):
            raise RuntimeError("Library cublas64_12.dll is not found")

        fake_ct2.get_supported_compute_types = _broken_types  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "ctranslate2": fake_ct2}), mock.patch.object(
            hardware, "configure_native_runtime_paths", return_value=[]
        ):
            info = hardware.probe_torch_cuda(force_refresh=True)
            self.assertFalse(info["cuda_available"])
            self.assertFalse(info["ctranslate2_cuda_ok"])
            self.assertIn("cublas64_12.dll", str(info["cuda_error"]))
            hardware.probe_torch_cuda(force_refresh=True)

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
        self.assertIn("speaker-diarization-community-1", warning)

    def test_diarization_falls_back_from_community_1_to_3_1_on_gated_403(self) -> None:
        aligned = {
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "Hola mundo."},
            ]
        }
        chosen_models: list[str] = []

        class _FallbackDiarizer:
            def __init__(self, model_name: str = "pyannote/speaker-diarization-community-1", token: str = "", device: str = "cpu") -> None:
                if model_name == "pyannote/speaker-diarization-community-1":
                    raise RuntimeError(
                        "GatedRepoError: 403 Client Error. Cannot access gated repo for url "
                        "https://huggingface.co/pyannote/speaker-diarization-community-1/resolve/main/config.yaml"
                    )
                chosen_models.append(model_name)

            def __call__(self, audio_path: str, **kwargs: object) -> dict[str, str]:
                return {"speaker": "SPEAKER_00"}

        out_res, warning = pipeline.run_diarization_safely(
            audio_path="dummy.wav",
            aligned_result=aligned,
            hf_token="hf_valid_for_3_1",
            device="cpu",
            min_speakers=None,
            max_speakers=None,
            progress_callback=lambda _p: None,
            diarization_cls=_FallbackDiarizer,
            assign_speakers_fn=lambda _d, r: {"segments": [{"start": 0.0, "end": 2.0, "text": "Hola mundo.", "speaker": "SPEAKER_00"}]},
        )
        self.assertIsNone(warning)
        self.assertEqual(chosen_models, ["pyannote/speaker-diarization-3.1"])
        self.assertEqual(out_res["segments"][0]["speaker"], "SPEAKER_00")

    def test_format_pipeline_error_translates_oom_and_dll(self) -> None:
        oom = pipeline.format_pipeline_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        self.assertIn("VRAM", oom)
        dll = pipeline.format_pipeline_error(RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"))
        self.assertIn("Diagnóstico del sistema", dll)
        sm120 = pipeline.format_pipeline_error(
            RuntimeError("CUDA error: no kernel image is available for execution on the device")
        )
        self.assertIn("CUDA 12.8", sm120)
        cublas_int8 = pipeline.format_pipeline_error(
            RuntimeError("cuBLAS failed with status CUBLAS_STATUS_NOT_SUPPORTED")
        )
        self.assertIn("float16", cublas_int8)
        tv_abi = pipeline.format_pipeline_error(
            ModuleNotFoundError("Could not import module 'Pipeline'. Are this object's requirements defined correctly?")
        )
        self.assertIn("torchvision", tv_abi)
        ta_err = pipeline.format_pipeline_error(
            AttributeError("module 'torchaudio' has no attribute 'AudioMetaData'")
        )
        self.assertIn("torchaudio", ta_err)
        win1314 = pipeline.format_pipeline_error(
            OSError("[WinError 1314] El cliente no dispone de un privilegio requerido")
        )
        self.assertIn("WinError 1314", win1314)

    def test_ensure_torchaudio_compat_restores_removed_attributes(self) -> None:
        import types

        fake_ta = types.ModuleType("torchaudio")
        with mock.patch.dict(sys.modules, {"torchaudio": fake_ta}):
            pipeline._ensure_torchaudio_compat()
            self.assertTrue(hasattr(fake_ta, "AudioMetaData"))
            self.assertTrue(callable(getattr(fake_ta, "list_audio_backends", None)))
            self.assertEqual(fake_ta.list_audio_backends(), ["soundfile"])

    def test_ensure_torch_load_compat_handles_weights_only_default_and_retry(self) -> None:
        import types

        calls: list[dict[str, object]] = []
        fake_torch = types.ModuleType("torch")

        def _fake_load(path: str, **kwargs: object) -> str:
            calls.append(dict(kwargs))
            if kwargs.get("weights_only") is True:
                raise RuntimeError("Weights only load failed: WeightsUnpickler error")
            return f"loaded:{path}"

        fake_torch.load = _fake_load  # type: ignore[attr-defined]
        fake_torch.serialization = types.SimpleNamespace(add_safe_globals=lambda _g: None)  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            pipeline._ensure_torch_load_compat()
            # Default call (weights_only omitted) becomes weights_only=False
            res1 = fake_torch.load("vad.bin")
            self.assertEqual(res1, "loaded:vad.bin")
            self.assertEqual(calls[-1]["weights_only"], False)

            # Explicit weights_only=True that hits WeightsUnpickler retries with False
            res2 = fake_torch.load("pyannote.ckpt", weights_only=True)
            self.assertEqual(res2, "loaded:pyannote.ckpt")
            self.assertEqual(calls[-2]["weights_only"], True)
            self.assertEqual(calls[-1]["weights_only"], False)

    def test_ensure_hf_windows_symlink_compat_falls_back_to_copy_on_winerror_1314(self) -> None:
        import types

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blobs = root / "blobs"
            snap = root / "snapshots" / "abc123"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            blob_file = blobs / "931c77a7"
            blob_file.write_text('{"ok": true}', encoding="utf-8")
            dst_file = snap / "preprocessor_config.json"

            fake_hf = types.ModuleType("huggingface_hub")
            fake_dl = types.ModuleType("huggingface_hub.file_download")
            fake_dl.are_symlinks_supported = lambda _dir=None: True  # type: ignore[attr-defined]

            def _failing_symlink(_src: str, _dst: str, new_blob: bool = False) -> None:
                err = OSError("privilege not held")
                err.winerror = 1314  # type: ignore[attr-defined]
                raise err

            fake_dl._create_symlink = _failing_symlink  # type: ignore[attr-defined]
            fake_hf.file_download = fake_dl  # type: ignore[attr-defined]

            with mock.patch.object(pipeline.sys, "platform", "win32"), mock.patch.dict(
                sys.modules,
                {"huggingface_hub": fake_hf, "huggingface_hub.file_download": fake_dl},
            ):
                pipeline._ensure_hf_windows_symlink_compat()
                self.assertFalse(fake_dl.are_symlinks_supported(str(root)))
                fake_dl._create_symlink(str(Path("..") / ".." / "blobs" / "931c77a7"), str(dst_file))
                self.assertTrue(dst_file.is_file())
                self.assertEqual(dst_file.read_text(encoding="utf-8"), '{"ok": true}')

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

            with db.TranscriptDB(db_path=db_path) as store:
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
