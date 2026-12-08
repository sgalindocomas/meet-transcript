from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (str(BACKEND_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shim_helpers import call_fastapi_route, install_missing_shims, restore_shims  # noqa: E402
import db as db_mod  # noqa: E402
import pipeline  # noqa: E402


class PipelineDispatcherTests(unittest.TestCase):
    def _make_worker(self, tmp: Path) -> tuple[pipeline.WhisperXWorker, list[dict]]:
        store = db_mod.TranscriptDB(db_path=tmp / "test.db")
        events: list[dict] = []
        worker = pipeline.WhisperXWorker(db=store, broadcast_fn=events.append)
        return worker, events

    def test_transcription_job_defaults_and_format_sherpa_warning(self) -> None:
        job = pipeline.TranscriptionJob(session_id="s1", audio_path="a.wav", mode="imported")
        self.assertEqual(job.stt_provider, "whisperx")
        self.assertEqual(job.diarization_provider, "sherpa_onnx")

        for exc in (
            ModuleNotFoundError("No module named 'sherpa_onnx'"),
            RuntimeError("urlopen error timed out"),
            MemoryError("out of memory"),
            ValueError("corrupt onnx archive"),
            RuntimeError("unexpected failure"),
        ):
            msg = pipeline.format_sherpa_warning(exc)
            self.assertIn("Sherpa-ONNX", msg)
            self.assertNotIn("Hugging Face", msg)
            self.assertNotIn("token HF", msg)

    def test_assign_word_speakers_fallback(self) -> None:
        aligned = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 3.0,
                    "text": "Hola que tal",
                    "words": [
                        {"word": "Hola", "start": 0.1, "end": 0.5},
                        {"word": "que", "start": 1.5, "end": 2.0},
                        {"word": "tal", "start": 2.1, "end": 2.8},
                    ],
                }
            ]
        }
        diarize_rows = [
            {"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00"},
            {"start": 1.2, "end": 3.0, "speaker": "SPEAKER_01"},
        ]
        # Force ImportError on whisperx.diarize so fallback runs
        with mock.patch.dict(sys.modules, {"whisperx": None, "whisperx.diarize": None}):
            out = pipeline._assign_word_speakers(diarize_rows, aligned)
        self.assertEqual(out["segments"][0]["words"][0]["speaker"], "SPEAKER_00")
        self.assertEqual(out["segments"][0]["words"][1]["speaker"], "SPEAKER_01")
        self.assertEqual(out["segments"][0]["speaker"], "SPEAKER_01")

    def test_run_selected_diarization_none_and_diarize_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            worker, _ = self._make_worker(Path(tmp_str))
            try:
                aligned = {"segments": [{"start": 0.0, "end": 1.0, "text": "hola"}]}
                settings = types.SimpleNamespace(diarization_provider="sherpa_onnx", sherpa_clustering_threshold=0.5)

                job_none = pipeline.TranscriptionJob("s1", "a.wav", "imported", diarize=True, diarization_provider="none")
                res1, warn1, prov1 = worker._run_selected_diarization(
                    job=job_none, settings=settings, hf_token="", device="cpu",
                    audio_array=[0.0], audio_path="a.wav", aligned_result=aligned,
                    base_progress=73.0, progress_span=23.0, is_dual_track=False,
                )
                self.assertEqual(res1, aligned)
                self.assertIsNone(warn1)
                self.assertEqual(prov1, "none")

                job_false = pipeline.TranscriptionJob("s2", "a.wav", "imported", diarize=False, diarization_provider="sherpa_onnx")
                res2, warn2, prov2 = worker._run_selected_diarization(
                    job=job_false, settings=settings, hf_token="", device="cpu",
                    audio_array=[0.0], audio_path="a.wav", aligned_result=aligned,
                    base_progress=73.0, progress_span=23.0, is_dual_track=False,
                )
                self.assertEqual(res2, aligned)
                self.assertIsNone(warn2)
                self.assertEqual(prov2, "none")
            finally:
                worker.stop()
                worker.db._conn.close()

    def test_run_selected_diarization_sherpa_success_empty_error_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            worker, events = self._make_worker(Path(tmp_str))
            try:
                sess = worker.db.create_session("T", "imported", "a.wav", "es", "small")
                sid = sess["id"]
                settings = types.SimpleNamespace(diarization_provider="sherpa_onnx", sherpa_clustering_threshold=0.65)
                aligned = {"segments": [{"start": 0.0, "end": 2.0, "text": "Hola", "words": [{"word": "Hola", "start": 0.1, "end": 0.8}]}]}

                fake_sd = types.ModuleType("sherpa_diarizer")
                fake_sd.is_sherpa_package_installed = lambda: True  # type: ignore[attr-defined]
                fake_sd.is_sherpa_models_ready = lambda: False  # type: ignore[attr-defined]
                dl_called = []
                fake_sd.ensure_sherpa_models = lambda progress_cb=None: dl_called.append(True) or (Path("s"), Path("e"))  # type: ignore[attr-defined]

                def _run_ok(**kwargs):
                    self.assertEqual(kwargs["threshold"], 0.65)
                    kwargs["progress_callback"](0.5)
                    return [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_01"}]

                fake_sd.run_sherpa_diarization = _run_ok  # type: ignore[attr-defined]

                job = pipeline.TranscriptionJob(sid, "a.wav", "imported", diarization_provider="sherpa_onnx")
                with mock.patch.dict(sys.modules, {"sherpa_diarizer": fake_sd, "whisperx.diarize": None}):
                    out, warn, prov = worker._run_selected_diarization(
                        job=job, settings=settings, hf_token="", device="cpu",
                        audio_array=[0.1, 0.2], audio_path="a.wav", aligned_result=aligned,
                        base_progress=73.0, progress_span=23.0, is_dual_track=False,
                    )
                self.assertTrue(dl_called)
                self.assertIsNone(warn)
                self.assertEqual(prov, "sherpa_onnx")
                self.assertEqual(out["segments"][0]["speaker"], "SPEAKER_01")
                self.assertTrue(any("Descargando modelos locales Sherpa-ONNX" in e["message"] for e in events))

                # Empty diarize_df -> warning=None, aligned kept
                fake_sd.is_sherpa_models_ready = lambda: True  # type: ignore[attr-defined]
                fake_sd.run_sherpa_diarization = lambda **_kw: []  # type: ignore[attr-defined]
                with mock.patch.dict(sys.modules, {"sherpa_diarizer": fake_sd}):
                    out_empty, warn_empty, _ = worker._run_selected_diarization(
                        job=job, settings=settings, hf_token="", device="cpu",
                        audio_array=[0.1], audio_path="a.wav", aligned_result=aligned,
                        base_progress=68.0, progress_span=26.0, is_dual_track=True,
                    )
                self.assertIsNone(warn_empty)
                self.assertEqual(out_empty, aligned)

                # Non-cancel error -> Spanish Sherpa warning, transcript preserved
                fake_sd.run_sherpa_diarization = lambda **_kw: (_ for _ in ()).throw(RuntimeError("onnx load error"))  # type: ignore[attr-defined]
                with mock.patch.dict(sys.modules, {"sherpa_diarizer": fake_sd}):
                    out_err, warn_err, _ = worker._run_selected_diarization(
                        job=job, settings=settings, hf_token="", device="cpu",
                        audio_array=[0.1], audio_path="a.wav", aligned_result=aligned,
                        base_progress=73.0, progress_span=23.0, is_dual_track=False,
                    )
                self.assertEqual(out_err, aligned)
                self.assertIsNotNone(warn_err)
                assert warn_err is not None
                self.assertIn("Sherpa-ONNX", warn_err)
                self.assertNotIn("Hugging Face", warn_err)

                # CancelledError propagates
                fake_sd.run_sherpa_diarization = lambda **_kw: (_ for _ in ()).throw(pipeline.CancelledError("stop"))  # type: ignore[attr-defined]
                with mock.patch.dict(sys.modules, {"sherpa_diarizer": fake_sd}):
                    with self.assertRaises(pipeline.CancelledError):
                        worker._run_selected_diarization(
                            job=job, settings=settings, hf_token="", device="cpu",
                            audio_array=[0.1], audio_path="a.wav", aligned_result=aligned,
                            base_progress=73.0, progress_span=23.0, is_dual_track=False,
                        )
            finally:
                worker.stop()
                worker.db._conn.close()

    def test_run_selected_diarization_pyannote_and_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            worker, events = self._make_worker(Path(tmp_str))
            try:
                sess = worker.db.create_session("P", "imported", "a.wav", "es", "small")
                sid = sess["id"]
                settings = types.SimpleNamespace(diarization_provider="pyannote", sherpa_clustering_threshold=0.5)
                aligned = {"segments": [{"start": 0.0, "end": 1.0, "text": "hola"}]}

                # Missing HF token -> legacy warning=None
                job_py = pipeline.TranscriptionJob(sid, "a.wav", "imported", diarization_provider="pyannote")
                out_no_tok, warn_no_tok, prov = worker._run_selected_diarization(
                    job=job_py, settings=settings, hf_token="", device="cpu",
                    audio_array=[0.0], audio_path="a.wav", aligned_result=aligned,
                    base_progress=73.0, progress_span=23.0, is_dual_track=False,
                )
                self.assertEqual(prov, "pyannote")
                self.assertIsNone(warn_no_tok)
                self.assertEqual(out_no_tok, aligned)
                self.assertTrue(any("Sin HF Token" in e["message"] for e in events))

                # Valid HF token -> imports whisperx.diarize lazily
                fake_wx_diarize = types.ModuleType("whisperx.diarize")
                fake_wx_diarize.DiarizationPipeline = object  # type: ignore[attr-defined]
                fake_wx_diarize.assign_word_speakers = lambda d, r: r  # type: ignore[attr-defined]
                with mock.patch.dict(sys.modules, {"whisperx.diarize": fake_wx_diarize}), mock.patch.object(
                    pipeline, "run_diarization_safely", return_value=({"segments": [{"start": 0.0, "end": 1.0, "text": "hola", "speaker": "SPEAKER_00"}]}, None)
                ) as run_safe_mock:
                    out_ok, warn_ok, _ = worker._run_selected_diarization(
                        job=job_py, settings=settings, hf_token="hf_tok", device="cpu",
                        audio_array=[0.0], audio_path="a.wav", aligned_result=aligned,
                        base_progress=68.0, progress_span=26.0, is_dual_track=True,
                    )
                self.assertIsNone(warn_ok)
                self.assertTrue(run_safe_mock.called)
                self.assertEqual(out_ok["segments"][0]["speaker"], "SPEAKER_00")

                # Unsupported diarization provider
                job_bad = pipeline.TranscriptionJob(sid, "a.wav", "imported", diarization_provider="mystery")
                out_bad, warn_bad, prov_bad = worker._run_selected_diarization(
                    job=job_bad, settings=settings, hf_token="", device="cpu",
                    audio_array=[0.0], audio_path="a.wav", aligned_result=aligned,
                    base_progress=73.0, progress_span=23.0, is_dual_track=False,
                )
                self.assertEqual(prov_bad, "mystery")
                self.assertEqual(out_bad, aligned)
                self.assertIsNotNone(warn_bad)
            finally:
                worker.stop()
                worker.db._conn.close()

    def test_process_job_end_to_end_dual_and_single_without_pyannote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            worker, events = self._make_worker(tmp)
            try:
                mic_wav = tmp / "mic.wav"
                sys_wav = tmp / "sys.wav"
                mic_wav.write_bytes(b"RIFF")
                sys_wav.write_bytes(b"RIFF")

                fake_torch = types.ModuleType("torch")
                fake_torch.set_num_threads = lambda _n: None  # type: ignore[attr-defined]
                fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]

                class _FakeAsr:
                    def transcribe(self, audio, **_kw):
                        return {"language": "es", "segments": [{"start": 0.0, "end": 1.5, "text": "Hola mundo"}]}

                fake_wx = types.ModuleType("whisperx")
                fake_wx.load_model = lambda *_a, **_kw: _FakeAsr()  # type: ignore[attr-defined]
                fake_wx.load_audio = lambda _p: [0.0] * 16000  # type: ignore[attr-defined]
                fake_wx.load_align_model = lambda **_kw: (object(), {})  # type: ignore[attr-defined]
                fake_wx.align = lambda segs, *_a, **_kw: {"segments": [{"start": s["start"], "end": s["end"], "text": s["text"], "words": [{"word": "Hola", "start": 0.1, "end": 0.5}]} for s in segs]}  # type: ignore[attr-defined]

                fake_cfg = types.ModuleType("config")
                fake_settings = types.SimpleNamespace(
                    stt_provider="whisperx",
                    diarization_provider="sherpa_onnx",
                    sherpa_clustering_threshold=0.5,
                    auto_export_txt=False,
                    output_dir="",
                    txt_include_timestamps=False,
                )
                fake_cfg.load_settings = lambda: fake_settings  # type: ignore[attr-defined]
                fake_cfg.resolve_hf_token = lambda _s: ""  # type: ignore[attr-defined]

                fake_sd = types.ModuleType("sherpa_diarizer")
                fake_sd.is_sherpa_package_installed = lambda: True  # type: ignore[attr-defined]
                fake_sd.is_sherpa_models_ready = lambda: True  # type: ignore[attr-defined]
                fake_sd.ensure_sherpa_models = lambda progress_cb=None: (Path("s"), Path("e"))  # type: ignore[attr-defined]
                fake_sd.run_sherpa_diarization = lambda **_kw: [{"start": 0.0, "end": 1.5, "speaker": "SPEAKER_01"}]  # type: ignore[attr-defined]

                # Note: whisperx.diarize is intentionally blocked (None) to prove sherpa_onnx never imports it!
                with mock.patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "whisperx": fake_wx,
                        "whisperx.diarize": None,
                        "config": fake_cfg,
                        "sherpa_diarizer": fake_sd,
                    },
                ), mock.patch.object(
                    pipeline, "probe_torch_cuda", return_value={"cuda_available": False, "vram_total_mb": 0, "compute_capability": None}
                ), mock.patch.object(
                    pipeline, "get_memory_info_mb", return_value=(8192, 16384, 50.0)
                ), mock.patch.object(
                    pipeline, "get_cpu_counts", return_value=(4, 8)
                ):
                    # 1. Unsupported stt_provider raises ValueError
                    with self.assertRaises(ValueError):
                        worker._process_job(
                            pipeline.TranscriptionJob("bad", str(sys_wav), "imported", stt_provider="cloud_x")
                        )

                    # 2. Dual-track with sherpa_onnx: mic keeps local_speaker_name, sys gets SPEAKER_01
                    sess_dual = worker.db.create_session(
                        "Dual", "dual_track", str(sys_wav), mic_audio_path=str(mic_wav), system_audio_path=str(sys_wav), language="es", model="small"
                    )
                    worker._process_job(
                        pipeline.TranscriptionJob(
                            sess_dual["id"],
                            str(sys_wav),
                            "dual_track",
                            mic_audio_path=str(mic_wav),
                            system_audio_path=str(sys_wav),
                            local_speaker_name="Salva",
                            diarization_provider="sherpa_onnx",
                        )
                    )
                    detail_dual = worker.db.get_session_detail(sess_dual["id"])
                    assert detail_dual is not None
                    speakers = {s["speaker_id"] for s in detail_dual["segments"]}
                    self.assertIn("Salva", speakers)
                    self.assertIn("SPEAKER_01", speakers)

                    # 3. Single-track sherpa failure -> warning saved, done_msg mentions Sherpa-ONNX (not token/PyAnnote)
                    events.clear()
                    fake_sd.run_sherpa_diarization = lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[attr-defined]
                    sess_single = worker.db.create_session("Single", "imported", str(sys_wav), language="es", model="small")
                    worker._process_job(
                        pipeline.TranscriptionJob(
                            sess_single["id"],
                            str(sys_wav),
                            "imported",
                            diarization_provider="sherpa_onnx",
                        )
                    )
                    detail_single = worker.db.get_session_detail(sess_single["id"])
                    assert detail_single is not None
                    self.assertEqual(detail_single["status"], "done")
                    self.assertIn("Sherpa-ONNX", detail_single["warning_message"])
                    done_events = [e for e in events if e.get("status") == "done"]
                    self.assertTrue(done_events)
                    self.assertIn("Sherpa-ONNX", done_events[-1]["message"])
                    self.assertNotIn("PyAnnote", done_events[-1]["message"])
            finally:
                worker.stop()
                worker.db._conn.close()

    def test_call_with_optional_progress_handles_legacy_and_modern_signatures(self) -> None:
        seen: list[float] = []

        def _modern(x: int, progress_callback=None):
            if progress_callback is not None:
                progress_callback(42.0)
            return x + 1

        def _legacy(x: int):
            return x + 2

        def _wrapped_legacy(x: int, **kwargs):
            if "progress_callback" in kwargs:
                raise TypeError("FasterWhisperPipeline.transcribe() got an unexpected keyword argument 'progress_callback'")
            return x + 3

        def _broken_unrelated(x: int, **_kwargs):
            raise TypeError("unsupported operand type(s)")

        self.assertEqual(
            pipeline._call_with_optional_progress(_modern, 10, progress_callback=seen.append),
            11,
        )
        self.assertEqual(seen, [42.0])
        self.assertEqual(
            pipeline._call_with_optional_progress(_legacy, 10, progress_callback=seen.append),
            12,
        )
        self.assertEqual(
            pipeline._call_with_optional_progress(_wrapped_legacy, 10, progress_callback=seen.append),
            13,
        )
        with self.assertRaises(TypeError):
            pipeline._call_with_optional_progress(_broken_unrelated, 10, progress_callback=seen.append)

    def test_process_job_succeeds_without_progress_callback_support(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            worker, _events = self._make_worker(tmp)
            try:
                mic_wav = tmp / "mic.wav"
                sys_wav = tmp / "sys.wav"
                mic_wav.write_bytes(b"RIFF")
                sys_wav.write_bytes(b"RIFF")

                fake_torch = types.ModuleType("torch")
                fake_torch.set_num_threads = lambda _n: None  # type: ignore[attr-defined]
                fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]

                class _LegacyAsr:
                    def transcribe(self, audio, batch_size=None, language=None):
                        return {"language": language or "es", "segments": [{"start": 0.0, "end": 1.2, "text": "Prueba sin callback"}]}

                def _legacy_align(segments, model_a, metadata, audio, device, return_char_alignments=False):
                    return {
                        "segments": [
                            {
                                "start": s["start"],
                                "end": s["end"],
                                "text": s["text"],
                                "words": [{"word": "Prueba", "start": 0.1, "end": 0.4}],
                            }
                            for s in segments
                        ]
                    }

                class _LegacyDiarizer:
                    def __init__(self, token: str = "", device: str = "cpu") -> None:
                        self.device = device

                    def __call__(self, audio_path: str, min_speakers=None, max_speakers=None):
                        return [{"start": 0.0, "end": 1.2, "speaker": "SPEAKER_00"}]

                fake_wx = types.ModuleType("whisperx")
                fake_wx.load_model = lambda *_a, **_kw: _LegacyAsr()  # type: ignore[attr-defined]
                fake_wx.load_audio = lambda _p: [0.0] * 16000  # type: ignore[attr-defined]
                fake_wx.load_align_model = lambda **_kw: (object(), {})  # type: ignore[attr-defined]
                fake_wx.align = _legacy_align  # type: ignore[attr-defined]

                fake_wx_diarize = types.ModuleType("whisperx.diarize")
                fake_wx_diarize.DiarizationPipeline = _LegacyDiarizer  # type: ignore[attr-defined]
                fake_wx_diarize.assign_word_speakers = lambda _d, r: {  # type: ignore[attr-defined]
                    "segments": [{**s, "speaker": "SPEAKER_00"} for s in r.get("segments", [])]
                }

                fake_cfg = types.ModuleType("config")
                fake_settings = types.SimpleNamespace(
                    stt_provider="whisperx",
                    diarization_provider="pyannote",
                    sherpa_clustering_threshold=0.5,
                    auto_export_txt=False,
                    output_dir="",
                    txt_include_timestamps=False,
                )
                fake_cfg.load_settings = lambda: fake_settings  # type: ignore[attr-defined]
                fake_cfg.resolve_hf_token = lambda _s: "hf_dummy"  # type: ignore[attr-defined]

                with mock.patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "whisperx": fake_wx,
                        "whisperx.diarize": fake_wx_diarize,
                        "config": fake_cfg,
                    },
                ), mock.patch.object(
                    pipeline, "probe_torch_cuda", return_value={"cuda_available": False, "vram_total_mb": 0, "compute_capability": None}
                ), mock.patch.object(
                    pipeline, "get_memory_info_mb", return_value=(8192, 16384, 50.0)
                ), mock.patch.object(
                    pipeline, "get_cpu_counts", return_value=(4, 8)
                ):
                    sess_single = worker.db.create_session("SingleLegacy", "imported", str(sys_wav), language="es", model="small")
                    worker._process_job(
                        pipeline.TranscriptionJob(
                            sess_single["id"],
                            str(sys_wav),
                            "imported",
                            diarization_provider="pyannote",
                        )
                    )
                    detail_single = worker.db.get_session_detail(sess_single["id"])
                    assert detail_single is not None
                    self.assertEqual(detail_single["status"], "done")
                    self.assertIsNone(detail_single["warning_message"])
                    self.assertEqual(detail_single["segments"][0]["text"], "Prueba sin callback")

                    sess_dual = worker.db.create_session(
                        "DualLegacy", "dual_track", str(sys_wav), mic_audio_path=str(mic_wav), system_audio_path=str(sys_wav), language="es", model="small"
                    )
                    worker._process_job(
                        pipeline.TranscriptionJob(
                            sess_dual["id"],
                            str(sys_wav),
                            "dual_track",
                            mic_audio_path=str(mic_wav),
                            system_audio_path=str(sys_wav),
                            local_speaker_name="Salva",
                            diarization_provider="pyannote",
                        )
                    )
                    detail_dual = worker.db.get_session_detail(sess_dual["id"])
                    assert detail_dual is not None
                    self.assertEqual(detail_dual["status"], "done")
                    self.assertIsNone(detail_dual["warning_message"])
            finally:
                worker.stop()
                worker.db._conn.close()


class BackendApiProviderTests(unittest.TestCase):
    _saved_shims: dict[str, object] = {}
    _prev_modules: dict[str, object] = {}
    _tmp_home: tempfile.TemporaryDirectory[str] | None = None
    _home_patch: mock._patch[dict[str, str]] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_home = tempfile.TemporaryDirectory()
        cls._home_patch = mock.patch.dict(os.environ, {"HOME": cls._tmp_home.name}, clear=False)
        cls._home_patch.start()
        cls._saved_shims = install_missing_shims(["pydantic", "fastapi", "watchdog"])
        for mod_name in ("config", "app"):
            if mod_name in sys.modules:
                cls._prev_modules[mod_name] = sys.modules.pop(mod_name)
        import config  # noqa: E402
        with mock.patch.object(db_mod, "_default_db_file", return_value=Path(cls._tmp_home.name) / "transcripts.db"):
            import app  # noqa: E402
        cls.config = config
        cls.app_mod = app

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "app_mod"):
            cls.app_mod.worker.stop()
            cls.app_mod.db._conn.close()
        for mod_name in ("app", "config"):
            sys.modules.pop(mod_name, None)
            if mod_name in cls._prev_modules:
                sys.modules[mod_name] = cls._prev_modules[mod_name]  # type: ignore[assignment]
        restore_shims(cls._saved_shims)
        if cls._home_patch is not None:
            cls._home_patch.stop()
        if cls._tmp_home is not None:
            cls._tmp_home.cleanup()

    def test_create_fastapi_app_disables_native_telemetry_when_supported(self) -> None:
        captured: dict[str, object] = {}

        class _ModernFastAPI:
            def __init__(self, *, title: str = "", lifespan: object = None, telemetry: object = None) -> None:
                captured["title"] = title
                captured["lifespan"] = lifespan
                captured["telemetry"] = telemetry

        class _LegacyFastAPI:
            def __init__(self, *, title: str = "", lifespan: object = None) -> None:
                captured["legacy_title"] = title
                captured["legacy_lifespan"] = lifespan

        self.app_mod._create_fastapi_app(_ModernFastAPI)
        tel = captured["telemetry"]
        self.assertIsInstance(tel, dict)
        assert isinstance(tel, dict)
        self.assertIs(tel["tracing"], False)
        self.assertIs(tel["metrics"], False)
        self.assertIs(tel["logs"], False)
        self.assertIs(tel["operation_spans"], False)
        self.assertIs(tel["auto_configure"], False)
        self.assertTrue(callable(tel["exclude"]))
        self.assertTrue(tel["exclude"]({"type": "http", "path": "/health"}))

        self.app_mod._create_fastapi_app(_LegacyFastAPI)
        self.assertEqual(captured["legacy_title"], "Meet Transcript WhisperX Backend")

    def test_health_and_providers_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg_dir = tmp / "cfg"
            data_dir = tmp / "data"
            cfg_dir.mkdir()
            data_dir.mkdir()
            with mock.patch.object(self.config, "CONFIG_DIR", cfg_dir), mock.patch.object(
                self.config, "DATA_DIR", data_dir
            ), mock.patch.object(
                self.config, "SETTINGS_FILE", cfg_dir / "settings.json"
            ), mock.patch.object(
                self.config, "MODELS_DIR", data_dir / "models"
            ), mock.patch.dict(
                os.environ, {"HF_TOKEN": "", "HUGGINGFACE_HUB_TOKEN": ""}, clear=False
            ), mock.patch.object(
                Path, "home", return_value=tmp
            ), mock.patch.object(
                self.app_mod, "is_sherpa_package_installed", return_value=True
            ), mock.patch.object(
                self.app_mod, "is_sherpa_models_ready", return_value=False
            ), mock.patch.object(
                self.app_mod.gpu_monitor, "snapshot", return_value={"available": False}
            ):
                health = call_fastapi_route(self.app_mod.health)
                self.assertTrue(health["ok"])
                self.assertEqual(health["service"], "meet-transcript")
                self.assertEqual(health["stt_provider"], "whisperx")
                self.assertEqual(health["diarization_provider"], "sherpa_onnx")
                self.assertTrue(health["sherpa_ready"])
                self.assertFalse(health["sherpa_models_ready"])

                providers = call_fastapi_route(self.app_mod.get_providers)
                self.assertEqual(providers["stt_providers"][0]["id"], "whisperx")
                self.assertTrue(providers["stt_providers"][0]["ready"])
                diar_map = {d["id"]: d for d in providers["diarization_providers"]}
                self.assertEqual(set(diar_map.keys()), {"sherpa_onnx", "pyannote", "none"})
                self.assertTrue(diar_map["sherpa_onnx"]["package_installed"])
                self.assertFalse(diar_map["sherpa_onnx"]["models_downloaded"])
                self.assertFalse(diar_map["pyannote"]["ready"])
                self.assertTrue(diar_map["none"]["ready"])
                self.assertEqual(
                    providers["active"],
                    {
                        "stt_provider": "whisperx",
                        "diarization_provider": "sherpa_onnx",
                        "sherpa_clustering_threshold": 0.5,
                    },
                )

    def test_prepare_sherpa_onnx_endpoint_cases(self) -> None:
        with mock.patch.object(self.app_mod, "is_sherpa_package_installed", return_value=False):
            with self.assertRaises(self.app_mod.HTTPException) as ctx:
                call_fastapi_route(self.app_mod.prepare_sherpa_onnx)
            self.assertEqual(ctx.exception.status_code, 400)

        with mock.patch.object(self.app_mod, "is_sherpa_package_installed", return_value=True), mock.patch.object(
            self.app_mod, "ensure_sherpa_models", side_effect=RuntimeError("network error")
        ):
            with self.assertRaises(self.app_mod.HTTPException) as ctx502:
                call_fastapi_route(self.app_mod.prepare_sherpa_onnx)
            self.assertEqual(ctx502.exception.status_code, 502)

        seg_path = Path("/m/seg.onnx")
        emb_path = Path("/m/emb.onnx")
        with mock.patch.object(self.app_mod, "is_sherpa_package_installed", return_value=True), mock.patch.object(
            self.app_mod, "is_sherpa_models_ready", return_value=True
        ), mock.patch.object(
            self.app_mod, "ensure_sherpa_models", return_value=(seg_path, emb_path)
        ):
            res = call_fastapi_route(self.app_mod.prepare_sherpa_onnx)
            self.assertEqual(
                res,
                {
                    "ok": True,
                    "sherpa_ready": True,
                    "sherpa_models_ready": True,
                    "segmentation_model": str(seg_path),
                    "embedding_model": str(emb_path),
                },
            )

    def test_jobs_watched_file_and_put_settings_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg_dir = tmp / "cfg"
            data_dir = tmp / "data"
            cfg_dir.mkdir()
            data_dir.mkdir()
            audio = tmp / "meeting.wav"
            audio.write_bytes(b"RIFF")

            test_db = db_mod.TranscriptDB(db_path=data_dir / "transcripts.db")
            enqueued: list[pipeline.TranscriptionJob] = []

            with mock.patch.object(self.config, "CONFIG_DIR", cfg_dir), mock.patch.object(
                self.config, "DATA_DIR", data_dir
            ), mock.patch.object(
                self.config, "SETTINGS_FILE", cfg_dir / "settings.json"
            ), mock.patch.object(
                self.app_mod, "db", test_db
            ), mock.patch.object(
                self.app_mod.worker, "enqueue", side_effect=enqueued.append
            ), mock.patch.object(
                self.app_mod.gpu_monitor, "snapshot", return_value={"recommended": {"model": "small"}}
            ), mock.patch.object(
                Path, "home", return_value=tmp
            ):
                # Legacy user with hf_token switches freely via PUT /settings
                self.config.save_settings(
                    self.config.AppSettings(
                        hf_token="hf_secret",
                        diarization_provider="pyannote",
                        input_dir=str(tmp / "in"),
                        processed_dir=str(tmp / "proc"),
                        output_dir=str(tmp / "out"),
                        recordings_dir=str(tmp / "rec"),
                    )
                )

                payload = self.app_mod.SettingsUpdateRequest(
                    diarization_provider="sherpa_onnx",
                    sherpa_clustering_threshold=0.7,
                    hf_token="",
                    clear_hf_token=False,
                    input_dir=str(tmp / "in"),
                    processed_dir=str(tmp / "proc"),
                    output_dir=str(tmp / "out"),
                    recordings_dir=str(tmp / "rec"),
                )
                updated = call_fastapi_route(self.app_mod.update_settings, payload)
                self.assertEqual(updated["diarization_provider"], "sherpa_onnx")
                self.assertAlmostEqual(updated["sherpa_clustering_threshold"], 0.7)
                self.assertTrue(updated["hf_token_configured"])

                # POST /jobs uses settings defaults when omitted
                req_default = self.app_mod.TranscribeRequest(title="Reunión", audio_path=str(audio))
                call_fastapi_route(self.app_mod.create_transcription_job, req_default)
                self.assertEqual(enqueued[-1].stt_provider, "whisperx")
                self.assertEqual(enqueued[-1].diarization_provider, "sherpa_onnx")
                self.assertTrue(enqueued[-1].diarize)

                # POST /jobs with explicit diarization_provider="none" sets diarize=False
                req_none = self.app_mod.TranscribeRequest(
                    title="Sin diar",
                    audio_path=str(audio),
                    diarize=True,
                    diarization_provider="none",
                )
                call_fastapi_route(self.app_mod.create_transcription_job, req_none)
                self.assertEqual(enqueued[-1].diarization_provider, "none")
                self.assertFalse(enqueued[-1].diarize)

                # _enqueue_watched_file respects settings.diarization_provider == "none"
                payload_none = self.app_mod.SettingsUpdateRequest(
                    diarization_provider="none",
                    hf_token="",
                    clear_hf_token=False,
                    input_dir=str(tmp / "in"),
                    processed_dir=str(tmp / "proc"),
                    output_dir=str(tmp / "out"),
                    recordings_dir=str(tmp / "rec"),
                )
                call_fastapi_route(self.app_mod.update_settings, payload_none)
                self.app_mod._enqueue_watched_file(audio)
                self.assertEqual(enqueued[-1].diarization_provider, "none")
                self.assertFalse(enqueued[-1].diarize)
            test_db._conn.close()


if __name__ == "__main__":
    unittest.main()
