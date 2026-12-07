from __future__ import annotations

import bz2
import io
import json
import os
import sys
import tarfile
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for p in (str(BACKEND_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shim_helpers import install_missing_shims, restore_shims  # noqa: E402


class _FakeUrlResponse:
    def __init__(self, data: bytes, chunk_size: int = 1024) -> None:
        self._buf = io.BytesIO(data)
        self._chunk_size = chunk_size
        self.headers = {"Content-Length": str(len(data))}

    def read(self, size: int = -1) -> bytes:
        n = self._chunk_size if size < 0 else min(size, self._chunk_size)
        return self._buf.read(n)

    def __enter__(self) -> "_FakeUrlResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        self._buf.close()


def _build_tar_bz2(entries: list[tuple[str, bytes, bytes]]) -> bytes:
    """entries: list of (name, content_bytes, tar_type) where tar_type is REGTYPE/DIRTYPE/SYMTYPE/LNKTYPE."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        for name, data, ttype in entries:
            info = tarfile.TarInfo(name=name)
            info.type = ttype
            if ttype == tarfile.DIRTYPE:
                info.size = 0
                tf.addfile(info)
            elif ttype in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = data.decode("utf-8")
                info.size = 0
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class ConfigAndRequirementsTests(unittest.TestCase):
    _saved_shims: dict[str, object] = {}
    _had_config: bool = False

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_shims = install_missing_shims(["pydantic"])
        cls._had_config = "config" in sys.modules
        if cls._had_config:
            cls._prev_config = sys.modules.pop("config")
        import config  # noqa: E402
        cls.config = config

    @classmethod
    def tearDownClass(cls) -> None:
        sys.modules.pop("config", None)
        if cls._had_config:
            sys.modules["config"] = cls._prev_config  # type: ignore[attr-defined]
        restore_shims(cls._saved_shims)

    def _with_temp_config_paths(self, tmp: Path):
        cfg_dir = tmp / "cfg"
        data_dir = tmp / "data"
        home_dir = tmp / "home"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        home_dir.mkdir(parents=True, exist_ok=True)
        return (
            mock.patch.object(self.config, "CONFIG_DIR", cfg_dir),
            mock.patch.object(self.config, "DATA_DIR", data_dir),
            mock.patch.object(self.config, "SETTINGS_FILE", cfg_dir / "settings.json"),
            mock.patch.object(self.config, "DB_FILE", data_dir / "transcripts.db"),
            mock.patch.object(self.config, "MODELS_DIR", data_dir / "models"),
            mock.patch.object(Path, "home", return_value=home_dir),
        )

    def test_requirements_txt_includes_sherpa_onnx(self) -> None:
        req_text = (BACKEND_DIR / "requirements.txt").read_text(encoding="utf-8")
        lines = [line.strip() for line in req_text.splitlines() if line.strip()]
        self.assertIn("sherpa-onnx>=1.10.30", lines)
        sherpa_idx = lines.index("sherpa-onnx>=1.10.30")
        comment_indices = [i for i, l in enumerate(lines) if l.startswith("#")]
        self.assertTrue(all(sherpa_idx < ci for ci in comment_indices))

    def test_requirements_txt_avoids_fastapi_otel_146_incompatibility(self) -> None:
        req_text = (BACKEND_DIR / "requirements.txt").read_text(encoding="utf-8")
        lines = [line.strip() for line in req_text.splitlines() if line.strip() and not line.strip().startswith("#")]
        self.assertIn('fastapi>=0.165.2; python_version >= "3.11"', lines)
        self.assertIn('fastapi>=0.115.0,<0.142.0; python_version < "3.11"', lines)

    def test_models_dir_constant_and_clean_install_defaults(self) -> None:
        self.assertEqual(self.config.MODELS_DIR, self.config.DATA_DIR / "models")
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            patches = self._with_temp_config_paths(tmp)
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], mock.patch.dict(
                os.environ, {"HF_TOKEN": "", "HUGGINGFACE_HUB_TOKEN": ""}, clear=False
            ):
                settings = self.config.load_settings()
                self.assertEqual(settings.stt_provider, "whisperx")
                self.assertEqual(settings.diarization_provider, "sherpa_onnx")
                self.assertAlmostEqual(settings.sherpa_clustering_threshold, 0.5)
                self.assertTrue((tmp / "cfg" / "settings.json").is_file())

    def test_decision4_migration_from_settings_hf_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            patches = self._with_temp_config_paths(tmp)
            (tmp / "cfg" / "settings.json").write_text(
                json.dumps({"hf_token": "hf_legacy_token", "language": "es"}),
                encoding="utf-8",
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], mock.patch.dict(
                os.environ, {"HF_TOKEN": "", "HUGGINGFACE_HUB_TOKEN": ""}, clear=False
            ):
                settings = self.config.load_settings()
                self.assertEqual(settings.diarization_provider, "pyannote")
                self.assertEqual(settings.hf_token, "hf_legacy_token")

    def test_decision4_migration_from_env_and_hf_cache_and_null_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            patches = self._with_temp_config_paths(tmp)
            (tmp / "cfg" / "settings.json").write_text(
                json.dumps({"diarization_provider": None, "language": "en"}),
                encoding="utf-8",
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_from_env", "HUGGINGFACE_HUB_TOKEN": ""}, clear=False):
                    s_env = self.config.load_settings()
                    self.assertEqual(s_env.diarization_provider, "pyannote")

                with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGINGFACE_HUB_TOKEN": "hf_hub_env"}, clear=False):
                    s_hub = self.config.load_settings()
                    self.assertEqual(s_hub.diarization_provider, "pyannote")

                cache_file = tmp / "home" / ".cache" / "huggingface" / "token"
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text("hf_cached_tok\n", encoding="utf-8")
                with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGINGFACE_HUB_TOKEN": ""}, clear=False):
                    s_cache = self.config.load_settings()
                    self.assertEqual(s_cache.diarization_provider, "pyannote")

    def test_decision4_explicit_provider_preserved_even_with_hf_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            patches = self._with_temp_config_paths(tmp)
            for chosen in ("sherpa_onnx", "none"):
                (tmp / "cfg" / "settings.json").write_text(
                    json.dumps({"hf_token": "hf_abc123", "diarization_provider": chosen}),
                    encoding="utf-8",
                )
                with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                    settings = self.config.load_settings()
                    self.assertEqual(settings.diarization_provider, chosen)

    def test_corrupt_json_falls_back_to_sherpa_onnx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            patches = self._with_temp_config_paths(tmp)
            (tmp / "cfg" / "settings.json").write_text("{corrupt json", encoding="utf-8")
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                settings = self.config.load_settings()
                self.assertEqual(settings.diarization_provider, "sherpa_onnx")
                persisted = json.loads((tmp / "cfg" / "settings.json").read_text(encoding="utf-8"))
                self.assertEqual(persisted["diarization_provider"], "sherpa_onnx")

    def test_threshold_bounds_and_save_roundtrip(self) -> None:
        for valid in (0.1, 0.5, 1.5):
            s = self.config.AppSettings(sherpa_clustering_threshold=valid)
            self.assertAlmostEqual(s.sherpa_clustering_threshold, valid)

        for invalid in (0.09, 1.51):
            with self.assertRaises(Exception):
                self.config.AppSettings(sherpa_clustering_threshold=invalid)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            patches = self._with_temp_config_paths(tmp)
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
                saved = self.config.save_settings(
                    self.config.AppSettings(
                        stt_provider="whisperx",
                        diarization_provider="none",
                        sherpa_clustering_threshold=0.85,
                    )
                )
                self.assertEqual(saved.diarization_provider, "none")
                reloaded = self.config.load_settings()
                self.assertEqual(reloaded.stt_provider, "whisperx")
                self.assertEqual(reloaded.diarization_provider, "none")
                self.assertAlmostEqual(reloaded.sherpa_clustering_threshold, 0.85)


class SherpaDiarizerTests(unittest.TestCase):
    _saved_shims: dict[str, object] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_shims = install_missing_shims(["pandas"])
        import sherpa_diarizer  # noqa: E402
        cls.sd = sherpa_diarizer

    @classmethod
    def tearDownClass(cls) -> None:
        restore_shims(cls._saved_shims)

    def test_upstream_urls_and_stdlib_import(self) -> None:
        self.assertIn("speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2", self.sd.SEGMENTATION_MODEL_URL)
        self.assertIn("speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", self.sd.EMBEDDING_MODEL_URL)

    def test_is_sherpa_package_installed(self) -> None:
        with mock.patch.dict(sys.modules, {"sherpa_onnx": types.ModuleType("sherpa_onnx")}):
            self.assertTrue(self.sd.is_sherpa_package_installed())
        with mock.patch.dict(sys.modules, {"sherpa_onnx": None}):
            self.assertFalse(self.sd.is_sherpa_package_installed())
        saved = sys.modules.pop("sherpa_onnx", None)
        try:
            with mock.patch("importlib.util.find_spec", return_value=None):
                self.assertFalse(self.sd.is_sherpa_package_installed())
        finally:
            if saved is not None:
                sys.modules["sherpa_onnx"] = saved

    def test_is_sherpa_models_ready_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            models_dir = Path(tmp_str) / "sherpa-onnx"
            seg_path, emb_path = self.sd.get_sherpa_model_paths(models_dir)
            self.assertFalse(self.sd.is_sherpa_models_ready(models_dir))

            seg_path.parent.mkdir(parents=True, exist_ok=True)
            seg_path.write_bytes(b"seg-bytes")
            self.assertFalse(self.sd.is_sherpa_models_ready(models_dir))

            emb_path.write_bytes(b"")  # 0-byte file
            self.assertFalse(self.sd.is_sherpa_models_ready(models_dir))

            emb_path.write_bytes(b"emb-bytes")
            self.assertTrue(self.sd.is_sherpa_models_ready(models_dir))

    def test_ensure_sherpa_models_atomic_download_and_lock(self) -> None:
        tar_bytes = _build_tar_bz2(
            [
                (self.sd.SEGMENTATION_DIR_NAME, b"", tarfile.DIRTYPE),
                (f"{self.sd.SEGMENTATION_DIR_NAME}/{self.sd.SEGMENTATION_MODEL_FILENAME}", b"ONNX_SEG_DATA" * 100, tarfile.REGTYPE),
            ]
        )
        emb_bytes = b"ONNX_EMB_DATA" * 100

        with tempfile.TemporaryDirectory() as tmp_str:
            models_dir = Path(tmp_str) / "sherpa-onnx"
            calls: list[str] = []
            call_lock = threading.Lock()

            def _fake_urlopen(req, timeout=60):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                with call_lock:
                    calls.append(url)
                if url == self.sd.SEGMENTATION_MODEL_URL:
                    return _FakeUrlResponse(tar_bytes, chunk_size=128)
                if url == self.sd.EMBEDDING_MODEL_URL:
                    return _FakeUrlResponse(emb_bytes, chunk_size=128)
                raise AssertionError(f"Unexpected URL: {url}")

            progress_events: list[float] = []
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                results: list[tuple[Path, Path]] = []
                threads = [
                    threading.Thread(
                        target=lambda: results.append(
                            self.sd.ensure_sherpa_models(progress_cb=progress_events.append, models_dir=models_dir)
                        )
                    )
                    for _ in range(3)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

            self.assertEqual(len(results), 3)
            self.assertEqual(len(calls), 2)
            self.assertTrue(self.sd.is_sherpa_models_ready(models_dir))
            leftovers = list(models_dir.rglob("*.part")) + list(models_dir.rglob("*.tar.bz2"))
            self.assertEqual(leftovers, [])
            self.assertTrue(progress_events)
            self.assertEqual(progress_events[-1], 1.0)

            # Subsequent call skips downloads
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Should not download")):
                self.sd.ensure_sherpa_models(models_dir=models_dir)

    def test_download_error_cleans_part_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            dest = Path(tmp_str) / "model.onnx"

            class _FailingResp:
                headers = {"Content-Length": "100"}

                def __init__(self) -> None:
                    self._count = 0

                def read(self, _n: int = -1) -> bytes:
                    self._count += 1
                    if self._count == 1:
                        return b"partial"
                    raise ConnectionResetError("network dropped")

                def __enter__(self) -> "_FailingResp":
                    return self

                def __exit__(self, *_a: object) -> None:
                    pass

            with mock.patch("urllib.request.urlopen", return_value=_FailingResp()):
                with self.assertRaises(ConnectionResetError):
                    self.sd._download_file("https://example.com/m.onnx", dest)

            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_safe_extract_tar_bz2_rejects_traversal_absolute_and_links(self) -> None:
        bad_archives = [
            _build_tar_bz2([("../escape.txt", b"x", tarfile.REGTYPE)]),
            _build_tar_bz2([("good.txt", b"ok", tarfile.REGTYPE), ("sub/../../escape.txt", b"x", tarfile.REGTYPE)]),
            _build_tar_bz2([("/etc/passwd", b"x", tarfile.REGTYPE)]),
            _build_tar_bz2([("C:evil.txt", b"x", tarfile.REGTYPE)]),
            _build_tar_bz2([("link_sym", b"/etc/passwd", tarfile.SYMTYPE)]),
            _build_tar_bz2([("link_hard", b"other", tarfile.LNKTYPE)]),
        ]
        for idx, raw in enumerate(bad_archives):
            with tempfile.TemporaryDirectory() as tmp_str:
                tmp = Path(tmp_str)
                arc = tmp / f"bad_{idx}.tar.bz2"
                target = tmp / "out"
                arc.write_bytes(raw)
                with self.assertRaises(ValueError, msg=f"Archive #{idx} should have been rejected"):
                    self.sd._safe_extract_tar_bz2(arc, target)
                # Two-pass check: good.txt in archive #1 must NOT be extracted either!
                self.assertFalse((target / "good.txt").exists())

    def _make_fake_sherpa_onnx(self, segments_out: list[tuple[float, float, int]], *, sample_rate: int = 16000, cancel_on_chunk: int | None = None):
        fake = types.ModuleType("sherpa_onnx")
        captured: dict[str, object] = {}

        class _PyannoteCfg:
            def __init__(self, **kw: object) -> None:
                captured["pyannote_cfg"] = kw

        class _SegCfg:
            def __init__(self, **kw: object) -> None:
                captured["seg_cfg"] = kw

        class _EmbCfg:
            def __init__(self, **kw: object) -> None:
                captured["emb_cfg"] = kw

        class _ClusterCfg:
            def __init__(self, **kw: object) -> None:
                captured["cluster_cfg"] = kw

        class _DiarCfg:
            def __init__(self, **kw: object) -> None:
                captured["diar_cfg"] = kw

        class _Result:
            def sort_by_start_time(self):
                return [types.SimpleNamespace(start=s, end=e, speaker=spk) for s, e, spk in segments_out]

        class _Diarizer:
            def __init__(self, cfg: object) -> None:
                self.cfg = cfg
                self.sample_rate = sample_rate

            def process(self, audio: object, callback=None):
                captured["audio_processed"] = audio
                if callback is not None:
                    ret1 = callback(1, 2)
                    captured["cb_ret_1"] = ret1
                    if cancel_on_chunk == 2:
                        callback(2, 2)
                    else:
                        ret2 = callback(2, 2)
                        captured["cb_ret_2"] = ret2
                return _Result()

        fake.OfflineSpeakerSegmentationPyannoteModelConfig = _PyannoteCfg  # type: ignore[attr-defined]
        fake.OfflineSpeakerSegmentationModelConfig = _SegCfg  # type: ignore[attr-defined]
        fake.SpeakerEmbeddingExtractorConfig = _EmbCfg  # type: ignore[attr-defined]
        fake.FastClusteringConfig = _ClusterCfg  # type: ignore[attr-defined]
        fake.OfflineSpeakerDiarizationConfig = _DiarCfg  # type: ignore[attr-defined]
        fake.OfflineSpeakerDiarization = _Diarizer  # type: ignore[attr-defined]
        return fake, captured

    def _prepare_dummy_models(self, models_dir: Path) -> None:
        seg_path, emb_path = self.sd.get_sherpa_model_paths(models_dir)
        seg_path.parent.mkdir(parents=True, exist_ok=True)
        seg_path.write_bytes(b"seg")
        emb_path.write_bytes(b"emb")

    def test_run_sherpa_diarization_decision3_clustering_and_dataframe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            models_dir = Path(tmp_str) / "sherpa-onnx"
            self._prepare_dummy_models(models_dir)

            # Case A: min == max > 0 -> fixed num_clusters
            fake_a, cap_a = self._make_fake_sherpa_onnx([(3.0, 4.0, 1), (0.5, 2.0, 0)])
            prog_vals: list[float] = []
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_a}):
                df = self.sd.run_sherpa_diarization(
                    [0.0] * 1600,
                    min_speakers=2,
                    max_speakers=2,
                    threshold=0.72,
                    num_threads=4,
                    progress_callback=prog_vals.append,
                    models_dir=models_dir,
                )
            self.assertEqual(cap_a["cluster_cfg"], {"num_clusters": 2, "threshold": 0.72})
            self.assertEqual(cap_a["seg_cfg"]["num_threads"], 4)
            self.assertEqual(cap_a["seg_cfg"]["provider"], "cpu")
            self.assertEqual(cap_a["emb_cfg"]["num_threads"], 4)
            self.assertEqual(cap_a["emb_cfg"]["provider"], "cpu")
            self.assertEqual(cap_a["cb_ret_1"], 0)
            self.assertEqual(prog_vals, [0.5, 1.0])

            rows = df.to_dict("records")
            self.assertEqual(
                rows,
                [
                    {"start": 0.5, "end": 2.0, "speaker": "SPEAKER_00"},
                    {"start": 3.0, "end": 4.0, "speaker": "SPEAKER_01"},
                ],
            )

            # Case B: auto clustering when min != max or None
            fake_b, cap_b = self._make_fake_sherpa_onnx([])
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_b}):
                df_empty = self.sd.run_sherpa_diarization(
                    [0.0] * 1600,
                    min_speakers=1,
                    max_speakers=4,
                    threshold=0.45,
                    models_dir=models_dir,
                )
            self.assertEqual(cap_b["cluster_cfg"], {"num_clusters": -1, "threshold": 0.45})
            self.assertEqual(len(df_empty), 0)
            self.assertEqual(list(df_empty.columns), ["start", "end", "speaker"])

    def test_run_sherpa_diarization_empty_audio_sample_rate_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            models_dir = Path(tmp_str) / "sherpa-onnx"
            self._prepare_dummy_models(models_dir)

            fake_ok, _ = self._make_fake_sherpa_onnx([(0.0, 1.0, 0)], sample_rate=16000)
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_ok}):
                empty_df = self.sd.run_sherpa_diarization([], models_dir=models_dir)
                self.assertEqual(len(empty_df), 0)
                self.assertEqual(list(empty_df.columns), ["start", "end", "speaker"])

                with self.assertRaises(ValueError):
                    self.sd.run_sherpa_diarization([0.1, 0.2], sample_rate=8000, models_dir=models_dir)

            class _LocalCancel(Exception):
                pass

            calls = 0

            def _cancel_on_second() -> None:
                nonlocal calls
                calls += 1
                if calls >= 4:
                    raise _LocalCancel("cancelled")

            fake_c, _ = self._make_fake_sherpa_onnx([(0.0, 1.0, 0)], cancel_on_chunk=2)
            with mock.patch.dict(sys.modules, {"sherpa_onnx": fake_c}):
                with self.assertRaises(_LocalCancel):
                    self.sd.run_sherpa_diarization(
                        [0.1] * 100,
                        cancel_check=_cancel_on_second,
                        models_dir=models_dir,
                    )


if __name__ == "__main__":
    unittest.main()
