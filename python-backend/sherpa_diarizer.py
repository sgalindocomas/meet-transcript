from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tarfile
import threading
import urllib.request
import wave
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Optional

try:
    from config import MODELS_DIR
except ImportError:
    MODELS_DIR = Path.home() / ".local" / "share" / "meet-transcript" / "models"

SHERPA_MODELS_DIR = MODELS_DIR / "sherpa-onnx"
SEGMENTATION_DIR_NAME = "sherpa-onnx-pyannote-segmentation-3-0"
SEGMENTATION_MODEL_FILENAME = "model.onnx"
EMBEDDING_MODEL_FILENAME = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"

SEGMENTATION_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
# Note: upstream release tag uses the exact spelling 'speaker-recongition-models'.
EMBEDDING_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
)

_DOWNLOAD_LOCK = threading.Lock()
_CHUNK_SIZE = 65536


def get_sherpa_model_paths(models_dir: Optional[Path] = None) -> tuple[Path, Path]:
    base_dir = Path(models_dir) if models_dir is not None else SHERPA_MODELS_DIR
    seg_path = base_dir / SEGMENTATION_DIR_NAME / SEGMENTATION_MODEL_FILENAME
    emb_path = base_dir / EMBEDDING_MODEL_FILENAME
    return seg_path, emb_path


def is_sherpa_package_installed() -> bool:
    if "sherpa_onnx" in sys.modules:
        return sys.modules["sherpa_onnx"] is not None
    try:
        return importlib.util.find_spec("sherpa_onnx") is not None
    except (ImportError, ValueError):
        return False


def is_sherpa_models_ready(models_dir: Optional[Path] = None) -> bool:
    seg_path, emb_path = get_sherpa_model_paths(models_dir)
    try:
        return (
            seg_path.is_file()
            and seg_path.stat().st_size > 0
            and emb_path.is_file()
            and emb_path.stat().st_size > 0
        )
    except OSError:
        return False


def _download_file(
    url: str,
    dest_path: Path,
    progress_cb: Optional[Callable[[float], None]] = None,
    timeout: int = 60,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    bytes_written = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "meet-transcript/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total_header = None
            if hasattr(resp, "headers") and resp.headers is not None:
                total_header = resp.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and str(total_header).isdigit() else 0

            with open(part_path, "wb") as out_f:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    bytes_written += len(chunk)
                    if progress_cb is not None and total_bytes > 0:
                        progress_cb(min(1.0, float(bytes_written) / float(total_bytes)))

        if bytes_written <= 0:
            raise RuntimeError(f"Descarga vacía desde {url}")

        os.replace(part_path, dest_path)
        if progress_cb is not None:
            progress_cb(1.0)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def _validate_tar_member_path(raw_name: str, resolved_root: Path) -> Path:
    if not raw_name or raw_name.startswith(("/", "\\")):
        raise ValueError(f"Ruta absoluta no permitida en archivo tar: {raw_name!r}")

    win_path = PureWindowsPath(raw_name)
    if win_path.drive or (len(raw_name) >= 2 and raw_name[1] == ":"):
        raise ValueError(f"Ruta con unidad de Windows no permitida en archivo tar: {raw_name!r}")

    norm_parts = raw_name.replace("\\", "/").split("/")
    if ".." in norm_parts:
        raise ValueError(f"Path traversal ('..') no permitido en archivo tar: {raw_name!r}")

    rel_parts = [part for part in norm_parts if part and part != "."]
    dest = (resolved_root / Path(*rel_parts)).resolve() if rel_parts else resolved_root
    if dest != resolved_root and not dest.is_relative_to(resolved_root):
        raise ValueError(f"La entrada tar escapa del directorio destino: {raw_name!r}")
    return dest


def _safe_extract_tar_bz2(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()

    with tarfile.open(archive_path, mode="r:bz2") as tf:
        members = tf.getmembers()
        validated: list[tuple[tarfile.TarInfo, Path]] = []

        # Pass 1: validate every member before writing anything to disk.
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(f"Enlaces simbólicos/duros no permitidos en archivo tar: {member.name!r}")
            if not (member.isreg() or member.isdir()):
                raise ValueError(f"Tipo de archivo no permitido en archivo tar: {member.name!r}")

            dest = _validate_tar_member_path(member.name, resolved_root)
            if member.isreg() and dest == resolved_root:
                raise ValueError(f"Archivo regular no puede sobrescribir la raíz destino: {member.name!r}")
            validated.append((member, dest))

        # Pass 2: extract validated directories and regular files.
        for member, dest in validated:
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"No se pudo leer el contenido de {member.name!r}")
                with src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def ensure_sherpa_models(
    progress_cb: Optional[Callable[[float], None]] = None,
    models_dir: Optional[Path] = None,
) -> tuple[Path, Path]:
    if is_sherpa_models_ready(models_dir):
        if progress_cb is not None:
            progress_cb(1.0)
        return get_sherpa_model_paths(models_dir)

    with _DOWNLOAD_LOCK:
        if is_sherpa_models_ready(models_dir):
            if progress_cb is not None:
                progress_cb(1.0)
            return get_sherpa_model_paths(models_dir)

        seg_path, emb_path = get_sherpa_model_paths(models_dir)
        base_dir = emb_path.parent
        base_dir.mkdir(parents=True, exist_ok=True)

        need_seg = not (seg_path.is_file() and seg_path.stat().st_size > 0)
        need_emb = not (emb_path.is_file() and emb_path.stat().st_size > 0)

        if need_seg:
            archive_path = base_dir / f"{SEGMENTATION_DIR_NAME}.tar.bz2"

            def _seg_progress(p: float) -> None:
                if progress_cb is not None:
                    progress_cb(p * 0.5 if need_emb else p)

            try:
                _download_file(SEGMENTATION_MODEL_URL, archive_path, progress_cb=_seg_progress)
                _safe_extract_tar_bz2(archive_path, base_dir)
            finally:
                archive_path.unlink(missing_ok=True)

            if not (seg_path.is_file() and seg_path.stat().st_size > 0):
                raise RuntimeError(
                    f"El archivo extraído no contiene el modelo esperado: {seg_path}"
                )

        if need_emb:
            def _emb_progress(p: float) -> None:
                if progress_cb is not None:
                    progress_cb((0.5 + p * 0.5) if need_seg else p)

            _download_file(EMBEDDING_MODEL_URL, emb_path, progress_cb=_emb_progress)
            if not (emb_path.is_file() and emb_path.stat().st_size > 0):
                raise RuntimeError(
                    f"El modelo de embeddings no es válido tras descargarse: {emb_path}"
                )

        if progress_cb is not None:
            progress_cb(1.0)
        return seg_path, emb_path


def _load_wav_mono_float32(path: Path, np_mod: Any) -> tuple[Any, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if not frames:
        return (np_mod.zeros(0, dtype=np_mod.float32) if np_mod is not None else []), sr
    if sampwidth == 2 and np_mod is not None:
        samples = np_mod.frombuffer(frames, dtype=np_mod.int16).astype(np_mod.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np_mod.float32)
        return samples, sr
    raise ValueError(f"Formato WAV no soportado sin numpy/whisperx (sampwidth={sampwidth})")


def run_sherpa_diarization(
    audio: Any,
    *,
    sample_rate: int = 16000,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    threshold: float = 0.5,
    num_threads: Optional[int] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    models_dir: Optional[Path] = None,
) -> "pd.DataFrame":
    import pandas as pd
    import sherpa_onnx

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    empty_df = pd.DataFrame(columns=["start", "end", "speaker"])
    if audio is None:
        return empty_df

    audio_input: Any
    if isinstance(audio, (str, Path)):
        audio_input, loaded_sr = _load_wav_mono_float32(Path(audio), np)
        sample_rate = loaded_sr
    elif np is not None:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2:
            axis = 1 if arr.shape[1] <= arr.shape[0] else 0
            arr = arr.mean(axis=axis).astype(np.float32)
        elif arr.ndim > 2:
            arr = arr.reshape(-1).astype(np.float32)
        if arr.size == 0:
            return empty_df
        audio_input = np.ascontiguousarray(arr, dtype=np.float32)
    else:
        if len(audio) == 0:
            return empty_df
        audio_input = audio

    if cancel_check is not None:
        cancel_check()

    seg_path, emb_path = ensure_sherpa_models(models_dir=models_dir)

    if cancel_check is not None:
        cancel_check()

    threads = (
        int(num_threads)
        if num_threads is not None and int(num_threads) > 0
        else min(8, max(2, os.cpu_count() or 2))
    )

    if (
        min_speakers is not None
        and max_speakers is not None
        and min_speakers == max_speakers
        and min_speakers > 0
    ):
        num_clusters = int(min_speakers)
    else:
        num_clusters = -1

    seg_config = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
            model=str(seg_path),
        ),
        num_threads=threads,
        debug=False,
        provider="cpu",
    )
    emb_config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(emb_path),
        num_threads=threads,
        debug=False,
        provider="cpu",
    )
    clustering_config = sherpa_onnx.FastClusteringConfig(
        num_clusters=num_clusters,
        threshold=float(threshold),
    )
    diar_config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=seg_config,
        embedding=emb_config,
        clustering=clustering_config,
        min_duration_on=0.3,
        min_duration_off=0.5,
    )

    diarizer = sherpa_onnx.OfflineSpeakerDiarization(diar_config)
    expected_sr = getattr(diarizer, "sample_rate", sample_rate)
    if expected_sr != sample_rate:
        raise ValueError(
            f"Frecuencia de muestreo incompatible para Sherpa-ONNX: esperaba {expected_sr} Hz, recibió {sample_rate} Hz"
        )

    def _on_progress(num_processed_chunks: int, num_total_chunks: int) -> int:
        if cancel_check is not None:
            cancel_check()
        if progress_callback is not None and num_total_chunks > 0:
            pct = max(0.0, min(1.0, float(num_processed_chunks) / float(num_total_chunks)))
            progress_callback(pct)
        return 0

    result = diarizer.process(audio_input, callback=_on_progress)

    if cancel_check is not None:
        cancel_check()

    raw_segments = result.sort_by_start_time() if hasattr(result, "sort_by_start_time") else result
    rows = []
    for seg in raw_segments or []:
        rows.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "speaker": f"SPEAKER_{int(seg.speaker):02d}",
            }
        )

    if not rows:
        return pd.DataFrame(columns=["start", "end", "speaker"])

    rows.sort(key=lambda r: (r["start"], r["end"]))
    return pd.DataFrame(rows, columns=["start", "end", "speaker"])
