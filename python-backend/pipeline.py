from __future__ import annotations

import gc
import inspect
import os
import queue
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from db import TranscriptDB, merge_dual_track_segments
from exporter import export_to_directory
from hardware import (
    compute_recommended_profile,
    configure_native_runtime_paths,
    ensure_ffmpeg_in_path,
    get_cpu_counts,
    get_memory_info_mb,
    probe_torch_cuda,
)

if TYPE_CHECKING:
    from config import AppSettings


@dataclass
class TranscriptionJob:
    session_id: str
    audio_path: str
    mode: str
    mic_audio_path: Optional[str] = None
    system_audio_path: Optional[str] = None
    language: str = "es"
    model: str = "auto"
    batch_size: int = 0
    compute_type: str = "auto"
    diarize: bool = True
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    local_speaker_name: str = "Local"
    move_to_processed_dir: Optional[str] = None
    stt_provider: str = "whisperx"
    diarization_provider: str = "sherpa_onnx"


class CancelledError(Exception):
    pass


def format_diarization_warning(exc: BaseException) -> str:
    """Format a user-friendly Spanish explanation when PyAnnote / Hugging Face diarization fails."""
    raw = f"{type(exc).__name__}: {exc}".strip()
    lower = raw.lower()

    if (
        "401" in lower
        or "403" in lower
        or "gated" in lower
        or "unauthorized" in lower
        or "forbidden" in lower
        or "token" in lower
        or "'nonetype' object is not callable" in lower
        or "could not download" in lower
    ):
        return (
            "No se pudo realizar la separación de hablantes (PyAnnote / Hugging Face): "
            "el token no tiene permiso o falta aceptar las condiciones en "
            "huggingface.co/pyannote/speaker-diarization-community-1 "
            "(o huggingface.co/pyannote/speaker-diarization-3.1 y huggingface.co/pyannote/segmentation-3.0). "
            "Si creaste un token 'Fine-grained', marca la casilla 'Read access to contents of all public gated repos you can access' (o usa un token tipo 'Read'). "
            f"Se ha conservado la transcripción sin diarización. ({raw})"
        )

    if "out of memory" in lower:
        return (
            "Memoria insuficiente (VRAM/RAM) durante la separación de hablantes PyAnnote. "
            f"Se ha conservado la transcripción completa sin diarización. ({raw})"
        )

    return (
        "Falló la separación automática de hablantes (PyAnnote), por lo que se muestra la "
        f"transcripción sin diarización. Detalle: {raw}"
    )


def format_sherpa_warning(exc: BaseException) -> str:
    """Format a user-friendly Spanish explanation when local Sherpa-ONNX diarization fails."""
    raw = f"{type(exc).__name__}: {exc}".strip()
    lower = raw.lower()

    if isinstance(exc, (ImportError, ModuleNotFoundError)) or "no module named" in lower or "sherpa_onnx" in lower or "sherpa-onnx" in lower:
        return (
            "No se pudo realizar la separación de hablantes (Sherpa-ONNX): "
            "el paquete 'sherpa-onnx' no está instalado en el entorno Python. "
            "Instálalo desde Ajustes -> Proveedores de IA o desde el Asistente inicial. "
            f"Se ha conservado la transcripción sin diarización. ({raw})"
        )

    if (
        "urlopen" in lower
        or "http error" in lower
        or "urlerror" in lower
        or "connection" in lower
        or "timed out" in lower
        or "timeout" in lower
        or "ssl" in lower
        or "download" in lower
        or "temporary failure in name resolution" in lower
    ):
        return (
            "No se pudieron descargar los modelos locales de Sherpa-ONNX (~34 MB): "
            "comprueba tu conexión a Internet o pre-descárgalos desde Ajustes -> Proveedores de IA. "
            f"Se ha conservado la transcripción sin diarización. ({raw})"
        )

    if isinstance(exc, MemoryError) or "out of memory" in lower:
        return (
            "Memoria insuficiente (RAM) durante la separación de hablantes Sherpa-ONNX. "
            f"Se ha conservado la transcripción completa sin diarización. ({raw})"
        )

    if "tar" in lower or "bz2" in lower or "onnx" in lower or "model" in lower or "corrupt" in lower or "unsafe" in lower:
        return (
            "No se pudieron cargar los modelos locales de Sherpa-ONNX. "
            "Prueba a volver a descargarlos desde Ajustes -> Proveedores de IA. "
            f"Se ha conservado la transcripción sin diarización. ({raw})"
        )

    return (
        "Falló la separación automática de hablantes (Sherpa-ONNX), por lo que se muestra la "
        f"transcripción sin diarización. Detalle: {raw}"
    )


def _assign_word_speakers(diarize_df: Any, aligned_result: Dict[str, Any]) -> Dict[str, Any]:
    """Assign speaker labels from a diarization DataFrame to aligned segments and words."""
    try:
        from whisperx.diarize import assign_word_speakers

        return assign_word_speakers(diarize_df, aligned_result)
    except ImportError:
        pass

    diar_turns: List[tuple[float, float, str]] = []
    if hasattr(diarize_df, "iterrows"):
        for _, row in diarize_df.iterrows():
            diar_turns.append((float(row["start"]), float(row["end"]), str(row["speaker"])))
    else:
        for row in diarize_df or []:
            diar_turns.append((float(row["start"]), float(row["end"]), str(row["speaker"])))

    if not diar_turns:
        return aligned_result

    def _best_speaker(start: float, end: float) -> Optional[str]:
        overlaps: Dict[str, float] = {}
        for d_start, d_end, spk in diar_turns:
            ov = min(end, d_end) - max(start, d_start)
            if ov > 0.0:
                overlaps[spk] = overlaps.get(spk, 0.0) + ov
        if overlaps:
            return max(overlaps.items(), key=lambda kv: kv[1])[0]
        mid = (start + end) * 0.5
        nearest = min(
            diar_turns,
            key=lambda t: 0.0 if t[0] <= mid <= t[1] else min(abs(mid - t[0]), abs(mid - t[1])),
        )
        return nearest[2]

    for seg in aligned_result.get("segments", []):
        word_counts: Dict[str, int] = {}
        for word in seg.get("words", []) or []:
            if "start" in word and "end" in word:
                spk = _best_speaker(float(word["start"]), float(word["end"]))
                if spk:
                    word["speaker"] = spk
                    word_counts[spk] = word_counts.get(spk, 0) + 1
        if word_counts:
            seg["speaker"] = max(word_counts.items(), key=lambda kv: kv[1])[0]
        elif "start" in seg and "end" in seg:
            spk = _best_speaker(float(seg["start"]), float(seg["end"]))
            if spk:
                seg["speaker"] = spk

    return aligned_result


def _ensure_torch_load_compat() -> None:
    """Allow legacy pyannote/WhisperX checkpoints to load cleanly under PyTorch >= 2.6 weights_only default."""
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    try:
        import torch
    except Exception:
        return

    add_safe_globals = getattr(getattr(torch, "serialization", None), "add_safe_globals", None)
    if callable(add_safe_globals):
        safe_types: List[Any] = []
        for mod_name, attr_names in (
            ("omegaconf.listconfig", ("ListConfig",)),
            ("omegaconf.dictconfig", ("DictConfig",)),
            ("omegaconf.base", ("ContainerMetadata", "Metadata")),
            ("omegaconf.nodes", ("AnyNode",)),
            ("torch.torch_version", ("TorchVersion",)),
            ("pyannote.audio.core.model", ("Introspection",)),
            ("pyannote.audio.core.task", ("Specifications", "Problem", "Resolution")),
        ):
            try:
                mod = __import__(mod_name, fromlist=list(attr_names))
                for attr in attr_names:
                    obj = getattr(mod, attr, None)
                    if obj is not None:
                        safe_types.append(obj)
            except Exception:
                continue
        if safe_types:
            try:
                add_safe_globals(safe_types)
            except Exception:
                pass

    orig_load = getattr(torch, "load", None)
    if callable(orig_load) and not getattr(orig_load, "_meet_transcript_patched", False):
        def _compat_torch_load(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("weights_only") is None:
                kwargs["weights_only"] = False
            try:
                return orig_load(*args, **kwargs)
            except Exception as exc:
                msg = str(exc).lower()
                if kwargs.get("weights_only") is True and (
                    "weights only load failed" in msg or "weightsunpickler" in msg
                ):
                    retry_kwargs = dict(kwargs)
                    retry_kwargs["weights_only"] = False
                    return orig_load(*args, **retry_kwargs)
                raise

        _compat_torch_load._meet_transcript_patched = True  # type: ignore[attr-defined]
        torch.load = _compat_torch_load  # type: ignore[assignment]


def _ensure_hf_windows_symlink_compat() -> None:
    """Prevent WinError 1314 when huggingface_hub tries to create symlinks without Windows Developer Mode."""
    if sys.platform != "win32":
        return
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        import huggingface_hub.file_download as hf_dl
    except Exception:
        return

    if getattr(hf_dl, "_meet_transcript_symlink_patched", False):
        return

    if callable(getattr(hf_dl, "are_symlinks_supported", None)):
        def _no_symlinks(_cache_dir: Any = None) -> bool:
            return False

        hf_dl.are_symlinks_supported = _no_symlinks  # type: ignore[assignment]

    orig_create_symlink = getattr(hf_dl, "_create_symlink", None)
    if callable(orig_create_symlink):
        def _safe_create_symlink(src: str, dst: str, new_blob: bool = False) -> None:
            try:
                orig_create_symlink(src, dst, new_blob=new_blob)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
                abs_src = (
                    src
                    if os.path.isabs(src)
                    else os.path.normpath(os.path.join(os.path.dirname(dst), src))
                )
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.lexists(dst):
                    os.remove(dst)
                shutil.copy2(abs_src, dst)

        hf_dl._create_symlink = _safe_create_symlink  # type: ignore[assignment]

    hf_dl._meet_transcript_symlink_patched = True  # type: ignore[attr-defined]


def _ensure_torchaudio_compat() -> None:
    """Restore deprecated torchaudio symbols removed in 2.9+ still referenced by pyannote.audio/speechbrain."""
    try:
        import torchaudio
    except Exception:
        return

    if not hasattr(torchaudio, "AudioMetaData"):
        @dataclass
        class _AudioMetaDataShim:
            sample_rate: int = 0
            num_frames: int = 0
            num_channels: int = 0
            bits_per_sample: int = 0
            encoding: str = ""

        torchaudio.AudioMetaData = _AudioMetaDataShim  # type: ignore[attr-defined]

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]


def format_pipeline_error(exc: BaseException) -> str:
    """Translate cryptic runtime exceptions into actionable Spanish diagnostics with technical context."""
    raw = f"{type(exc).__name__}: {exc}".strip()
    lower = raw.lower()

    if "cuda out of memory" in lower or ("out of memory" in lower and "cuda" in lower):
        return (
            "Memoria de GPU (VRAM) insuficiente para cargar o ejecutar el modelo seleccionado. "
            "Ve a Ajustes y elige un modelo más ligero ('medium' o 'small') o reduce 'Batch size'.\n"
            f"Detalle técnico: {raw}"
        )

    if "no kernel image is available" in lower or ("cuda capability" in lower and "not compatible" in lower):
        return (
            "Tu GPU NVIDIA (p. ej. RTX serie 50 / Blackwell) requiere una versión de PyTorch compilada con CUDA 12.8 o superior. "
            "Abre Ajustes -> Abrir asistente inicial y pulsa 'Reparar e instalar soporte CUDA'.\n"
            f"Detalle técnico: {raw}"
        )

    if "cublas_status_not_supported" in lower:
        return (
            "El modo de precisión seleccionado (ej. int8) no está soportado por cuBLAS en esta arquitectura de GPU. "
            "Ve a Ajustes y cambia 'Precisión (Compute Type)' a 'float16' o 'auto'.\n"
            f"Detalle técnico: {raw}"
        )

    if (
        "audiometadata" in lower
        or "list_audio_backends" in lower
        or ("torchaudio" in lower and "has no attribute" in lower)
    ):
        return (
            "Incompatibilidad entre torchaudio >= 2.9 y pyannote.audio/WhisperX (API eliminada en torchaudio 2.9+). "
            "Abre Ajustes -> Diagnóstico del sistema y pulsa 'Reparar entorno Python' para instalar torch/torchaudio 2.8.x compatible.\n"
            f"Detalle técnico: {raw}"
        )

    if (
        "could not import module 'pipeline'" in lower
        or "torchvision" in lower
        or "messagelogger@c10" in lower
    ):
        return (
            "Incompatibilidad binaria entre PyTorch (torch) y torchvision en el entorno Python "
            "(suele ocurrir al mezclar paquetes CPU y CUDA). "
            "Abre Ajustes -> Abrir asistente inicial y pulsa 'Reparar' para reinstalar conjuntamente torch, torchvision y torchaudio.\n"
            f"Detalle técnico: {raw}"
        )

    if (
        "cublas" in lower
        or "cudnn" in lower
        or "winerror 126" in lower
        or "dll load failed" in lower
    ):
        return (
            "No se pudo cargar una librería nativa de aceleración (CUDA / cuBLAS / cuDNN / Visual C++). "
            "Abre Ajustes -> Diagnóstico del sistema para verificar drivers NVIDIA, VC++ Redistributable o reinstalar el entorno.\n"
            f"Detalle técnico: {raw}"
        )

    if "ffmpeg" in lower or ("winerror 2" in lower and "load_audio" in lower):
        return (
            "No se pudo decodificar el archivo de audio porque falta FFmpeg o el archivo está dañado. "
            "Abre Ajustes -> Diagnóstico del sistema para comprobar FFmpeg.\n"
            f"Detalle técnico: {raw}"
        )

    if (
        "winerror 1314" in lower
        or "privilegio requerido" in lower
        or "required privilege is not held" in lower
    ):
        return (
            "Windows bloqueó la creación de enlaces simbólicos (WinError 1314) en la caché de modelos de Hugging Face. "
            "Activa el 'Modo de programador' en Windows (Configuración -> Sistema -> Para programadores) o actualiza la app para copiar archivos automáticamente sin symlinks.\n"
            f"Detalle técnico: {raw}"
        )

    if "weightsunpickler" in lower or "weights_only" in lower:
        return (
            "Incompatibilidad al cargar pesos del modelo en PyTorch (weights_only). "
            "Actualiza o reinstala el entorno WhisperX desde el Asistente inicial.\n"
            f"Detalle técnico: {raw}"
        )

    if (
        "connection" in lower
        or "offline" in lower
        or "max retries exceeded" in lower
        or "temporary failure in name resolution" in lower
    ):
        return (
            "Error de conexión a Internet al descargar los pesos del modelo por primera vez desde Hugging Face. "
            "Comprueba tu conexión y vuelve a intentarlo (una vez descargado funcionará sin red).\n"
            f"Detalle técnico: {raw}"
        )

    return raw


def build_single_track_segments(
    raw_segments: List[Dict[str, Any]],
    mode: str,
    local_speaker_name: str,
) -> List[Dict[str, Any]]:
    """Format single-track WhisperX segments, preserving multi-speaker diarization in mic_only mode."""
    non_empty = [seg for seg in raw_segments if str(seg.get("text", "")).strip()]
    diarized_speakers = {str(seg["speaker"]) for seg in non_empty if seg.get("speaker")}
    use_local_only = mode == "mic_only" and len(diarized_speakers) <= 1
    fallback_speaker = (local_speaker_name or "Local") if use_local_only else "SPEAKER_00"
    source_track = "mic" if mode == "mic_only" else "single"

    segments_out: List[Dict[str, Any]] = []
    for seg in non_empty:
        speaker = fallback_speaker if use_local_only else (seg.get("speaker") or fallback_speaker)
        segments_out.append(
            {
                "start": float(seg["start"]),
                "end": float(seg["end"]),
                "speaker": speaker,
                "text": str(seg["text"]).strip(),
                "source_track": source_track,
            }
        )
    return segments_out


def _accepts_kwarg(fn: Any, kwarg_name: str) -> Optional[bool]:
    """Return True if fn accepts kwarg_name, False if definitely not, or None if inspection fails."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None
    if kwarg_name in params:
        return True
    for param in params.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _call_with_optional_progress(
    fn: Any,
    *args: Any,
    progress_callback: Optional[Callable[[float], None]] = None,
    **kwargs: Any,
) -> Any:
    """Invoke fn with progress_callback only when supported by the installed WhisperX version."""
    if progress_callback is None or _accepts_kwarg(fn, "progress_callback") is False:
        return fn(*args, **kwargs)
    try:
        return fn(*args, progress_callback=progress_callback, **kwargs)
    except TypeError as exc:
        if "progress_callback" not in str(exc):
            raise
        return fn(*args, **kwargs)


def _instantiate_diarizer(
    diarization_cls: Any,
    hf_token: str,
    device: str,
    model_name: Optional[str] = None,
) -> Any:
    kwargs: Dict[str, Any] = {"device": device}
    try:
        params = inspect.signature(diarization_cls).parameters
        if "token" in params:
            kwargs["token"] = hf_token
        elif "use_auth_token" in params:
            kwargs["use_auth_token"] = hf_token
        else:
            kwargs["token"] = hf_token
        if model_name and "model_name" in params:
            kwargs["model_name"] = model_name
    except Exception:
        kwargs["token"] = hf_token
        if model_name:
            kwargs["model_name"] = model_name
    return diarization_cls(**kwargs)


def run_diarization_safely(
    *,
    audio_path: str,
    aligned_result: Dict[str, Any],
    hf_token: str,
    device: str,
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    progress_callback: Callable[[float], None],
    diarization_cls: Any,
    assign_speakers_fn: Any,
) -> tuple[Dict[str, Any], Optional[str]]:
    """Run PyAnnote diarization; falls back from community-1 to 3.1 on gated 403, or keeps aligned segments + warning."""
    diarize_model = None
    try:
        try:
            diarize_model = _instantiate_diarizer(diarization_cls, hf_token, device)
        except Exception as primary_exc:
            low = str(primary_exc).lower()
            # WhisperX >= 3.8 / pyannote.audio >= 4.0 defaults to pyannote/speaker-diarization-community-1.
            # If the user previously authorized pyannote/speaker-diarization-3.1 + segmentation-3.0 instead, fall back seamlessly!
            if "speaker-diarization-community-1" in low and (
                "403" in low or "gated" in low or "restricted" in low or "authorized" in low
            ):
                try:
                    diarize_model = _instantiate_diarizer(
                        diarization_cls,
                        hf_token,
                        device,
                        model_name="pyannote/speaker-diarization-3.1",
                    )
                except Exception:
                    raise primary_exc
            else:
                raise

        if diarize_model is None:
            raise RuntimeError("DiarizationPipeline devolvió None (posible token HF sin acceso a repositorio gated)")
        diarize_segments = _call_with_optional_progress(
            diarize_model,
            audio_path,
            progress_callback=progress_callback,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        if diarize_segments is None:
            raise RuntimeError("PyAnnote no devolvió segmentos de hablantes (verifica permisos del token HF)")
        updated = assign_speakers_fn(diarize_segments, aligned_result)
        return updated, None
    except CancelledError:
        raise
    except Exception as exc:
        return aligned_result, format_diarization_warning(exc)
    finally:
        if diarize_model is not None:
            del diarize_model


class WhisperXWorker:
    def __init__(
        self,
        db: TranscriptDB,
        broadcast_fn: Callable[[Dict[str, Any]], None],
    ) -> None:
        self.db = db
        self.broadcast = broadcast_fn
        self._queue: queue.Queue[TranscriptionJob] = queue.Queue()
        self._cancel_ids: set[str] = set()
        self._active_job_id: Optional[str] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def enqueue(self, job: TranscriptionJob) -> None:
        self._queue.put(job)
        self._emit_job(job.session_id, "queued", "queued", 0.0, "En cola para transcribir")

    def cancel(self, session_id: str) -> bool:
        with self._lock:
            self._cancel_ids.add(session_id)
            if self._active_job_id != session_id:
                self.db.update_job_status(session_id, "cancelled", phase="cancelled", progress=0.0)
                self._emit_job(session_id, "cancelled", "cancelled", 0.0, "Cancelado antes de iniciar")
        return True

    def stop(self) -> None:
        self._stop_event.set()

    def _check_cancelled(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._cancel_ids or self._stop_event.is_set():
                raise CancelledError("Transcripción cancelada por el usuario")

    def _emit_job(
        self,
        session_id: str,
        status: str,
        phase: str,
        progress: float,
        message: str,
        log_line: Optional[str] = None,
        warning: Optional[str] = None,
    ) -> None:
        self.db.update_job_status(
            session_id,
            status=status,
            phase=phase,
            progress=round(progress, 1),
            warning_message=warning,
        )
        payload: Dict[str, Any] = {
            "type": "job_progress",
            "session_id": session_id,
            "status": status,
            "phase": phase,
            "progress": round(progress, 1),
            "message": message,
        }
        if log_line:
            payload["log"] = log_line
        if warning:
            payload["warning"] = warning
        self.broadcast(payload)

    @staticmethod
    def _free_cuda() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            with self._lock:
                if job.session_id in self._cancel_ids:
                    self._cancel_ids.discard(job.session_id)
                    self._queue.task_done()
                    continue
                self._active_job_id = job.session_id

            try:
                self._process_job(job)
            except CancelledError as exc:
                self.db.update_job_status(
                    job.session_id,
                    status="cancelled",
                    phase="cancelled",
                    error_message=str(exc),
                )
                self._emit_job(job.session_id, "cancelled", "cancelled", 0.0, str(exc), log_line=str(exc))
            except Exception as exc:
                err_msg = format_pipeline_error(exc)
                self.db.update_job_status(
                    job.session_id,
                    status="error",
                    phase="error",
                    error_message=err_msg,
                )
                self._emit_job(job.session_id, "error", "error", 0.0, err_msg, log_line=err_msg)
            finally:
                self._free_cuda()
                with self._lock:
                    self._cancel_ids.discard(job.session_id)
                    self._active_job_id = None
                self._queue.task_done()

    def _run_selected_diarization(
        self,
        *,
        job: TranscriptionJob,
        settings: "AppSettings",
        hf_token: str,
        device: str,
        audio_array: Any,
        audio_path: str,
        aligned_result: Dict[str, Any],
        base_progress: float,
        progress_span: float,
        is_dual_track: bool,
    ) -> tuple[Dict[str, Any], Optional[str], str]:
        provider = (
            "none"
            if not job.diarize
            else (job.diarization_provider or getattr(settings, "diarization_provider", "sherpa_onnx") or "sherpa_onnx")
            .strip()
            .lower()
        )
        if provider == "none" or not aligned_result.get("segments"):
            return aligned_result, None, provider

        warn_prog = 90.0 if is_dual_track else 94.0

        if provider == "sherpa_onnx":
            try:
                self._check_cancelled(job.session_id)
                from sherpa_diarizer import (
                    ensure_sherpa_models,
                    is_sherpa_models_ready,
                    is_sherpa_package_installed,
                    run_sherpa_diarization,
                )

                if not is_sherpa_package_installed():
                    raise ModuleNotFoundError("No module named 'sherpa_onnx'")

                if not is_sherpa_models_ready():
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        base_progress,
                        "Descargando modelos locales Sherpa-ONNX (~34 MB)...",
                        log_line="Descargando modelos locales Sherpa-ONNX (~34 MB)...",
                    )

                    def on_dl_prog(_pct: float) -> None:
                        self._check_cancelled(job.session_id)

                    ensure_sherpa_models(progress_cb=on_dl_prog)

                start_msg = (
                    "Diarizando participantes remotos (Sherpa-ONNX)..."
                    if is_dual_track
                    else "Identificando speakers (Sherpa-ONNX)..."
                )
                self._emit_job(
                    job.session_id,
                    "processing",
                    "diarizing",
                    base_progress,
                    start_msg,
                    log_line="Ejecutando diarización local con Sherpa-ONNX...",
                )

                def on_sherpa_prog(pct: float) -> None:
                    self._check_cancelled(job.session_id)
                    scaled = pct * 100.0 if pct <= 1.0 else pct
                    prog_msg = (
                        f"Diarizando remotos ({min(100.0, scaled):.0f}%)..."
                        if is_dual_track
                        else f"Diarizando speakers ({min(100.0, scaled):.0f}%)..."
                    )
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        base_progress + min(1.0, scaled / 100.0) * progress_span,
                        prog_msg,
                    )

                diarize_df = run_sherpa_diarization(
                    audio=audio_array,
                    min_speakers=job.min_speakers,
                    max_speakers=job.max_speakers,
                    threshold=float(getattr(settings, "sherpa_clustering_threshold", 0.5)),
                    progress_callback=on_sherpa_prog,
                    cancel_check=lambda: self._check_cancelled(job.session_id),
                )
                self._check_cancelled(job.session_id)
                if diarize_df is None or len(diarize_df) == 0:
                    return aligned_result, None, provider
                updated = _assign_word_speakers(diarize_df, aligned_result)
                return updated, None, provider
            except CancelledError:
                raise
            except Exception as exc:
                warn = format_sherpa_warning(exc)
                warn_msg = (
                    "Aviso: falló Sherpa-ONNX; conservando transcripción sin diarizar remotos"
                    if is_dual_track
                    else "Aviso: falló Sherpa-ONNX; guardando transcripción sin diarización"
                )
                self._emit_job(
                    job.session_id,
                    "processing",
                    "diarizing",
                    warn_prog,
                    warn_msg,
                    log_line=warn,
                    warning=warn,
                )
                return aligned_result, warn, provider

        if provider == "pyannote":
            if hf_token:
                self._check_cancelled(job.session_id)
                start_msg = (
                    "Diarizando participantes remotos (PyAnnote)..."
                    if is_dual_track
                    else "Identificando speakers (PyAnnote)..."
                )
                start_log = (
                    "Alineación liberada de VRAM. Ejecutando PyAnnote sobre pista del sistema..."
                    if is_dual_track
                    else "Alineador liberado de VRAM. Cargando PyAnnote..."
                )
                self._emit_job(
                    job.session_id,
                    "processing",
                    "diarizing",
                    base_progress,
                    start_msg,
                    log_line=start_log,
                )

                def on_diarize_prog(pct: float) -> None:
                    self._check_cancelled(job.session_id)
                    scaled = pct * 100.0 if pct <= 1.0 else pct
                    prog_msg = (
                        f"Diarizando remotos ({min(100.0, scaled):.0f}%)..."
                        if is_dual_track
                        else f"Diarizando speakers ({min(100.0, scaled):.0f}%)..."
                    )
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        base_progress + min(1.0, scaled / 100.0) * progress_span,
                        prog_msg,
                    )

                try:
                    from whisperx.diarize import DiarizationPipeline, assign_word_speakers

                    updated, diar_warn = run_diarization_safely(
                        audio_path=audio_path,
                        aligned_result=aligned_result,
                        hf_token=hf_token,
                        device=device,
                        min_speakers=job.min_speakers,
                        max_speakers=job.max_speakers,
                        progress_callback=on_diarize_prog,
                        diarization_cls=DiarizationPipeline,
                        assign_speakers_fn=assign_word_speakers,
                    )
                except CancelledError:
                    raise
                except Exception as exc:
                    updated, diar_warn = aligned_result, format_diarization_warning(exc)

                self._free_cuda()
                if diar_warn:
                    warn_msg = (
                        "Aviso: falló PyAnnote; conservando transcripción sin diarizar remotos"
                        if is_dual_track
                        else "Aviso: falló PyAnnote; guardando transcripción sin diarización"
                    )
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        warn_prog,
                        warn_msg,
                        log_line=diar_warn,
                        warning=diar_warn,
                    )
                return updated, diar_warn, provider

            if is_dual_track:
                self._emit_job(
                    job.session_id,
                    "processing",
                    "diarizing",
                    85.0,
                    "Sin HF Token: participantes remotos agrupados como SPEAKER_00",
                    log_line="Aviso: falta HF Token para PyAnnote; se omite diarización multi-hablante.",
                )
            else:
                self._emit_job(
                    job.session_id,
                    "processing",
                    "diarizing",
                    90.0,
                    "Sin HF Token: se omite diarización multi-speaker",
                    log_line="Aviso: falta HF Token para PyAnnote.",
                )
            return aligned_result, None, provider

        warn = (
            f"Proveedor de diarización no soportado: '{provider}'. "
            "Se conserva la transcripción sin diarización."
        )
        self._emit_job(
            job.session_id,
            "processing",
            "diarizing",
            warn_prog,
            warn,
            log_line=warn,
            warning=warn,
        )
        return aligned_result, warn, provider

    def _process_job(self, job: TranscriptionJob) -> None:
        from config import load_settings, resolve_hf_token

        settings: AppSettings = load_settings()
        stt_provider = (job.stt_provider or getattr(settings, "stt_provider", "whisperx") or "whisperx").strip().lower()
        if stt_provider != "whisperx":
            raise ValueError(
                f"Proveedor STT no soportado: '{stt_provider}'. Actualmente solo está disponible 'whisperx'."
            )

        hf_token = resolve_hf_token(settings)
        os.environ.setdefault("PYTHONWARNINGS", "ignore")
        configure_native_runtime_paths()
        ensure_ffmpeg_in_path()

        import torch
        _ensure_torch_load_compat()
        _ensure_hf_windows_symlink_compat()
        _ensure_torchaudio_compat()
        import whisperx

        torch_info = probe_torch_cuda()
        _, ram_total_mb, _ = get_memory_info_mb()
        cpu_cores, _ = get_cpu_counts()
        profile = compute_recommended_profile(
            cuda_available=torch_info["cuda_available"],
            vram_total_mb=torch_info["vram_total_mb"],
            compute_capability=torch_info["compute_capability"],
            ram_total_mb=ram_total_mb,
            cpu_cores=cpu_cores,
            supported_compute_types=torch_info.get("ctranslate2_compute_types"),
            faster_whisper_version=torch_info.get("faster_whisper_version"),
        )

        device = profile["device"]
        resolved_model = profile["model"] if job.model in ("", "auto") else job.model
        resolved_batch = profile["batch_size"] if job.batch_size <= 0 else job.batch_size
        if device == "cuda":
            compute_type = profile["compute_type"] if job.compute_type in ("", "auto") else job.compute_type
        else:
            compute_type = "float32" if job.compute_type == "float32" else "int8"
            try:
                torch.set_num_threads(profile["cpu_threads"])
            except Exception:
                pass

        self._check_cancelled(job.session_id)
        cpu_notice = (
            " (Aviso: sin GPU CUDA, procesando en CPU — puede ir lento)"
            if device == "cpu"
            else ""
        )
        self._emit_job(
            job.session_id,
            "processing",
            "loading_asr",
            2.0,
            f"Cargando modelo {resolved_model} ({compute_type}) en {device.upper()}...{cpu_notice}",
            log_line=(
                f"[{resolved_model}] Inicializando ASR en {device} ({compute_type}), "
                f"batch_size={resolved_batch}, cpu_threads={profile['cpu_threads']}{cpu_notice}"
            ),
        )

        # Note: Do NOT pass a potentially invalid HF token to faster-whisper ASR model download
        # because Systran faster-whisper repos are public; passing a bad token causes unnecessary 401 errors on ASR!
        load_kwargs: Dict[str, Any] = {
            "device": device,
            "compute_type": compute_type,
            "language": job.language,
        }
        try:
            sig = inspect.signature(whisperx.load_model)
            if "threads" in sig.parameters and device == "cpu":
                load_kwargs["threads"] = profile["cpu_threads"]
        except Exception:
            pass

        try:
            asr_model = whisperx.load_model(resolved_model, **load_kwargs)
        except Exception as load_exc:
            err_low = str(load_exc).lower()
            if device == "cuda" and compute_type != "float16" and (
                "compute type" in err_low
                or "compute_type" in err_low
                or "cublas_status_not_supported" in err_low
                or "int8" in err_low
            ):
                load_kwargs["compute_type"] = "float16"
                compute_type = "float16"
                asr_model = whisperx.load_model(resolved_model, **load_kwargs)
            else:
                raise
        diarization_warning: Optional[str] = None
        effective_diar_provider = (
            "none"
            if not job.diarize
            else (job.diarization_provider or getattr(settings, "diarization_provider", "sherpa_onnx") or "sherpa_onnx")
            .strip()
            .lower()
        )

        is_dual = (
            job.mode == "dual_track"
            and job.mic_audio_path
            and job.system_audio_path
            and Path(job.mic_audio_path).exists()
            and Path(job.system_audio_path).exists()
        )

        if is_dual:
            assert job.mic_audio_path is not None and job.system_audio_path is not None
            mic_audio = whisperx.load_audio(job.mic_audio_path)
            sys_audio = whisperx.load_audio(job.system_audio_path)
            duration_sec = round(max(len(mic_audio), len(sys_audio)) / 16000.0, 2)
            self.db.update_job_status(job.session_id, "processing", duration_sec=duration_sec)

            self._check_cancelled(job.session_id)
            self._emit_job(
                job.session_id,
                "processing",
                "transcribing",
                8.0,
                "Transcribiendo pista de micrófono (voz local)...",
                log_line=f"Audio dual cargado ({duration_sec:.1f}s). Transcribiendo micrófono...",
            )

            def on_mic_prog(pct: float) -> None:
                self._check_cancelled(job.session_id)
                self._emit_job(
                    job.session_id,
                    "processing",
                    "transcribing",
                    8.0 + (pct / 100.0) * 21.0,
                    f"Transcribiendo micrófono ({pct:.0f}%)...",
                )

            mic_res = _call_with_optional_progress(
                asr_model.transcribe,
                mic_audio,
                progress_callback=on_mic_prog,
                batch_size=resolved_batch,
                language=job.language,
            )

            self._check_cancelled(job.session_id)
            self._emit_job(
                job.session_id,
                "processing",
                "transcribing",
                29.0,
                "Transcribiendo pista del sistema (participantes remotos)...",
                log_line=f"Micrófono listo ({len(mic_res.get('segments', []))} segmentos). Transcribiendo sistema...",
            )

            def on_sys_prog(pct: float) -> None:
                self._check_cancelled(job.session_id)
                self._emit_job(
                    job.session_id,
                    "processing",
                    "transcribing",
                    29.0 + (pct / 100.0) * 21.0,
                    f"Transcribiendo audio del sistema ({pct:.0f}%)...",
                )

            sys_res = _call_with_optional_progress(
                asr_model.transcribe,
                sys_audio,
                progress_callback=on_sys_prog,
                batch_size=resolved_batch,
                language=job.language,
            )

            del asr_model
            self._free_cuda()

            # Alignment phase (single align model load for both tracks)
            self._check_cancelled(job.session_id)
            lang = mic_res.get("language") or sys_res.get("language") or job.language
            self._emit_job(
                job.session_id,
                "processing",
                "aligning",
                52.0,
                f"Alineando timestamps por palabra ({lang})...",
                log_line="ASR liberado de VRAM. Cargando modelo de alineación...",
            )
            try:
                align_model, align_metadata = whisperx.load_align_model(language_code=lang, device=device)
                if mic_res.get("segments"):
                    mic_res = whisperx.align(
                        mic_res["segments"],
                        align_model,
                        align_metadata,
                        mic_audio,
                        device,
                        return_char_alignments=False,
                    )
                if sys_res.get("segments"):
                    sys_res = whisperx.align(
                        sys_res["segments"],
                        align_model,
                        align_metadata,
                        sys_audio,
                        device,
                        return_char_alignments=False,
                    )
                del align_model
            except Exception as align_exc:
                self._emit_job(
                    job.session_id,
                    "processing",
                    "aligning",
                    64.0,
                    "Alineación por palabra omitida; usando marcas de segmento...",
                    log_line=f"Aviso alineación: {align_exc}",
                )
            self._free_cuda()

            # Tag mic segments with local speaker name
            raw_mic_segments: List[Dict[str, Any]] = []
            for seg in mic_res.get("segments", []):
                txt = str(seg.get("text", "")).strip()
                if txt:
                    raw_mic_segments.append(
                        {
                            "start": float(seg["start"]),
                            "end": float(seg["end"]),
                            "speaker": job.local_speaker_name or "Local",
                            "text": txt,
                        }
                    )

            # Diarize ONLY system track (resilient if provider fails)
            raw_sys_segments: List[Dict[str, Any]] = []
            if sys_res.get("segments"):
                sys_res, diarization_warning, effective_diar_provider = self._run_selected_diarization(
                    job=job,
                    settings=settings,
                    hf_token=hf_token,
                    device=device,
                    audio_array=sys_audio,
                    audio_path=job.system_audio_path,
                    aligned_result=sys_res,
                    base_progress=68.0,
                    progress_span=26.0,
                    is_dual_track=True,
                )

                for seg in sys_res.get("segments", []):
                    txt = str(seg.get("text", "")).strip()
                    if txt:
                        raw_sys_segments.append(
                            {
                                "start": float(seg["start"]),
                                "end": float(seg["end"]),
                                "speaker": seg.get("speaker") or "SPEAKER_00",
                                "text": txt,
                            }
                        )

            self._emit_job(job.session_id, "processing", "merging", 95.0, "Fusionando pistas cronológicamente...")
            merged_segments = merge_dual_track_segments(raw_mic_segments, raw_sys_segments, offset_ms=0)
            self.db.save_transcription_result(
                job.session_id,
                segments=merged_segments,
                duration_sec=duration_sec,
                raw_mic_segments=raw_mic_segments,
                raw_sys_segments=raw_sys_segments,
                local_speaker_name=job.local_speaker_name or "Local",
                warning_message=diarization_warning,
            )
        else:
            # Single-track (mic_only, mixed_single, imported, or watched folder)
            audio = whisperx.load_audio(job.audio_path)
            duration_sec = round(len(audio) / 16000.0, 2)
            self.db.update_job_status(job.session_id, "processing", duration_sec=duration_sec)

            self._check_cancelled(job.session_id)
            self._emit_job(
                job.session_id,
                "processing",
                "transcribing",
                8.0,
                f"Transcribiendo audio ({duration_sec:.0f}s)...",
                log_line=f"Audio cargado ({duration_sec:.1f}s). Ejecutando WhisperX...",
            )

            def on_asr_prog(pct: float) -> None:
                self._check_cancelled(job.session_id)
                self._emit_job(
                    job.session_id,
                    "processing",
                    "transcribing",
                    8.0 + (pct / 100.0) * 47.0,
                    f"Transcribiendo audio ({pct:.0f}%)...",
                )

            result = _call_with_optional_progress(
                asr_model.transcribe,
                audio,
                progress_callback=on_asr_prog,
                batch_size=resolved_batch,
                language=job.language,
            )

            del asr_model
            self._free_cuda()

            # Align (non-fatal if alignment model fails for rare language)
            self._check_cancelled(job.session_id)
            lang = result.get("language") or job.language
            if result.get("segments"):
                self._emit_job(
                    job.session_id,
                    "processing",
                    "aligning",
                    56.0,
                    f"Alineando timestamps ({lang})...",
                    log_line="ASR liberado de VRAM. Cargando alineador wav2vec2...",
                )
                try:
                    align_model, align_metadata = whisperx.load_align_model(language_code=lang, device=device)

                    def on_align_prog(pct: float) -> None:
                        self._check_cancelled(job.session_id)
                        self._emit_job(
                            job.session_id,
                            "processing",
                            "aligning",
                            56.0 + (pct / 100.0) * 16.0,
                            f"Alineando palabras ({pct:.0f}%)...",
                        )

                    result = _call_with_optional_progress(
                        whisperx.align,
                        result["segments"],
                        align_model,
                        align_metadata,
                        audio,
                        device,
                        progress_callback=on_align_prog,
                        return_char_alignments=False,
                    )
                    del align_model
                except Exception as align_exc:
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "aligning",
                        70.0,
                        "Alineación por palabra omitida; conservando marcas de tiempo base...",
                        log_line=f"Aviso alineación: {align_exc}",
                    )
                self._free_cuda()

            # Diarize (resilient: keep transcription if diarization provider fails)
            if result.get("segments"):
                result, diarization_warning, effective_diar_provider = self._run_selected_diarization(
                    job=job,
                    settings=settings,
                    hf_token=hf_token,
                    device=device,
                    audio_array=audio,
                    audio_path=job.audio_path,
                    aligned_result=result,
                    base_progress=73.0,
                    progress_span=23.0,
                    is_dual_track=False,
                )

            segments_out = build_single_track_segments(
                result.get("segments", []),
                mode=job.mode,
                local_speaker_name=job.local_speaker_name,
            )

            self.db.save_transcription_result(
                job.session_id,
                segments=segments_out,
                duration_sec=duration_sec,
                local_speaker_name=job.local_speaker_name or "Local",
                warning_message=diarization_warning,
            )

        # Auto-export .txt if enabled
        settings = load_settings()
        if settings.auto_export_txt and settings.output_dir:
            detail = self.db.get_session_detail(job.session_id)
            if detail:
                out_file = export_to_directory(
                    detail,
                    settings.output_dir,
                    fmt="txt",
                    include_timestamps=settings.txt_include_timestamps,
                )
                self._emit_job(
                    job.session_id,
                    "done",
                    "done",
                    100.0,
                    f"Transcripción completada y exportada a {out_file.name}",
                    log_line=f"Exportado: {out_file}",
                    warning=diarization_warning,
                )

        # Optional move from watched input dir to Procesados/
        if job.move_to_processed_dir:
            src = Path(job.audio_path)
            if src.exists():
                dest_dir = Path(job.move_to_processed_dir).expanduser()
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / src.name
                if dest.exists():
                    dest = dest_dir / f"{src.stem}_{int(time.time())}{src.suffix}"
                shutil.move(str(src), str(dest))
                with self.db._lock, self.db._conn:
                    self.db._conn.execute(
                        "UPDATE sessions SET audio_path = ? WHERE id = ?",
                        (str(dest), job.session_id),
                    )

        if diarization_warning:
            if effective_diar_provider == "sherpa_onnx":
                done_msg = "Transcripción finalizada (sin diarización por error en Sherpa-ONNX)"
            else:
                done_msg = "Transcripción finalizada (sin diarización por error en token/PyAnnote)"
        else:
            done_msg = "Transcripción finalizada"
        self._emit_job(
            job.session_id,
            "done",
            "done",
            100.0,
            done_msg,
            warning=diarization_warning,
        )
