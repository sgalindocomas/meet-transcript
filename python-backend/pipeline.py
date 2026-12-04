from __future__ import annotations

import gc
import inspect
import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config import AppSettings, load_settings, resolve_hf_token
from db import TranscriptDB, merge_dual_track_segments
from exporter import export_to_directory
from hardware import (
    compute_recommended_profile,
    ensure_ffmpeg_in_path,
    get_cpu_counts,
    get_memory_info_mb,
    probe_torch_cuda,
)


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


class CancelledError(Exception):
    pass


def build_single_track_segments(
    raw_segments: List[Dict[str, Any]],
    mode: str,
    local_speaker_name: str,
) -> List[Dict[str, Any]]:
    """Format single-track WhisperX segments, preserving multi-speaker diarization in mic_only mode."""
    non_empty = [seg for seg in raw_segments if str(seg.get("text", "")).strip()]
    diarized_speakers = {str(seg["speaker"]) for seg in non_empty if seg.get("speaker")}
    use_local_only = mode == "mic_only" and len(diarized_speakers) <= 1
    fallback_speaker = (local_speaker_name or "Salva") if use_local_only else "SPEAKER_00"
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
    ) -> None:
        self.db.update_job_status(session_id, status=status, phase=phase, progress=round(progress, 1))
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
                err_msg = f"{type(exc).__name__}: {exc}"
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

    def _process_job(self, job: TranscriptionJob) -> None:
        settings: AppSettings = load_settings()
        hf_token = resolve_hf_token(settings)
        os.environ.setdefault("PYTHONWARNINGS", "ignore")
        ensure_ffmpeg_in_path()

        import torch
        import whisperx
        from whisperx.diarize import DiarizationPipeline, assign_word_speakers

        torch_info = probe_torch_cuda()
        _, ram_total_mb, _ = get_memory_info_mb()
        cpu_cores, _ = get_cpu_counts()
        profile = compute_recommended_profile(
            cuda_available=torch_info["cuda_available"],
            vram_total_mb=torch_info["vram_total_mb"],
            compute_capability=torch_info["compute_capability"],
            ram_total_mb=ram_total_mb,
            cpu_cores=cpu_cores,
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

        load_kwargs: Dict[str, Any] = {
            "device": device,
            "compute_type": compute_type,
            "language": job.language,
            "use_auth_token": hf_token or None,
        }
        try:
            sig = inspect.signature(whisperx.load_model)
            if "threads" in sig.parameters and device == "cpu":
                load_kwargs["threads"] = profile["cpu_threads"]
        except Exception:
            pass

        asr_model = whisperx.load_model(resolved_model, **load_kwargs)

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

            mic_res = asr_model.transcribe(
                mic_audio,
                batch_size=resolved_batch,
                language=job.language,
                progress_callback=on_mic_prog,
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

            sys_res = asr_model.transcribe(
                sys_audio,
                batch_size=resolved_batch,
                language=job.language,
                progress_callback=on_sys_prog,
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
                            "speaker": job.local_speaker_name or "Salva",
                            "text": txt,
                        }
                    )

            # Diarize ONLY system track
            raw_sys_segments: List[Dict[str, Any]] = []
            if sys_res.get("segments"):
                if job.diarize and hf_token:
                    self._check_cancelled(job.session_id)
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        68.0,
                        "Diarizando participantes remotos (PyAnnote)...",
                        log_line="Alineación liberada de VRAM. Ejecutando PyAnnote sobre pista del sistema...",
                    )
                    diarize_model = DiarizationPipeline(token=hf_token, device=device)

                    def on_diarize_prog(pct: float) -> None:
                        self._check_cancelled(job.session_id)
                        scaled = pct * 100.0 if pct <= 1.0 else pct
                        self._emit_job(
                            job.session_id,
                            "processing",
                            "diarizing",
                            68.0 + min(1.0, scaled / 100.0) * 26.0,
                            f"Diarizando remotos ({min(100.0, scaled):.0f}%)...",
                        )

                    diarize_segments = diarize_model(
                        job.system_audio_path,
                        min_speakers=job.min_speakers,
                        max_speakers=job.max_speakers,
                        progress_callback=on_diarize_prog,
                    )
                    sys_res = assign_word_speakers(diarize_segments, sys_res)
                    del diarize_model
                    self._free_cuda()
                elif job.diarize and not hf_token:
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        85.0,
                        "Sin HF Token: participantes remotos agrupados como Remoto",
                        log_line="Aviso: falta HF Token para PyAnnote; se omite diarización multi-hablante.",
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
                local_speaker_name=job.local_speaker_name or "Salva",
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

            result = asr_model.transcribe(
                audio,
                batch_size=resolved_batch,
                language=job.language,
                progress_callback=on_asr_prog,
            )

            del asr_model
            self._free_cuda()

            # Align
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

                result = whisperx.align(
                    result["segments"],
                    align_model,
                    align_metadata,
                    audio,
                    device,
                    return_char_alignments=False,
                    progress_callback=on_align_prog,
                )
                del align_model
                self._free_cuda()

            # Diarize
            if job.diarize and result.get("segments"):
                if hf_token:
                    self._check_cancelled(job.session_id)
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        73.0,
                        "Identificando speakers (PyAnnote)...",
                        log_line="Alineador liberado de VRAM. Cargando PyAnnote...",
                    )
                    diarize_model = DiarizationPipeline(token=hf_token, device=device)

                    def on_diarize_prog(pct: float) -> None:
                        self._check_cancelled(job.session_id)
                        scaled = pct * 100.0 if pct <= 1.0 else pct
                        self._emit_job(
                            job.session_id,
                            "processing",
                            "diarizing",
                            73.0 + min(1.0, scaled / 100.0) * 23.0,
                            f"Diarizando speakers ({min(100.0, scaled):.0f}%)...",
                        )

                    diarize_segments = diarize_model(
                        job.audio_path,
                        min_speakers=job.min_speakers,
                        max_speakers=job.max_speakers,
                        progress_callback=on_diarize_prog,
                    )
                    result = assign_word_speakers(diarize_segments, result)
                    del diarize_model
                    self._free_cuda()
                else:
                    self._emit_job(
                        job.session_id,
                        "processing",
                        "diarizing",
                        90.0,
                        "Sin HF Token: se omite diarización multi-speaker",
                        log_line="Aviso: falta HF Token para PyAnnote.",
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
                local_speaker_name=job.local_speaker_name or "Salva",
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
                # Update session audio path to moved location so playback still works!
                with self.db._lock, self.db._conn:
                    self.db._conn.execute(
                        "UPDATE sessions SET audio_path = ? WHERE id = ?",
                        (str(dest), job.session_id),
                    )

        self._emit_job(job.session_id, "done", "done", 100.0, "Transcripción finalizada")
