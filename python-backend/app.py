from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import os
import signal
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set

# Configure PyTorch/HuggingFace compatibility flags before any module imports torch or huggingface_hub.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if sys.platform == "win32":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from config import AppSettings, load_settings, resolve_hf_token, save_settings
from db import TranscriptDB
from exporter import export_to_directory, render_transcript
from gpu import GpuMonitor
from hardware import configure_native_runtime_paths, ensure_ffmpeg_in_path
from pipeline import TranscriptionJob, WhisperXWorker
from sherpa_diarizer import (
    ensure_sherpa_models,
    is_sherpa_models_ready,
    is_sherpa_package_installed,
)
from watcher import FolderWatcher


db = TranscriptDB()
gpu_monitor = GpuMonitor()
ws_clients: Set[WebSocket] = set()
main_loop: Optional[asyncio.AbstractEventLoop] = None


def broadcast_threadsafe(payload: Dict[str, Any]) -> None:
    if main_loop is None or not ws_clients:
        return
    message = json.dumps(payload, ensure_ascii=False)

    async def _send_all() -> None:
        stale: List[WebSocket] = []
        for ws in list(ws_clients):
            try:
                await ws.send_text(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            ws_clients.discard(ws)

    asyncio.run_coroutine_threadsafe(_send_all(), main_loop)


worker = WhisperXWorker(db=db, broadcast_fn=broadcast_threadsafe)


def _resolve_model_for_display(requested: str) -> str:
    if requested and requested != "auto":
        return requested
    snap = gpu_monitor.snapshot()
    rec = snap.get("recommended") or {}
    return str(rec.get("model") or "small")


def _enqueue_watched_file(audio_path: Path) -> None:
    settings = load_settings()
    model_name = _resolve_model_for_display(settings.model)
    session = db.create_session(
        title=audio_path.stem,
        mode="imported",
        audio_path=str(audio_path),
        language=settings.language,
        model=model_name,
    )
    broadcast_threadsafe({"type": "session_created", "session": session})
    diarize = settings.diarization_provider != "none"
    worker.enqueue(
        TranscriptionJob(
            session_id=session["id"],
            audio_path=str(audio_path),
            mode="imported",
            language=settings.language,
            model=settings.model,
            batch_size=settings.batch_size,
            compute_type=settings.compute_type,
            diarize=diarize,
            min_speakers=settings.min_speakers,
            max_speakers=settings.max_speakers,
            local_speaker_name=settings.local_speaker_name,
            move_to_processed_dir=settings.processed_dir,
            stt_provider=settings.stt_provider,
            diarization_provider=settings.diarization_provider,
        )
    )


folder_watcher = FolderWatcher(on_new_audio=_enqueue_watched_file)


async def _gpu_telemetry_loop() -> None:
    while True:
        try:
            if ws_clients:
                snap = gpu_monitor.snapshot()
                msg = json.dumps({"type": "gpu_stats", "data": snap}, ensure_ascii=False)
                stale: List[WebSocket] = []
                for ws in list(ws_clients):
                    try:
                        await ws.send_text(msg)
                    except Exception:
                        stale.append(ws)
                for ws in stale:
                    ws_clients.discard(ws)
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(0.8)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global main_loop
    main_loop = asyncio.get_running_loop()
    configure_native_runtime_paths()
    ensure_ffmpeg_in_path()
    settings = load_settings()
    if settings.watch_folder:
        folder_watcher.start(settings.input_dir)
    gpu_task = asyncio.create_task(_gpu_telemetry_loop())
    try:
        yield
    finally:
        gpu_task.cancel()
        folder_watcher.stop()
        worker.stop()
        gpu_monitor.shutdown()


def _create_fastapi_app(fastapi_cls: type[FastAPI] = FastAPI) -> FastAPI:
    kwargs: Dict[str, Any] = {
        "title": "Meet Transcript WhisperX Backend",
        "lifespan": lifespan,
    }
    try:
        params = inspect.signature(fastapi_cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    if "telemetry" in params:
        kwargs["telemetry"] = {
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
            "exclude": lambda _scope: True,
        }
    return fastapi_cls(**kwargs)


app = _create_fastapi_app()

ALLOWED_ORIGINS = [
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
]

API_TOKEN = os.environ.get("MEET_TRANSCRIPT_API_TOKEN", "").strip()


def _is_valid_token(candidate: Optional[str]) -> bool:
    if not API_TOKEN:
        return True
    if not candidate:
        return False
    return hmac.compare_digest(candidate.strip(), API_TOKEN)


@app.middleware("http")
async def verify_local_api_token(request: Request, call_next):
    if API_TOKEN and request.method != "OPTIONS" and request.url.path != "/health":
        header_tok = request.headers.get("x-api-token")
        if not header_tok:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                header_tok = auth[7:]
        query_tok = request.query_params.get("token")
        if not (_is_valid_token(header_tok) or _is_valid_token(query_tok)):
            return JSONResponse(status_code=401, content={"detail": "No autorizado"})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranscribeRequest(BaseModel):
    title: str
    mode: str = "imported"  # mic_only | mixed_single | dual_track | imported
    audio_path: str
    mic_audio_path: Optional[str] = None
    system_audio_path: Optional[str] = None
    language: Optional[str] = None
    model: Optional[str] = None
    batch_size: Optional[int] = None
    diarize: bool = True
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    stt_provider: Optional[Literal["whisperx"]] = None
    diarization_provider: Optional[Literal["sherpa_onnx", "pyannote", "none"]] = None


class RenameSessionRequest(BaseModel):
    title: str


class RenameSpeakerRequest(BaseModel):
    speaker_id: str
    display_name: str


class MergeSpeakersRequest(BaseModel):
    source_speaker_id: str
    target_speaker_id: str


class ReassignSegmentRequest(BaseModel):
    speaker_id: str


class UpdateSegmentTextRequest(BaseModel):
    text: str


class OffsetRequest(BaseModel):
    offset_ms: int


class ExportRequest(BaseModel):
    fmt: Literal["txt", "md", "srt"] = "txt"
    include_timestamps: bool = False
    output_dir: Optional[str] = None


class SettingsUpdateRequest(AppSettings):
    clear_hf_token: bool = False


def _serialize_settings(settings: AppSettings) -> Dict[str, Any]:
    data = settings.model_dump()
    data["hf_token_configured"] = bool(settings.hf_token.strip())
    data["hf_token_detected"] = bool(resolve_hf_token(settings))
    data["hf_token"] = ""
    return data


@app.get("/health")
def health() -> Dict[str, Any]:
    settings = load_settings()
    return {
        "ok": True,
        "service": "meet-transcript",
        "pid": os.getpid(),
        "watcher_active": folder_watcher.active,
        "hf_token_configured": bool(resolve_hf_token(settings)),
        "gpu": gpu_monitor.snapshot(),
        "stt_provider": settings.stt_provider,
        "diarization_provider": settings.diarization_provider,
        "sherpa_ready": is_sherpa_package_installed(),
        "sherpa_models_ready": is_sherpa_models_ready(),
    }


@app.get("/providers")
def get_providers() -> Dict[str, Any]:
    settings = load_settings()
    token_ok = bool(resolve_hf_token(settings))
    sherpa_pkg = is_sherpa_package_installed()
    sherpa_models = is_sherpa_models_ready()
    return {
        "stt_providers": [
            {
                "id": "whisperx",
                "name": "WhisperX (Local)",
                "kind": "local",
                "ready": True,
                "requires_token": False,
            }
        ],
        "diarization_providers": [
            {
                "id": "sherpa_onnx",
                "name": "Sherpa-ONNX (Local)",
                "kind": "local",
                "ready": sherpa_pkg,
                "package_installed": sherpa_pkg,
                "models_downloaded": sherpa_models,
                "requires_token": False,
            },
            {
                "id": "pyannote",
                "name": "PyAnnote (Hugging Face)",
                "kind": "local",
                "ready": token_ok,
                "requires_token": True,
                "token_configured": token_ok,
            },
            {
                "id": "none",
                "name": "Sin diarización",
                "kind": "none",
                "ready": True,
                "requires_token": False,
            },
        ],
        "active": {
            "stt_provider": settings.stt_provider,
            "diarization_provider": settings.diarization_provider,
            "sherpa_clustering_threshold": settings.sherpa_clustering_threshold,
        },
    }


@app.post("/providers/sherpa-onnx/prepare")
async def prepare_sherpa_onnx() -> Dict[str, Any]:
    if not is_sherpa_package_installed():
        raise HTTPException(
            status_code=400,
            detail="El paquete 'sherpa-onnx' no está instalado en el entorno Python.",
        )
    try:
        seg_path, emb_path = await asyncio.to_thread(ensure_sherpa_models)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"No se pudieron descargar los modelos locales Sherpa-ONNX: {exc}",
        ) from exc
    return {
        "ok": True,
        "sherpa_ready": is_sherpa_package_installed(),
        "sherpa_models_ready": is_sherpa_models_ready(),
        "segmentation_model": str(seg_path),
        "embedding_model": str(emb_path),
    }


@app.get("/settings")
def get_settings() -> Dict[str, Any]:
    settings = load_settings()
    return _serialize_settings(settings)


@app.put("/settings")
def update_settings(payload: SettingsUpdateRequest) -> Dict[str, Any]:
    raw = payload.model_dump(exclude={"clear_hf_token"})
    if payload.clear_hf_token:
        raw["hf_token"] = ""
    elif not payload.hf_token.strip():
        raw["hf_token"] = load_settings().hf_token
    saved = save_settings(AppSettings(**raw))
    if saved.watch_folder:
        folder_watcher.start(saved.input_dir)
    else:
        folder_watcher.stop()
    return _serialize_settings(saved)


@app.get("/gpu")
def get_gpu() -> Dict[str, Any]:
    return gpu_monitor.snapshot()


@app.get("/hardware")
def get_hardware() -> Dict[str, Any]:
    return gpu_monitor.snapshot()


@app.post("/hardware/apply-recommended")
def apply_recommended_hardware() -> Dict[str, Any]:
    snap = gpu_monitor.snapshot()
    rec = snap.get("recommended") or {}
    settings = load_settings()
    settings.model = str(rec.get("model") or settings.model)
    settings.compute_type = str(rec.get("compute_type") or settings.compute_type)
    settings.batch_size = int(rec.get("batch_size") or settings.batch_size)
    saved = save_settings(settings)
    return {"settings": _serialize_settings(saved), "hardware": snap}


@app.post("/jobs")
def create_transcription_job(req: TranscribeRequest) -> Dict[str, Any]:
    if not Path(req.audio_path).is_file():
        raise HTTPException(status_code=404, detail=f"Archivo de audio no encontrado: {req.audio_path}")

    settings = load_settings()
    language = req.language or settings.language
    requested_model = req.model or settings.model
    display_model = _resolve_model_for_display(requested_model)
    batch_size = req.batch_size if req.batch_size is not None else settings.batch_size
    stt_provider = req.stt_provider or settings.stt_provider
    diarization_provider = req.diarization_provider or settings.diarization_provider
    diarize = req.diarize and (diarization_provider != "none")

    session = db.create_session(
        title=req.title.strip() or Path(req.audio_path).stem,
        mode=req.mode,
        audio_path=req.audio_path,
        mic_audio_path=req.mic_audio_path,
        system_audio_path=req.system_audio_path,
        language=language,
        model=display_model,
    )
    broadcast_threadsafe({"type": "session_created", "session": session})

    worker.enqueue(
        TranscriptionJob(
            session_id=session["id"],
            audio_path=req.audio_path,
            mode=req.mode,
            mic_audio_path=req.mic_audio_path,
            system_audio_path=req.system_audio_path,
            language=language,
            model=requested_model,
            batch_size=batch_size,
            compute_type=settings.compute_type,
            diarize=diarize,
            min_speakers=req.min_speakers if req.min_speakers is not None else settings.min_speakers,
            max_speakers=req.max_speakers if req.max_speakers is not None else settings.max_speakers,
            local_speaker_name=settings.local_speaker_name,
            stt_provider=stt_provider,
            diarization_provider=diarization_provider,
        )
    )
    return session


@app.post("/jobs/{session_id}/cancel")
def cancel_job(session_id: str) -> Dict[str, Any]:
    worker.cancel(session_id)
    return {"ok": True}


@app.get("/sessions")
def list_sessions() -> List[Dict[str, Any]]:
    return db.list_sessions()


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> Dict[str, Any]:
    detail = db.get_session_detail(session_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return detail


@app.patch("/sessions/{session_id}/title")
def rename_session(session_id: str, req: RenameSessionRequest) -> Dict[str, Any]:
    if not db.rename_session(session_id, req.title):
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return db.get_session_detail(session_id)  # type: ignore[return-value]


@app.post("/sessions/{session_id}/speakers/rename")
def rename_speaker(session_id: str, req: RenameSpeakerRequest) -> Dict[str, Any]:
    if not req.display_name.strip():
        raise HTTPException(status_code=400, detail="El nombre no puede estar vacío")
    if not db.rename_speaker(session_id, req.speaker_id, req.display_name):
        raise HTTPException(status_code=404, detail="Speaker no encontrado")
    return db.get_session_detail(session_id)  # type: ignore[return-value]


@app.post("/sessions/{session_id}/speakers/merge")
def merge_speakers(session_id: str, req: MergeSpeakersRequest) -> Dict[str, Any]:
    db.merge_speakers(session_id, req.source_speaker_id, req.target_speaker_id)
    return db.get_session_detail(session_id)  # type: ignore[return-value]


@app.patch("/sessions/{session_id}/segments/{segment_id}/speaker")
def reassign_segment_speaker(session_id: str, segment_id: int, req: ReassignSegmentRequest) -> Dict[str, Any]:
    if not db.reassign_segment_speaker(session_id, segment_id, req.speaker_id):
        raise HTTPException(status_code=404, detail="Segmento no encontrado")
    return db.get_session_detail(session_id)  # type: ignore[return-value]


@app.patch("/sessions/{session_id}/segments/{segment_id}/text")
def update_segment_text(session_id: str, segment_id: int, req: UpdateSegmentTextRequest) -> Dict[str, Any]:
    if not db.update_segment_text(session_id, segment_id, req.text):
        raise HTTPException(status_code=404, detail="Segmento no encontrado")
    return db.get_session_detail(session_id)  # type: ignore[return-value]


@app.post("/sessions/{session_id}/offset")
def apply_offset(session_id: str, req: OffsetRequest) -> Dict[str, Any]:
    detail = db.apply_dual_offset(session_id, req.offset_ms)
    if not detail:
        raise HTTPException(status_code=400, detail="Esta sesión no tiene datos duales para ajustar offset")
    return detail


@app.post("/sessions/{session_id}/export")
def export_session(session_id: str, req: ExportRequest) -> Dict[str, Any]:
    detail = db.get_session_detail(session_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    settings = load_settings()
    target_dir = req.output_dir or settings.output_dir
    out_path = export_to_directory(
        detail,
        target_dir,
        fmt=req.fmt,
        include_timestamps=req.include_timestamps,
    )
    return {"ok": True, "path": str(out_path)}


@app.get("/sessions/{session_id}/preview")
def preview_export(session_id: str, fmt: str = "txt", include_timestamps: bool = False) -> PlainTextResponse:
    detail = db.get_session_detail(session_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return PlainTextResponse(render_transcript(detail, fmt=fmt, include_timestamps=include_timestamps))


@app.get("/sessions/{session_id}/audio")
def stream_session_audio(session_id: str, track: str = "primary") -> FileResponse:
    summary = db.get_session_summary(session_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    path_str = summary["audio_path"]
    if track == "mic" and summary.get("mic_audio_path"):
        path_str = summary["mic_audio_path"]
    elif track == "system" and summary.get("system_audio_path"):
        path_str = summary["system_audio_path"]

    audio_file = Path(path_str)
    if not audio_file.exists():
        raise HTTPException(status_code=404, detail="Archivo de audio no disponible en disco")
    return FileResponse(str(audio_file))


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> Dict[str, Any]:
    if not db.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return {"ok": True}


@app.post("/shutdown")
def shutdown() -> Dict[str, Any]:
    if sys.platform == "win32":
        def _graceful_win_exit() -> None:
            folder_watcher.stop()
            worker.stop()
            gpu_monitor.shutdown()
            os._exit(0)

        threading.Timer(0.15, _graceful_win_exit).start()
    else:
        os.kill(os.getpid(), signal.SIGTERM)
    return {"ok": True}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    ws_token = ws.query_params.get("token") or ws.headers.get("x-api-token")
    if not _is_valid_token(ws_token):
        await ws.close(code=1008)
        return
    await ws.accept()
    ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "gpu_stats", "data": gpu_monitor.snapshot()}))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_clients.discard(ws)
    except Exception:
        ws_clients.discard(ws)
