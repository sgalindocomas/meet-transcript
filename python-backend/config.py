from __future__ import annotations

import getpass
import json
import os
import sys
from pathlib import Path
from typing import Literal, Optional
from pydantic import BaseModel, Field


def _resolve_app_dirs() -> tuple[Path, Path]:
    # Preserve exact XDG paths on Linux so existing installations work identically.
    if sys.platform.startswith("linux"):
        return (
            Path.home() / ".config" / "meet-transcript",
            Path.home() / ".local" / "share" / "meet-transcript",
        )
    try:
        from platformdirs import user_config_dir, user_data_dir

        return (
            Path(user_config_dir("meet-transcript", appauthor=False, roaming=True)),
            Path(user_data_dir("meet-transcript", appauthor=False)),
        )
    except Exception:
        roaming = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return roaming / "meet-transcript", local / "meet-transcript"


CONFIG_DIR, DATA_DIR = _resolve_app_dirs()
SETTINGS_FILE = CONFIG_DIR / "settings.json"
DB_FILE = DATA_DIR / "transcripts.db"
MODELS_DIR = DATA_DIR / "models"


def _default_python_executable() -> str:
    if sys.executable:
        return sys.executable
    if sys.platform == "win32":
        return str(Path.home() / "miniconda3" / "envs" / "whisperx" / "python.exe")
    return str(Path.home() / "miniconda3" / "envs" / "whisperx" / "bin" / "python")


def _default_speaker_name() -> str:
    try:
        user = getpass.getuser().strip()
        if user:
            return user.capitalize()
    except Exception:
        pass
    return "Local"


class AppSettings(BaseModel):
    conda_python: str = Field(default_factory=_default_python_executable)
    input_dir: str = Field(default_factory=lambda: str(Path.home() / "Reuniones"))
    processed_dir: str = Field(default_factory=lambda: str(Path.home() / "Reuniones" / "Procesados"))
    output_dir: str = Field(default_factory=lambda: str(Path.home() / "Reuniones" / "Transcripciones"))
    recordings_dir: str = Field(default_factory=lambda: str(Path.home() / "Reuniones" / "Grabaciones"))
    model: str = "auto"
    language: str = "es"
    batch_size: int = Field(default=0, ge=0, le=32)  # 0 = auto based on hardware
    compute_type: str = "auto"
    hf_token: str = ""
    local_speaker_name: str = Field(default_factory=_default_speaker_name)
    watch_folder: bool = False
    auto_export_txt: bool = True
    txt_include_timestamps: bool = False
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    onboarding_completed: bool = False
    stt_provider: Literal["whisperx"] = "whisperx"
    diarization_provider: Literal["sherpa_onnx", "pyannote", "none"] = "sherpa_onnx"
    sherpa_clustering_threshold: float = Field(default=0.5, ge=0.1, le=1.5)


def ensure_dirs(settings: AppSettings) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for folder in (
        settings.input_dir,
        settings.processed_dir,
        settings.output_dir,
        settings.recordings_dir,
    ):
        if folder:
            Path(folder).expanduser().mkdir(parents=True, exist_ok=True)


def load_settings() -> AppSettings:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SETTINGS_FILE.exists():
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("settings.json root must be a JSON object")
            needs_migration = (
                "diarization_provider" not in raw
                or raw.get("diarization_provider") is None
            )
            clean_raw = {
                k: v
                for k, v in raw.items()
                if not (k == "diarization_provider" and v is None)
            }
            settings = AppSettings(**clean_raw)
            if needs_migration:
                settings.diarization_provider = (
                    "pyannote" if resolve_hf_token(settings) else "sherpa_onnx"
                )
            ensure_dirs(settings)
            return settings
        except Exception:
            pass
    settings = AppSettings()
    ensure_dirs(settings)
    save_settings(settings)
    return settings


def save_settings(settings: AppSettings) -> AppSettings:
    ensure_dirs(settings)
    SETTINGS_FILE.write_text(
        settings.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if os.name == "posix":
        try:
            os.chmod(SETTINGS_FILE, 0o600)
        except OSError:
            pass
    return settings


def resolve_hf_token(settings: AppSettings) -> str:
    """Resolve HF token from app settings, env vars, or HuggingFace local cache."""
    if settings.hf_token.strip():
        return settings.hf_token.strip()
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.exists():
        val = cached.read_text(encoding="utf-8").strip()
        if val:
            return val
    return ""
