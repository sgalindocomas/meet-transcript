from __future__ import annotations

import json
import sqlite3
import threading
import uuid
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _default_db_file() -> Path:
    try:
        from config import DB_FILE

        return DB_FILE
    except Exception:
        if sys.platform.startswith("linux"):
            return Path.home() / ".local" / "share" / "meet-transcript" / "transcripts.db"
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return local / "meet-transcript" / "transcripts.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def merge_dual_track_segments(
    mic_segments: List[Dict[str, Any]],
    sys_segments: List[Dict[str, Any]],
    offset_ms: int = 0,
) -> List[Dict[str, Any]]:
    """Combine mic and system-track segments sorted chronologically, applying offset_ms to system track."""
    offset_sec = offset_ms / 1000.0
    combined: List[Dict[str, Any]] = []

    for seg in mic_segments:
        combined.append(
            {
                "start": max(0.0, float(seg["start"])),
                "end": max(0.0, float(seg["end"])),
                "speaker": seg.get("speaker") or "SPEAKER_LOCAL",
                "text": str(seg.get("text", "")).strip(),
                "source_track": "mic",
            }
        )

    for seg in sys_segments:
        start = max(0.0, float(seg["start"]) + offset_sec)
        end = max(start, float(seg["end"]) + offset_sec)
        combined.append(
            {
                "start": start,
                "end": end,
                "speaker": seg.get("speaker") or "SPEAKER_00",
                "text": str(seg.get("text", "")).strip(),
                "source_track": "system",
            }
        )

    combined.sort(key=lambda item: (item["start"], item["end"]))
    return [seg for seg in combined if seg["text"]]


class TranscriptDB:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        resolved = db_path if db_path is not None else _default_db_file()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(resolved), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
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
                    warning_message TEXT,
                    raw_mic_segments_json TEXT,
                    raw_sys_segments_json TEXT
                );

                CREATE TABLE IF NOT EXISTS segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    idx INTEGER NOT NULL,
                    start_sec REAL NOT NULL,
                    end_sec REAL NOT NULL,
                    speaker_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source_track TEXT DEFAULT 'single'
                );

                CREATE TABLE IF NOT EXISTS speakers (
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    speaker_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    color_idx INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (session_id, speaker_id)
                );

                CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id, idx);
                """
            )
            existing_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "warning_message" not in existing_cols:
                self._conn.execute("ALTER TABLE sessions ADD COLUMN warning_message TEXT")

    def create_session(
        self,
        title: str,
        mode: str,
        audio_path: str,
        language: str,
        model: str,
        mic_audio_path: Optional[str] = None,
        system_audio_path: Optional[str] = None,
        duration_sec: float = 0.0,
        status: str = "queued",
    ) -> Dict[str, Any]:
        session_id = uuid.uuid4().hex[:12]
        created_at = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    id, title, created_at, duration_sec, mode, audio_path,
                    mic_audio_path, system_audio_path, language, model, status, phase, progress
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    title,
                    created_at,
                    duration_sec,
                    mode,
                    audio_path,
                    mic_audio_path,
                    system_audio_path,
                    language,
                    model,
                    status,
                    status,
                    0.0,
                ),
            )
        return self.get_session_summary(session_id)  # type: ignore[return-value]

    def update_job_status(
        self,
        session_id: str,
        status: str,
        phase: Optional[str] = None,
        progress: Optional[float] = None,
        duration_sec: Optional[float] = None,
        error_message: Optional[str] = None,
        warning_message: Optional[str] = None,
    ) -> None:
        fields = ["status = ?"]
        values: List[Any] = [status]
        if phase is not None:
            fields.append("phase = ?")
            values.append(phase)
        if progress is not None:
            fields.append("progress = ?")
            values.append(progress)
        if duration_sec is not None:
            fields.append("duration_sec = ?")
            values.append(duration_sec)
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if warning_message is not None:
            fields.append("warning_message = ?")
            values.append(warning_message)
        values.append(session_id)

        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?",
                tuple(values),
            )

    def save_transcription_result(
        self,
        session_id: str,
        segments: List[Dict[str, Any]],
        duration_sec: float,
        raw_mic_segments: Optional[List[Dict[str, Any]]] = None,
        raw_sys_segments: Optional[List[Dict[str, Any]]] = None,
        local_speaker_name: str = "Salva",
        warning_message: Optional[str] = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM segments WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM speakers WHERE session_id = ?", (session_id,))

            seen_speakers: List[str] = []
            for idx, seg in enumerate(segments):
                spk = str(seg.get("speaker") or "SPEAKER_00")
                if spk not in seen_speakers:
                    seen_speakers.append(spk)
                self._conn.execute(
                    """
                    INSERT INTO segments (session_id, idx, start_sec, end_sec, speaker_id, text, source_track)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        idx,
                        float(seg["start"]),
                        float(seg["end"]),
                        spk,
                        str(seg["text"]).strip(),
                        str(seg.get("source_track") or "single"),
                    ),
                )

            for color_idx, spk in enumerate(seen_speakers):
                display = local_speaker_name if spk == local_speaker_name else spk
                self._conn.execute(
                    """
                    INSERT INTO speakers (session_id, speaker_id, display_name, color_idx)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_id, spk, display, color_idx % 8),
                )

            self._conn.execute(
                """
                UPDATE sessions
                SET duration_sec = ?,
                    status = 'done',
                    phase = 'done',
                    progress = 100.0,
                    error_message = NULL,
                    warning_message = ?,
                    raw_mic_segments_json = ?,
                    raw_sys_segments_json = ?
                WHERE id = ?
                """,
                (
                    duration_sec,
                    warning_message,
                    json.dumps(raw_mic_segments, ensure_ascii=False) if raw_mic_segments is not None else None,
                    json.dumps(raw_sys_segments, ensure_ascii=False) if raw_sys_segments is not None else None,
                    session_id,
                ),
            )

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.duration_sec, s.mode, s.audio_path,
                       s.language, s.model, s.status, s.phase, s.progress, s.offset_ms,
                       s.error_message, s.warning_message,
                       (SELECT COUNT(*) FROM segments g WHERE g.session_id = s.id) AS segment_count,
                       (SELECT COUNT(*) FROM speakers k WHERE k.session_id = s.id) AS speaker_count
                FROM sessions s
                ORDER BY s.created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.duration_sec, s.mode, s.audio_path,
                       s.mic_audio_path, s.system_audio_path, s.language, s.model, s.status,
                       s.phase, s.progress, s.offset_ms, s.error_message, s.warning_message
                FROM sessions s
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_session_detail(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            s_row = self._conn.execute(
                """
                SELECT id, title, created_at, duration_sec, mode, audio_path,
                       mic_audio_path, system_audio_path, language, model, status,
                       phase, progress, offset_ms, error_message, warning_message
                FROM sessions WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
            if not s_row:
                return None
            seg_rows = self._conn.execute(
                """
                SELECT id, idx, start_sec, end_sec, speaker_id, text, source_track
                FROM segments WHERE session_id = ?
                ORDER BY idx ASC
                """,
                (session_id,),
            ).fetchall()
            spk_rows = self._conn.execute(
                """
                SELECT speaker_id, display_name, color_idx
                FROM speakers WHERE session_id = ?
                ORDER BY rowid ASC
                """,
                (session_id,),
            ).fetchall()
            detail = dict(s_row)
            detail["segments"] = [dict(r) for r in seg_rows]
            detail["speakers"] = [dict(r) for r in spk_rows]
            return detail

    def rename_session(self, session_id: str, title: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (title.strip(), session_id))
            return cur.rowcount > 0

    def rename_speaker(self, session_id: str, speaker_id: str, display_name: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE speakers SET display_name = ? WHERE session_id = ? AND speaker_id = ?",
                (display_name.strip(), session_id, speaker_id),
            )
            return cur.rowcount > 0

    def merge_speakers(self, session_id: str, source_speaker_id: str, target_speaker_id: str) -> bool:
        if source_speaker_id == target_speaker_id:
            return True
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE segments SET speaker_id = ? WHERE session_id = ? AND speaker_id = ?",
                (target_speaker_id, session_id, source_speaker_id),
            )
            self._conn.execute(
                "DELETE FROM speakers WHERE session_id = ? AND speaker_id = ?",
                (session_id, source_speaker_id),
            )
            return True

    def reassign_segment_speaker(self, session_id: str, segment_id: int, speaker_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE segments SET speaker_id = ? WHERE id = ? AND session_id = ?",
                (speaker_id, segment_id, session_id),
            )
            if cur.rowcount == 0:
                return False
            exists = self._conn.execute(
                "SELECT 1 FROM speakers WHERE session_id = ? AND speaker_id = ?",
                (session_id, speaker_id),
            ).fetchone()
            if not exists:
                cnt = self._conn.execute(
                    "SELECT COUNT(*) FROM speakers WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
                self._conn.execute(
                    "INSERT INTO speakers (session_id, speaker_id, display_name, color_idx) VALUES (?, ?, ?, ?)",
                    (session_id, speaker_id, speaker_id, cnt % 8),
                )
            return True

    def update_segment_text(self, session_id: str, segment_id: int, text: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE segments SET text = ? WHERE id = ? AND session_id = ?",
                (text.strip(), segment_id, session_id),
            )
            return cur.rowcount > 0

    def apply_dual_offset(self, session_id: str, offset_ms: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT raw_mic_segments_json, raw_sys_segments_json FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if not row or not row["raw_mic_segments_json"] or not row["raw_sys_segments_json"]:
                return None

            mic_segs = json.loads(row["raw_mic_segments_json"])
            sys_segs = json.loads(row["raw_sys_segments_json"])
            merged = merge_dual_track_segments(mic_segs, sys_segs, offset_ms=offset_ms)

            self._conn.execute("DELETE FROM segments WHERE session_id = ?", (session_id,))
            for idx, seg in enumerate(merged):
                self._conn.execute(
                    """
                    INSERT INTO segments (session_id, idx, start_sec, end_sec, speaker_id, text, source_track)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        idx,
                        float(seg["start"]),
                        float(seg["end"]),
                        str(seg["speaker"]),
                        str(seg["text"]),
                        str(seg["source_track"]),
                    ),
                )
            self._conn.execute(
                "UPDATE sessions SET offset_ms = ? WHERE id = ?",
                (offset_ms, session_id),
            )
        return self.get_session_detail(session_id)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TranscriptDB":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0
