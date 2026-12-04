from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict


def _format_ts_hhmmss(seconds: float) -> str:
    total = max(0, int(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def safe_filename(title: str) -> str:
    cleaned = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑüÜ.]", "", title).strip().rstrip(". ")
    if not cleaned:
        return "transcripcion"
    if cleaned.upper() in _WIN_RESERVED_NAMES:
        return f"_{cleaned}"
    return cleaned


def render_transcript(
    session: Dict[str, Any],
    fmt: str = "txt",
    include_timestamps: bool = False,
) -> str:
    speaker_map = {
        s["speaker_id"]: s["display_name"]
        for s in session.get("speakers", [])
    }
    segments = session.get("segments", [])

    if fmt == "txt":
        lines = []
        for seg in segments:
            name = speaker_map.get(seg["speaker_id"], seg["speaker_id"])
            text = seg["text"].strip()
            if include_timestamps:
                ts = _format_ts_hhmmss(seg["start_sec"])
                lines.append(f"[{ts}] [{name}]: {text}")
            else:
                lines.append(f"[{name}]: {text}")
        return "\n".join(lines) + ("\n" if lines else "")

    if fmt == "md":
        participants = ", ".join(dict.fromkeys(speaker_map.values())) or "Sin identificar"
        header = [
            f"# {session['title']}",
            "",
            f"- **Fecha:** {session['created_at'][:19].replace('T', ' ')}",
            f"- **Duración:** {_format_ts_hhmmss(session.get('duration_sec', 0))}",
            f"- **Participantes:** {participants}",
            "",
            "---",
            "",
        ]
        body = []
        last_speaker = None
        for seg in segments:
            name = speaker_map.get(seg["speaker_id"], seg["speaker_id"])
            ts = _format_ts_hhmmss(seg["start_sec"])
            text = seg["text"].strip()
            if name != last_speaker:
                body.append(f"### {name} `{ts}`")
                last_speaker = name
            body.append(f"{text}")
            body.append("")
        return "\n".join(header + body)

    if fmt == "srt":
        blocks = []
        for idx, seg in enumerate(segments, start=1):
            name = speaker_map.get(seg["speaker_id"], seg["speaker_id"])
            start = _format_srt_ts(seg["start_sec"])
            end = _format_srt_ts(seg["end_sec"])
            text = seg["text"].strip()
            blocks.append(f"{idx}\n{start} --> {end}\n[{name}]: {text}\n")
        return "\n".join(blocks)

    raise ValueError(f"Formato no soportado: {fmt}")


def export_to_directory(
    session: Dict[str, Any],
    output_dir: str,
    fmt: str = "txt",
    include_timestamps: bool = False,
) -> Path:
    target_dir = Path(output_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_filename(session["title"])
    out_path = target_dir / f"{stem}.{fmt}"
    content = render_transcript(session, fmt=fmt, include_timestamps=include_timestamps)
    out_path.write_text(content, encoding="utf-8")
    return out_path
