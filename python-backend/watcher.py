from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Set

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer


AUDIO_EXTENSIONS: Set[str] = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4", ".webm"}


class _AudioHandler(FileSystemEventHandler):
    def __init__(self, on_new_audio: Callable[[Path], None]) -> None:
        self.on_new_audio = on_new_audio
        self._seen: Set[str] = set()
        self._lock = threading.Lock()

    def _schedule_check(self, path_str: str) -> None:
        p = Path(path_str)
        if p.suffix.lower() not in AUDIO_EXTENSIONS:
            return
        with self._lock:
            if path_str in self._seen:
                return
            self._seen.add(path_str)

        def _wait_until_stable() -> None:
            try:
                last_size = -1
                for _ in range(30):
                    if not p.exists():
                        return
                    size = p.stat().st_size
                    if size > 0 and size == last_size:
                        break
                    last_size = size
                    time.sleep(0.5)
                if p.exists() and p.stat().st_size > 0:
                    self.on_new_audio(p)
            finally:
                with self._lock:
                    self._seen.discard(path_str)

        threading.Thread(target=_wait_until_stable, daemon=True).start()

    def on_created(self, event) -> None:
        if not event.is_directory:
            self._schedule_check(event.src_path)

    def on_moved(self, event) -> None:
        if not event.is_directory:
            self._schedule_check(event.dest_path)


class FolderWatcher:
    def __init__(self, on_new_audio: Callable[[Path], None]) -> None:
        self._on_new_audio = on_new_audio
        self._observer: Observer | None = None
        self._watched_dir: str = ""

    @property
    def active(self) -> bool:
        return self._observer is not None and self._observer.is_alive()

    def start(self, directory: str) -> None:
        target = Path(directory).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        if self.active and self._watched_dir == str(target):
            return
        self.stop()
        handler = _AudioHandler(self._on_new_audio)
        obs = Observer()
        obs.schedule(handler, str(target), recursive=False)
        obs.start()
        self._observer = obs
        self._watched_dir = str(target)

    def stop(self) -> None:
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=2)
            except Exception:
                pass
            self._observer = None
            self._watched_dir = ""
