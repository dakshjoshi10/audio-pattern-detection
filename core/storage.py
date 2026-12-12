"""Isolated temporary storage and deletion controls for uploaded audio and separated stems."""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from core.config import AppConfig, get_config


class SessionStorageManager:
    """Manages per-session isolated temporary directories, stems, and file deletion."""

    def __init__(self, session_id: str, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()
        self.session_id = self._sanitize_id(session_id)
        self.session_dir = self.config.temp_storage_root / self.session_id
        self.stems_root = self.session_dir / "stems"
        self.session_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sanitize_id(raw_id: str) -> str:
        cleaned = "".join(c for c in raw_id if c.isalnum() or c in "-_")
        return cleaned or uuid.uuid4().hex

    def save_uploaded_bytes(self, content: bytes, extension: str) -> tuple[str, Path]:
        """Store uploaded audio under a server-generated opaque filename."""
        self.session_dir.mkdir(parents=True, exist_ok=True)
        ext = extension.lower().lstrip(".")
        stored_filename = f"{uuid.uuid4().hex}.{ext}"
        target_path = (self.session_dir / stored_filename).resolve()
        if self.session_dir.resolve() not in target_path.parents:
            raise ValueError("Resolved path escaped session storage boundary.")
        target_path.write_bytes(content)
        return stored_filename, target_path

    def save_stem_wav(
        self,
        song_id: str,
        stem_name: str,
        samples: np.ndarray,
        sample_rate: int,
    ) -> tuple[str, Path]:
        """Store a separated WAV stem inside an isolated song_id folder in this session."""
        safe_song = self._sanitize_id(song_id)
        safe_stem = self._sanitize_id(stem_name)
        song_stem_dir = (self.stems_root / safe_song).resolve()
        if self.session_dir.resolve() not in song_stem_dir.parents:
            raise ValueError("Stem directory escaped session storage boundary.")
        song_stem_dir.mkdir(parents=True, exist_ok=True)

        rel_key = f"{safe_song}/{safe_stem}.wav"
        target_path = (song_stem_dir / f"{safe_stem}.wav").resolve()
        if song_stem_dir not in target_path.parents:
            raise ValueError("Stem file path escaped song stem boundary.")

        arr = np.asarray(samples, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        # Ensure shape (n_frames, n_channels) for soundfile
        if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > 8:
            arr = arr.T
        sf.write(str(target_path), arr, int(sample_rate), format="WAV", subtype="PCM_16")
        return rel_key, target_path

    def get_file_path(self, stored_filename: str) -> Optional[Path]:
        """Return safe resolved path if it exists inside this session directory."""
        safe_name = Path(stored_filename).name
        candidate = (self.session_dir / safe_name).resolve()
        if self.session_dir.resolve() not in candidate.parents:
            return None
        return candidate if candidate.exists() else None

    def get_stem_path(self, stored_stem_key: str) -> Optional[Path]:
        """Return safe resolved stem path inside this session's stems folder."""
        candidate = (self.stems_root / stored_stem_key).resolve()
        if self.stems_root.resolve() not in candidate.parents:
            return None
        return candidate if candidate.exists() else None

    def delete_song_stems(self, song_id: str) -> int:
        """Delete all separated stem files for a specific song_id."""
        safe_song = self._sanitize_id(song_id)
        song_stem_dir = (self.stems_root / safe_song).resolve()
        if self.stems_root.resolve() not in song_stem_dir.parents or not song_stem_dir.exists():
            return 0
        count = sum(1 for p in song_stem_dir.rglob("*") if p.is_file())
        shutil.rmtree(song_stem_dir, ignore_errors=True)
        return count

    def delete_file(self, stored_filename: str, song_id: Optional[str] = None) -> bool:
        """Delete a stored audio file and optionally its separated stem directory."""
        deleted = False
        path = self.get_file_path(stored_filename)
        if path and path.exists():
            path.unlink()
            deleted = True
        if song_id:
            if self.delete_song_stems(song_id) > 0:
                deleted = True
        return deleted

    def clear_session(self) -> int:
        """Delete all audio files and stems in the current session directory."""
        if not self.session_dir.exists():
            return 0
        count = sum(1 for p in self.session_dir.rglob("*") if p.is_file())
        shutil.rmtree(self.session_dir, ignore_errors=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        return count

    def cleanup_expired_sessions(self) -> int:
        """Remove stale session directories older than temp_session_ttl_sec."""
        root = self.config.temp_storage_root
        if not root.exists():
            return 0
        now = time.time()
        removed = 0
        for child in root.iterdir():
            if not child.is_dir():
                continue
            if child.name == self.session_id:
                continue
            age = now - child.stat().st_mtime
            if age > self.config.temp_session_ttl_sec:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed
