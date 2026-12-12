"""Synthetic audio fixtures generated deterministically via NumPy, SoundFile, and FFmpeg."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from core.config import AppConfig
from core.storage import SessionStorageManager


def make_wav_bytes(samples: np.ndarray, sr: int = 22050, subtype: str = "PCM_16") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def make_flac_bytes(samples: np.ndarray, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="FLAC")
    return buf.getvalue()


def transcode_via_ffmpeg(wav_bytes: bytes, target_ext: str) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.wav"
        out_path = Path(tmpdir) / f"out.{target_ext}"
        in_path.write_bytes(wav_bytes)
        codec_args = ["-c:a", "libmp3lame", "-b:a", "192k"] if target_ext == "mp3" else ["-c:a", "aac", "-b:a", "192k"]
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(in_path), *codec_args, str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists():
            pytest.skip(f"ffmpeg could not encode {target_ext}: {proc.stderr}")
        return out_path.read_bytes()


@pytest.fixture
def temp_storage(tmp_path: Path) -> SessionStorageManager:
    cfg = AppConfig(temp_storage_root=tmp_path / "sessions")
    return SessionStorageManager(session_id="test_session_01", config=cfg)


@pytest.fixture
def sine_440_wav() -> bytes:
    sr = 22050
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    y = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    return make_wav_bytes(y, sr=sr)


@pytest.fixture
def silence_wav() -> bytes:
    sr = 22050
    y = np.zeros(int(sr * 2.0), dtype=np.float32)
    return make_wav_bytes(y, sr=sr)


@pytest.fixture
def clipped_wav() -> bytes:
    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    y = np.clip(1.6 * np.sin(2.0 * np.pi * 220.0 * t), -1.0, 1.0).astype(np.float32)
    return make_wav_bytes(y, sr=sr, subtype="FLOAT")


@pytest.fixture
def stereo_imbalanced_wav() -> bytes:
    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    left = (0.6 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    right = (0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    stereo = np.stack([left, right], axis=1)
    return make_wav_bytes(stereo, sr=sr)


@pytest.fixture
def click_track_120bpm_wav() -> bytes:
    sr = 22050
    duration = 8.0
    y = np.zeros(int(sr * duration), dtype=np.float32)
    beat_interval = 0.5  # 120 BPM
    click_len = int(0.03 * sr)
    t_click = np.linspace(0, 0.03, click_len, endpoint=False)
    click = (0.8 * np.sin(2.0 * np.pi * 1000.0 * t_click) * np.exp(-t_click * 80.0)).astype(np.float32)
    pos = 0.25
    while pos + 0.03 < duration:
        idx = int(pos * sr)
        y[idx : idx + click_len] += click
        pos += beat_interval
    return make_wav_bytes(y, sr=sr)
