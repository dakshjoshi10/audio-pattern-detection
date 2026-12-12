"""Secure audio validation, magic-byte inspection, decoding, and metadata extraction."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from core.config import AppConfig, get_config
from core.schemas import AudioMetadata


class AudioValidationError(Exception):
    """Raised when uploaded audio fails format, size, duration, or integrity checks."""


class AudioDecodingError(Exception):
    """Raised when audio content is corrupted or cannot be decoded safely."""


@dataclass
class LoadedAudio:
    """In-memory decoded audio bundle with original-channel and metadata details."""

    samples: np.ndarray  # shape: (n_samples,) for mono or (n_samples, n_channels)
    sample_rate: int
    channels: int
    duration_sec: float
    metadata: AudioMetadata


_BIT_DEPTH_MAP = {
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "PCM_U8": 8,
    "PCM_S8": 8,
    "FLOAT": 32,
    "DOUBLE": 64,
}


def inspect_magic_bytes(data: bytes, declared_ext: str) -> str:
    """Validate file signature bytes against declared audio format.

    Returns normalized format string if valid; raises AudioValidationError otherwise.
    """
    ext = declared_ext.lower().lstrip(".")
    if len(data) < 12:
        raise AudioValidationError("File is too small to be a valid audio recording.")

    head = data[:16]
    is_wav = head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    is_flac = head[:4] == b"fLaC"
    is_id3_mp3 = head[:3] == b"ID3"
    is_raw_mp3 = head[0] == 0xFF and (head[1] & 0xE0) == 0xE0
    is_mp4_m4a = head[4:8] == b"ftyp"

    detected: Optional[str] = None
    if is_wav:
        detected = "wav"
    elif is_flac:
        detected = "flac"
    elif is_id3_mp3 or is_raw_mp3:
        detected = "mp3"
    elif is_mp4_m4a:
        detected = "m4a"

    if detected is None:
        raise AudioValidationError(
            "Unrecognized or invalid audio file signature. "
            "Only valid MP3, WAV, FLAC, and M4A audio files are accepted."
        )

    if ext and detected != ext:
        raise AudioValidationError(
            f"File content signature ('{detected}') does not match file extension '.{ext}'."
        )
    return detected


def probe_with_ffprobe(file_path: Path) -> dict:
    """Extract stream & format metadata via ffprobe when available."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {}
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=15, check=False
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        return json.loads(proc.stdout)
    except Exception:
        return {}


def _decode_with_ffmpeg(file_path: Path, max_duration_sec: int) -> tuple[np.ndarray, int]:
    """Decode audio via FFmpeg into a temporary 32-bit float WAV and load it."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioDecodingError(
            "FFmpeg is not installed or not accessible on PATH for decoding this format."
        )

    with tempfile.TemporaryDirectory(prefix="apd_dec_") as tmpdir:
        out_wav = Path(tmpdir) / "decoded.wav"
        # Cap decode duration slightly above max_duration_sec to protect against decompression bombs
        decode_limit = max_duration_sec + 5
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(file_path),
            "-vn",
            "-t",
            str(decode_limit),
            "-acodec",
            "pcm_f32le",
            str(out_wav),
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=45, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioDecodingError("Audio decoding timed out.") from exc

        if proc.returncode != 0 or not out_wav.exists():
            err_detail = (proc.stderr or "").strip()
            raise AudioDecodingError(
                f"Failed to decode audio stream cleanly. {err_detail[:200]}"
            )
        try:
            samples, sr = sf.read(str(out_wav), dtype="float32", always_2d=False)
        except Exception as exc:
            raise AudioDecodingError(f"Decoded WAV could not be read: {exc}") from exc
        return np.asarray(samples, dtype=np.float32), int(sr)


def validate_and_load_audio(
    file_bytes: bytes,
    original_filename: str,
    stored_path: Path,
    song_id: str,
    title: Optional[str] = None,
    rights_confirmed: bool = False,
    config: Optional[AppConfig] = None,
) -> LoadedAudio:
    """Validate uploaded bytes, decode audio safely, and build AudioMetadata."""
    cfg = config or get_config()

    if not file_bytes:
        raise AudioValidationError("Uploaded file is empty.")

    if len(file_bytes) > cfg.max_upload_size_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise AudioValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the configured limit of {cfg.max_upload_size_mb} MB."
        )

    ext = Path(original_filename).suffix.lower().lstrip(".")
    if ext not in cfg.supported_formats:
        raise AudioValidationError(
            f"Unsupported extension '.{ext}'. Supported formats: {', '.join(cfg.supported_formats).upper()}."
        )

    detected_fmt = inspect_magic_bytes(file_bytes, ext)
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    mime_guess, _ = mimetypes.guess_type(original_filename)
    mime_type = mime_guess or f"audio/{detected_fmt}"

    probe_info = probe_with_ffprobe(stored_path)
    audio_streams = [
        s for s in probe_info.get("streams", []) if s.get("codec_type") == "audio"
    ]
    if probe_info and not audio_streams:
        raise AudioValidationError("No audio stream found inside the uploaded media file.")

    # Quick pre-decode duration check from ffprobe if available
    probe_format = probe_info.get("format", {})
    if "duration" in probe_format:
        try:
            probed_dur = float(probe_format["duration"])
            if probed_dur > cfg.max_audio_duration_sec:
                raise AudioValidationError(
                    f"Audio duration ({probed_dur:.1f}s) exceeds the configured limit of {cfg.max_audio_duration_sec}s."
                )
        except (TypeError, ValueError):
            pass

    decoder_used = "soundfile"
    bit_depth: Optional[int] = None
    codec_name: Optional[str] = (
        audio_streams[0].get("codec_name") if audio_streams else None
    )

    if detected_fmt in {"wav", "flac"}:
        try:
            info = sf.info(str(stored_path))
            bit_depth = _BIT_DEPTH_MAP.get(info.subtype)
            if not codec_name:
                codec_name = info.subtype
            if info.duration > cfg.max_audio_duration_sec:
                raise AudioValidationError(
                    f"Audio duration ({info.duration:.1f}s) exceeds the configured limit of {cfg.max_audio_duration_sec}s."
                )
            samples, sample_rate = sf.read(str(stored_path), dtype="float32", always_2d=False)
            samples = np.asarray(samples, dtype=np.float32)
        except AudioValidationError:
            raise
        except Exception:
            decoder_used = "ffmpeg"
            samples, sample_rate = _decode_with_ffmpeg(stored_path, cfg.max_audio_duration_sec)
    else:
        decoder_used = "ffmpeg"
        samples, sample_rate = _decode_with_ffmpeg(stored_path, cfg.max_audio_duration_sec)

    if samples.size == 0:
        raise AudioDecodingError("Decoded audio contains zero samples.")

    if not np.all(np.isfinite(samples)):
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)

    if samples.ndim == 1:
        channels = 1
        n_frames = samples.shape[0]
    elif samples.ndim == 2:
        channels = samples.shape[1]
        n_frames = samples.shape[0]
    else:
        raise AudioDecodingError(f"Unsupported audio tensor dimensions: {samples.ndim}")

    if sample_rate <= 0:
        raise AudioDecodingError(f"Invalid decoded sample rate: {sample_rate}")

    duration_sec = float(n_frames) / float(sample_rate)
    if duration_sec <= 0.05:
        raise AudioValidationError("Audio duration is too short (< 0.05s) for reliable analysis.")
    if duration_sec > cfg.max_audio_duration_sec:
        raise AudioValidationError(
            f"Audio duration ({duration_sec:.1f}s) exceeds the configured limit of {cfg.max_audio_duration_sec}s."
        )

    if bit_depth is None and audio_streams:
        raw_bps = audio_streams[0].get("bits_per_raw_sample") or audio_streams[0].get("bits_per_sample")
        if raw_bps:
            try:
                val = int(raw_bps)
                if val > 0:
                    bit_depth = val
            except (TypeError, ValueError):
                pass

    clean_title = (title or Path(original_filename).stem).strip() or "Untitled Track"
    metadata = AudioMetadata(
        song_id=song_id,
        title=clean_title,
        original_filename=Path(original_filename).name,
        stored_filename=stored_path.name,
        format=detected_fmt,
        mime_type=mime_type,
        file_size_bytes=len(file_bytes),
        duration_sec=round(duration_sec, 4),
        sample_rate=int(sample_rate),
        channels=int(channels),
        bit_depth=bit_depth,
        codec=codec_name or detected_fmt,
        decoder_used=decoder_used,
        sha256=sha256,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        rights_confirmed=rights_confirmed,
    )

    return LoadedAudio(
        samples=samples,
        sample_rate=int(sample_rate),
        channels=int(channels),
        duration_sec=duration_sec,
        metadata=metadata,
    )
