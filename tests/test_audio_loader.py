"""Tests for audio validation, format decoding (WAV/FLAC/MP3/M4A), limits, and corrupted files."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from core.audio_loader import AudioDecodingError, AudioValidationError, validate_and_load_audio
from core.config import AppConfig
from tests.conftest import make_flac_bytes, make_wav_bytes, transcode_via_ffmpeg


def test_load_wav_and_metadata(temp_storage, sine_440_wav: bytes):
    _, stored_path = temp_storage.save_uploaded_bytes(sine_440_wav, "wav")
    loaded = validate_and_load_audio(
        file_bytes=sine_440_wav,
        original_filename="tone_440.wav",
        stored_path=stored_path,
        song_id="song_wav_1",
        rights_confirmed=True,
        config=temp_storage.config,
    )
    assert loaded.metadata.format == "wav"
    assert loaded.sample_rate == 22050
    assert loaded.channels == 1
    assert loaded.metadata.bit_depth == 16
    assert abs(loaded.duration_sec - 2.0) < 0.02
    assert len(loaded.metadata.sha256) == 64


def test_load_flac_mp3_and_m4a(temp_storage, sine_440_wav: bytes):
    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    y = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    flac_bytes = make_flac_bytes(y, sr=sr)
    _, flac_path = temp_storage.save_uploaded_bytes(flac_bytes, "flac")
    loaded_flac = validate_and_load_audio(flac_bytes, "track.flac", flac_path, "s_flac", config=temp_storage.config)
    assert loaded_flac.metadata.format == "flac"
    assert abs(loaded_flac.duration_sec - 1.5) < 0.05

    mp3_bytes = transcode_via_ffmpeg(sine_440_wav, "mp3")
    _, mp3_path = temp_storage.save_uploaded_bytes(mp3_bytes, "mp3")
    loaded_mp3 = validate_and_load_audio(mp3_bytes, "track.mp3", mp3_path, "s_mp3", config=temp_storage.config)
    assert loaded_mp3.metadata.format == "mp3"
    assert loaded_mp3.metadata.decoder_used == "ffmpeg"

    m4a_bytes = transcode_via_ffmpeg(sine_440_wav, "m4a")
    _, m4a_path = temp_storage.save_uploaded_bytes(m4a_bytes, "m4a")
    loaded_m4a = validate_and_load_audio(m4a_bytes, "track.m4a", m4a_path, "s_m4a", config=temp_storage.config)
    assert loaded_m4a.metadata.format == "m4a"
    assert loaded_m4a.metadata.decoder_used == "ffmpeg"


def test_reject_spoofed_extension_and_corrupted_file(temp_storage, sine_440_wav: bytes):
    # WAV bytes renamed as .mp3 -> magic-byte mismatch rejected
    _, p1 = temp_storage.save_uploaded_bytes(sine_440_wav, "mp3")
    with pytest.raises(AudioValidationError):
        validate_and_load_audio(sine_440_wav, "fake.mp3", p1, "s_bad_1", config=temp_storage.config)

    # Corrupted random bytes -> rejected
    bad_bytes = b"NOT_AN_AUDIO_FILE_RANDOM_BYTES_1234567890"
    _, p2 = temp_storage.save_uploaded_bytes(bad_bytes, "wav")
    with pytest.raises((AudioValidationError, AudioDecodingError)):
        validate_and_load_audio(bad_bytes, "corrupt.wav", p2, "s_bad_2", config=temp_storage.config)

    # Truncated RIFF header -> decoding error
    trunc_wav = sine_440_wav[:40]
    _, p3 = temp_storage.save_uploaded_bytes(trunc_wav, "wav")
    with pytest.raises((AudioValidationError, AudioDecodingError)):
        validate_and_load_audio(trunc_wav, "truncated.wav", p3, "s_bad_3", config=temp_storage.config)


def test_upload_size_and_duration_limits(tmp_path: Path, sine_440_wav: bytes):
    # Test size limit (1 MB limit, 2 MB fake payload)
    small_cfg = AppConfig(max_upload_size_mb=1, max_audio_duration_sec=1, temp_storage_root=tmp_path)
    # 2.0s sine_440_wav exceeds 1s duration limit
    p = tmp_path / "dur_test.wav"
    p.write_bytes(sine_440_wav)
    with pytest.raises(AudioValidationError, match="duration"):
        validate_and_load_audio(sine_440_wav, "dur_test.wav", p, "s_lim_1", config=small_cfg)

    # Exceed size limit
    oversized = b"RIFF" + b"\x00" * (1024 * 1024 + 500)
    with pytest.raises(AudioValidationError, match="size"):
        validate_and_load_audio(oversized, "big.wav", p, "s_lim_2", config=small_cfg)
