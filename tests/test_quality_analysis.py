"""Tests for clipping detection, silence detection, LUFS, stereo balance, and frequency bands."""

from __future__ import annotations

import numpy as np

from core.audio_loader import validate_and_load_audio
from core.schemas import ModuleStatus
from engines.quality_analysis import analyze_quality


def test_clipping_detection(temp_storage, clipped_wav: bytes):
    _, p = temp_storage.save_uploaded_bytes(clipped_wav, "wav")
    loaded = validate_and_load_audio(clipped_wav, "clipped.wav", p, "s_clip", config=temp_storage.config)
    q = analyze_quality(loaded.samples, loaded.sample_rate)

    assert q.status == ModuleStatus.COMPLETED
    assert q.clipping_detected is True
    assert q.clipped_sample_count > 100
    assert q.clipped_percentage > 1.0
    assert q.technical_quality_index < 90.0


def test_silence_detection_full_and_partial():
    sr = 22050
    # Full silence
    q_sil = analyze_quality(np.zeros(sr * 2, dtype=np.float32), sr)
    assert q_sil.silence_detected is True
    assert q_sil.silence_ratio >= 0.99
    assert q_sil.lufs_supported is False

    # 1.0s tone + 1.0s silence + 1.0s tone
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = (0.4 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    sil = np.zeros(sr, dtype=np.float32)
    combined = np.concatenate([tone, sil, tone])
    q_gap = analyze_quality(combined, sr)
    assert q_gap.silence_detected is True
    assert len(q_gap.silent_segments) >= 1
    assert 0.8 <= q_gap.silent_segments[0].duration_sec <= 1.15
    assert q_gap.lufs_supported is True
    assert q_gap.lufs_integrated is not None


def test_stereo_channel_balance_and_bands(temp_storage, stereo_imbalanced_wav: bytes):
    _, p = temp_storage.save_uploaded_bytes(stereo_imbalanced_wav, "wav")
    loaded = validate_and_load_audio(stereo_imbalanced_wav, "stereo.wav", p, "s_st", config=temp_storage.config)
    q = analyze_quality(loaded.samples, loaded.sample_rate)

    assert q.is_stereo is True
    assert q.left_rms_dbfs is not None and q.right_rms_dbfs is not None
    # Left is 0.6, Right is 0.15 -> ~ -12 dB difference (Left-dominant)
    assert q.channel_balance_db is not None
    assert abs(q.channel_balance_db - (-12.04)) < 0.5
    assert "Left-dominant" in q.channel_balance_label
    # 330 Hz tone sits in Midrange (250-4000 Hz)
    assert q.band_energy_pct["midrange"] > 85.0
