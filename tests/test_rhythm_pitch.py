"""Tests for BPM estimation, onset detection, pYIN F0 pitch, and musical key ambiguity."""

from __future__ import annotations

import numpy as np

from core.audio_loader import validate_and_load_audio
from core.preprocessing import prepare_analysis_mono
from core.schemas import ModuleStatus
from engines.pitch_analysis import analyze_pitch
from engines.rhythm_analysis import analyze_rhythm


def test_bpm_estimation_on_120bpm_click_track(temp_storage, click_track_120bpm_wav: bytes):
    _, p = temp_storage.save_uploaded_bytes(click_track_120bpm_wav, "wav")
    loaded = validate_and_load_audio(click_track_120bpm_wav, "clicks.wav", p, "s_clk", config=temp_storage.config)
    y_mono, sr = prepare_analysis_mono(loaded.samples, loaded.sample_rate)

    res = analyze_rhythm(y_mono, sr)
    assert res.status == ModuleStatus.COMPLETED
    assert res.bpm is not None
    # Allow exact 120 BPM or octave multiples (60 / 240) within 3%
    is_120_family = (
        abs(res.bpm - 120.0) <= 4.0
        or abs(res.bpm - 60.0) <= 2.5
        or abs(res.bpm - 240.0) <= 6.0
    )
    assert is_120_family
    assert res.beat_count >= 6
    assert len(res.onset_times_sec) >= 8


def test_rhythm_unable_to_determine_on_silence():
    sr = 22050
    y = np.zeros(sr * 2, dtype=np.float32)
    res = analyze_rhythm(y, sr)
    assert res.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert res.bpm is None
    assert res.is_ambiguous is True


def test_pyin_pitch_and_key_ambiguity_on_440hz_sine():
    sr = 22050
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    y = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    res = analyze_pitch(y, sr)
    assert res.f0_median_hz is not None
    assert abs(res.f0_median_hz - 440.0) < 3.0
    assert res.voiced_ratio > 0.7
    # Pure single-pitch sine wave must flag key ambiguity rather than faking a definite major/minor key
    assert res.key_ambiguity is True


def test_key_estimation_on_c_major_chord():
    sr = 22050
    t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
    # C major triad + octave: C4 (261.63), E4 (329.63), G4 (392.00), C5 (523.25)
    y = (
        0.3 * np.sin(2 * np.pi * 261.63 * t)
        + 0.25 * np.sin(2 * np.pi * 329.63 * t)
        + 0.25 * np.sin(2 * np.pi * 392.00 * t)
        + 0.2 * np.sin(2 * np.pi * 523.25 * t)
    ).astype(np.float32)

    res = analyze_pitch(y, sr)
    assert res.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    assert "C" in res.estimated_key
