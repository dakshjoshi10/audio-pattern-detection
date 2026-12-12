"""Tests for FFT frequency estimation, spectral features, MFCC, and chroma."""

from __future__ import annotations

import numpy as np

from core.schemas import ModuleStatus
from engines.signal_analysis import analyze_signal


def test_fft_frequency_estimation_440hz():
    sr = 22050
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    y = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    res = analyze_signal(y, sr)
    assert res.status == ModuleStatus.COMPLETED
    assert len(res.dominant_frequencies) >= 1
    peak_hz = res.dominant_frequencies[0]["frequency_hz"]
    assert abs(peak_hz - 440.0) < 2.5
    assert "Low-Midrange" in res.dominant_region_summary
    assert len(res.mfcc_mean) == 13
    assert len(res.chroma_mean) == 12
    assert res.rms_mean > 0.35
    assert 400.0 <= res.spectral_centroid_mean_hz <= 480.0


def test_signal_analysis_handles_silence():
    sr = 22050
    y = np.zeros(sr, dtype=np.float32)
    res = analyze_signal(y, sr)
    assert res.status == ModuleStatus.COMPLETED
    assert res.rms_mean == 0.0
    assert len(res.warnings) >= 1
