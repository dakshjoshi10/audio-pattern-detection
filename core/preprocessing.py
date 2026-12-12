"""Audio preprocessing utilities shared by signal, rhythm, pitch, and quality engines."""

from __future__ import annotations

import librosa
import numpy as np


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel (n_samples, n_channels) audio to 1D float32."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return np.ascontiguousarray(arr)
    if arr.ndim == 2:
        return np.ascontiguousarray(np.mean(arr, axis=1, dtype=np.float32))
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def prepare_analysis_mono(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int = 22050,
) -> tuple[np.ndarray, int]:
    """Produce a contiguous mono float32 signal at target_sr for feature extraction."""
    mono = to_mono(samples)
    if orig_sr == target_sr or mono.size == 0:
        return mono, orig_sr
    resampled = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
    return np.ascontiguousarray(resampled, dtype=np.float32), target_sr


def downsample_1d(values: np.ndarray, times: np.ndarray, max_points: int = 1500) -> tuple[list[float], list[float]]:
    """Downsample 1D series for responsive plotting using peak-preserving buckets when long."""
    n = len(values)
    if n == 0:
        return [], []
    if n <= max_points:
        return [round(float(t), 5) for t in times], [round(float(v), 6) for v in values]

    bucket_count = max_points // 2
    edges = np.linspace(0, n, bucket_count + 1, dtype=int)
    out_t: list[float] = []
    out_v: list[float] = []
    for i in range(bucket_count):
        start, end = int(edges[i]), int(edges[i + 1])
        if end <= start:
            continue
        seg = values[start:end]
        seg_t = times[start:end]
        idx_min = int(np.argmin(seg))
        idx_max = int(np.argmax(seg))
        if idx_min <= idx_max:
            out_t.extend([round(float(seg_t[idx_min]), 5), round(float(seg_t[idx_max]), 5)])
            out_v.extend([round(float(seg[idx_min]), 6), round(float(seg[idx_max]), 6)])
        else:
            out_t.extend([round(float(seg_t[idx_max]), 5), round(float(seg_t[idx_min]), 5)])
            out_v.extend([round(float(seg[idx_max]), 6), round(float(seg[idx_min]), 6)])
    return out_t, out_v


def downsample_2d_matrix(
    matrix: np.ndarray,
    times: np.ndarray,
    max_cols: int = 240,
) -> tuple[list[list[float]], list[float]]:
    """Downsample time axis of a 2D feature matrix (rows x cols) cleanly."""
    if matrix.size == 0 or matrix.shape[1] == 0:
        return [], []
    n_cols = matrix.shape[1]
    if n_cols <= max_cols:
        return (
            [[round(float(x), 4) for x in row] for row in matrix],
            [round(float(t), 4) for t in times],
        )
    idx = np.linspace(0, n_cols - 1, max_cols, dtype=int)
    sub_m = matrix[:, idx]
    sub_t = times[idx]
    return (
        [[round(float(x), 4) for x in row] for row in sub_m],
        [round(float(t), 4) for t in sub_t],
    )
