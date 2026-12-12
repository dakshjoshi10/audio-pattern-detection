"""Audio quality analysis engine: clipping, silence, dynamic range, LUFS, stereo balance, frequency bands."""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from scipy import signal as scipy_signal

from core.preprocessing import to_mono
from core.schemas import ModuleStatus, QualityAnalysisResult, SilentSegment


def _to_dbfs(linear_val: float, floor_db: float = -120.0) -> float:
    if linear_val <= 1e-10:
        return floor_db
    return float(max(floor_db, 20.0 * np.log10(linear_val)))


def analyze_quality(samples: np.ndarray, sr: int) -> QualityAnalysisResult:
    """Measure technical signal quality indicators on the original un-normalized audio."""
    arr = np.asarray(samples, dtype=np.float32)
    limitations: list[str] = []

    if arr.size == 0 or sr <= 0:
        return QualityAnalysisResult(
            status=ModuleStatus.FAILED,
            limitations=["Empty audio signal."],
        )

    mono = to_mono(arr)
    abs_arr = np.abs(arr)

    # 1. Peak, RMS, Crest factor
    peak_amp = float(np.max(abs_arr))
    peak_dbfs = _to_dbfs(peak_amp)
    rms_all = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    rms_dbfs = _to_dbfs(rms_all)
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs) if peak_amp > 1e-10 else 0.0

    # 2. Clipping detection (per-sample threshold >= 0.99 across any channel)
    clip_thresh = 0.99
    if arr.ndim == 2:
        clipped_frames = np.any(abs_arr >= clip_thresh, axis=1)
    else:
        clipped_frames = abs_arr >= clip_thresh
    clipped_count = int(np.sum(clipped_frames))
    total_frames = int(mono.shape[0])
    clipped_pct = (clipped_count / max(1, total_frames)) * 100.0
    clipping_detected = clipped_count > 0

    # 3. Silence detection (20 ms windows, RMS below -50 dBFS, merged >= 0.25s)
    win_samples = max(1, int(0.02 * sr))
    n_windows = max(1, total_frames // win_samples)
    trimmed = mono[: n_windows * win_samples]
    if n_windows >= 1 and trimmed.size > 0:
        frames = trimmed.reshape(n_windows, win_samples)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        frame_db = np.array([_to_dbfs(float(r)) for r in frame_rms])
    else:
        frame_db = np.array([rms_dbfs])

    silence_thresh_db = -50.0
    silent_mask = frame_db <= silence_thresh_db
    silence_ratio = float(np.mean(silent_mask)) if silent_mask.size else 0.0

    silent_segments: list[SilentSegment] = []
    min_seg_windows = max(1, int(0.25 / 0.02))
    in_seg = False
    seg_start = 0
    for idx, is_sil in enumerate(silent_mask):
        if is_sil and not in_seg:
            in_seg = True
            seg_start = idx
        elif not is_sil and in_seg:
            in_seg = False
            if idx - seg_start >= min_seg_windows:
                s_t = round(seg_start * (win_samples / sr), 3)
                e_t = round(idx * (win_samples / sr), 3)
                silent_segments.append(
                    SilentSegment(start_sec=s_t, end_sec=e_t, duration_sec=round(e_t - s_t, 3))
                )
    if in_seg and (len(silent_mask) - seg_start) >= min_seg_windows:
        s_t = round(seg_start * (win_samples / sr), 3)
        e_t = round(len(silent_mask) * (win_samples / sr), 3)
        silent_segments.append(
            SilentSegment(start_sec=s_t, end_sec=e_t, duration_sec=round(e_t - s_t, 3))
        )

    silence_detected = len(silent_segments) > 0 or silence_ratio >= 0.95

    # 4. Dynamic range across active windows (P95 - P10 of 200ms blocks)
    block_200ms = max(1, int(0.2 * sr))
    n_blocks = total_frames // block_200ms
    dynamic_range_db = 0.0
    if n_blocks >= 3:
        b_arr = mono[: n_blocks * block_200ms].reshape(n_blocks, block_200ms)
        b_rms = np.sqrt(np.mean(np.square(b_arr, dtype=np.float64), axis=1))
        b_db = np.array([_to_dbfs(float(r)) for r in b_rms])
        active_db = b_db[b_db > -60.0]
        if len(active_db) >= 3:
            dynamic_range_db = float(np.percentile(active_db, 95) - np.percentile(active_db, 10))
        else:
            dynamic_range_db = 0.0
    else:
        dynamic_range_db = crest_factor_db

    # 5. Integrated Loudness (LUFS) via pyloudnorm (ITU-R BS.1770-4)
    lufs_val = None
    lufs_supported = False
    duration_sec = total_frames / float(sr)
    if duration_sec >= 0.45 and peak_amp > 1e-8:
        try:
            meter = pyln.Meter(sr)
            lufs_raw = float(meter.integrated_loudness(arr.astype(np.float64)))
            if np.isfinite(lufs_raw):
                lufs_val = round(lufs_raw, 2)
                lufs_supported = True
            else:
                limitations.append("LUFS integrated loudness returned -inf (signal below gating threshold).")
        except Exception as exc:
            limitations.append(f"LUFS measurement unavailable: {exc}")
    else:
        limitations.append(
            "ITU-R BS.1770-4 integrated LUFS requires at least 0.45s of non-silent audio."
        )

    # 6. Stereo channel balance
    is_stereo = arr.ndim == 2 and arr.shape[1] >= 2
    left_rms_db = right_rms_db = balance_db = None
    balance_label = "Mono signal"
    if is_stereo:
        l_rms = float(np.sqrt(np.mean(np.square(arr[:, 0], dtype=np.float64))))
        r_rms = float(np.sqrt(np.mean(np.square(arr[:, 1], dtype=np.float64))))
        left_rms_db = round(_to_dbfs(l_rms), 2)
        right_rms_db = round(_to_dbfs(r_rms), 2)
        balance_db = round(right_rms_db - left_rms_db, 2)
        if abs(balance_db) <= 1.0:
            balance_label = f"Balanced ({balance_db:+.2f} dB)"
        elif balance_db > 1.0:
            balance_label = f"Right-dominant ({balance_db:+.2f} dB)"
        else:
            balance_label = f"Left-dominant ({balance_db:+.2f} dB)"

    # 7. Bass / Midrange / Treble spectral energy distribution
    nperseg = min(len(mono), 4096)
    freqs, psd = scipy_signal.welch(mono, fs=sr, nperseg=nperseg)
    bass_mask = (freqs >= 20.0) & (freqs < 250.0)
    mid_mask = (freqs >= 250.0) & (freqs < 4000.0)
    treble_mask = freqs >= 4000.0

    bass_pow = float(np.sum(psd[bass_mask]))
    mid_pow = float(np.sum(psd[mid_mask]))
    treble_pow = float(np.sum(psd[treble_mask]))
    total_pow = bass_pow + mid_pow + treble_pow

    if total_pow > 1e-16:
        band_pct = {
            "bass": round((bass_pow / total_pow) * 100.0, 2),
            "midrange": round((mid_pow / total_pow) * 100.0, 2),
            "treble": round((treble_pow / total_pow) * 100.0, 2),
        }
        band_db = {
            "bass": round(10.0 * np.log10(max(bass_pow / total_pow, 1e-12)), 2),
            "midrange": round(10.0 * np.log10(max(mid_pow / total_pow, 1e-12)), 2),
            "treble": round(10.0 * np.log10(max(treble_pow / total_pow, 1e-12)), 2),
        }
    else:
        band_pct = {"bass": 0.0, "midrange": 0.0, "treble": 0.0}
        band_db = {"bass": -120.0, "midrange": -120.0, "treble": -120.0}

    # 8. Transparent Technical Quality Index (0–100) — strictly technical, NOT artistic quality
    score = 100.0
    reasons: list[str] = []
    if clipping_detected:
        clip_penalty = min(45.0, 10.0 + clipped_pct * 8.0)
        score -= clip_penalty
        reasons.append(f"-{clip_penalty:.1f} for clipping ({clipped_pct:.3f}% samples >= {clip_thresh})")
    if silence_ratio > 0.25:
        sil_penalty = min(35.0, (silence_ratio - 0.25) * 45.0)
        score -= sil_penalty
        reasons.append(f"-{sil_penalty:.1f} for high silence ratio ({silence_ratio * 100:.1f}%)")
    if peak_dbfs < -24.0:
        low_level_penalty = min(25.0, (-24.0 - peak_dbfs) * 0.6)
        score -= low_level_penalty
        reasons.append(f"-{low_level_penalty:.1f} for very low peak level ({peak_dbfs:.1f} dBFS)")
    if is_stereo and balance_db is not None and abs(balance_db) > 4.0:
        bal_penalty = min(10.0, (abs(balance_db) - 4.0) * 1.5)
        score -= bal_penalty
        reasons.append(f"-{bal_penalty:.1f} for stereo channel imbalance ({balance_db:+.2f} dB)")

    score = round(max(0.0, min(100.0, score)), 1)
    formula_desc = (
        "Technical Quality Index starts at 100 and deducts deterministic penalties for sample clipping "
        "(>=0.99 FS), excessive silence (>25% of duration below -50 dBFS), extremely low peak headroom "
        "(<-24 dBFS), and severe stereo imbalance (>4 dB). It measures technical signal integrity only, "
        "not musical or artistic quality."
    )
    explanation = (
        "No major technical signal issues penalized."
        if not reasons
        else "Penalties applied: " + "; ".join(reasons) + "."
    )

    limitations.append(
        "Technical quality indicators describe digital signal properties only and do not evaluate musical performance or artistic merit."
    )

    return QualityAnalysisResult(
        status=ModuleStatus.COMPLETED,
        peak_amplitude=round(peak_amp, 6),
        peak_dbfs=round(peak_dbfs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        crest_factor_db=round(crest_factor_db, 2),
        dynamic_range_db=round(dynamic_range_db, 2),
        lufs_integrated=lufs_val,
        lufs_supported=lufs_supported,
        clipping_detected=clipping_detected,
        clipped_sample_count=clipped_count,
        clipped_percentage=round(clipped_pct, 4),
        clipping_threshold=clip_thresh,
        silence_detected=silence_detected,
        silence_ratio=round(silence_ratio, 4),
        silent_segments=silent_segments,
        is_stereo=is_stereo,
        left_rms_dbfs=left_rms_db,
        right_rms_dbfs=right_rms_db,
        channel_balance_db=balance_db,
        channel_balance_label=balance_label,
        band_energy_pct=band_pct,
        band_energy_db=band_db,
        technical_quality_index=score,
        technical_quality_explanation=explanation,
        score_formula_description=formula_desc,
        limitations=limitations,
    )
