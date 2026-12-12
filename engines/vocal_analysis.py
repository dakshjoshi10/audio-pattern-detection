"""Phase 4 Vocal Activity, Pitch Contour, Vibrato & Balance Intelligence Engine."""

from __future__ import annotations

import time
from typing import Any, Optional

import librosa
import numpy as np
import pyloudnorm as pyln
from scipy.signal import medfilt

from core.preprocessing import downsample_1d
from core.schemas import (
    FutureModuleResult,
    ModuleStatus,
    VocalIntelligenceResult,
    VocalSegmentAnalysis,
)


def _to_dbfs(linear_val: float, floor_db: float = -120.0) -> float:
    if linear_val <= 1e-10:
        return floor_db
    return round(float(max(floor_db, 20.0 * np.log10(linear_val))), 2)


def measure_vibrato_on_contour(
    f0_hz: np.ndarray,
    voiced_mask: np.ndarray,
    frame_dt: float,
) -> tuple[Optional[float], Optional[float], dict[str, Any]]:
    """Estimate periodic vibrato rate (Hz) and extent (cents) on sustained voiced segments.

    Returns (rate_hz, extent_cents, debug_info). Returns (None, None, ...) if no sustained
    periodic 3.5–8.5 Hz vibrato is reliably measurable.
    """
    n = len(f0_hz)
    if n < 20 or frame_dt <= 0:
        return None, None, {"reason": "Insufficient frames for vibrato measurement."}

    # Find contiguous voiced runs >= 0.45s
    min_run = max(12, int(round(0.45 / frame_dt)))
    runs: list[tuple[int, int]] = []
    in_run = False
    st = 0
    for i, ok in enumerate(voiced_mask):
        if ok and np.isfinite(f0_hz[i]) and f0_hz[i] > 0 and not in_run:
            in_run = True
            st = i
        elif (not ok or not np.isfinite(f0_hz[i]) or f0_hz[i] <= 0) and in_run:
            in_run = False
            if i - st >= min_run:
                runs.append((st, i))
    if in_run and (n - st) >= min_run:
        runs.append((st, n))

    if not runs:
        return None, None, {"reason": "No contiguous voiced segment >= 0.45s for vibrato analysis."}

    fs_f0 = 1.0 / frame_dt
    # Odd kernel ~ 0.35s for detrending melody contour
    k_len = int(round(0.35 * fs_f0))
    if k_len % 2 == 0:
        k_len += 1
    k_len = max(5, k_len)

    rates: list[float] = []
    extents: list[float] = []

    for r_st, r_ed in runs:
        seg_hz = f0_hz[r_st:r_ed]
        cents = 1200.0 * np.log2(np.maximum(seg_hz, 1.0) / 440.0)
        # Check that segment isn't a huge octave jump
        if float(np.percentile(cents, 95) - np.percentile(cents, 5)) > 350.0:
            continue
        kernel = min(k_len, len(cents) if len(cents) % 2 == 1 else len(cents) - 1)
        if kernel < 5:
            continue
        trend = medfilt(cents, kernel_size=kernel)
        resid = cents - trend
        resid = resid - np.mean(resid)
        rms_c = float(np.sqrt(np.mean(resid**2)))
        if rms_c < 8.0:
            continue

        # Windowed FFT in physiological vibrato band [3.5, 8.5] Hz
        win = np.hanning(len(resid))
        n_fft = max(256, 2 ** int(np.ceil(np.log2(len(resid) * 4))))
        spec = np.abs(np.fft.rfft(resid * win, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=frame_dt)

        band = (freqs >= 3.5) & (freqs <= 8.5)
        total_band = (freqs >= 1.5) & (freqs <= 12.0)
        if not np.any(band):
            continue
        band_spec = spec[band]
        band_freqs = freqs[band]
        peak_i = int(np.argmax(band_spec))
        peak_power = float(band_spec[peak_i] ** 2)
        total_power = float(np.sum(spec[total_band] ** 2)) + 1e-12

        # Require clear periodicity inside 3.5–8.5 Hz band
        prominence = peak_power / total_power
        if prominence >= 0.14:
            # Peak-to-peak extent estimate for sinusoidal modulation: 2 * sqrt(2) * rms
            extent_c = float(2.0 * np.sqrt(2.0) * rms_c)
            if 15.0 <= extent_c <= 260.0:
                rates.append(round(float(band_freqs[peak_i]), 2))
                extents.append(round(extent_c, 1))

    if not rates:
        return None, None, {"reason": "No sustained periodic 3.5–8.5 Hz vibrato modulation detected."}

    return (
        round(float(np.median(rates)), 2),
        round(float(np.median(extents)), 1),
        {"measured_segments": len(rates), "total_candidate_runs": len(runs)},
    )


def analyze_vocals(
    y_vocal: np.ndarray,
    sr: int,
    y_accompaniment: Optional[np.ndarray] = None,
    input_source: str = "isolated_vocal_stem",
    segment_sec: float = 5.0,
    enabled: bool = True,
) -> tuple[VocalIntelligenceResult, dict[str, Any]]:
    """Analyze vocal activity, pYIN pitch contour, vibrato, energy, and segments.

    Returns (VocalIntelligenceResult, raw_pitch_arrays_for_autotune).
    """
    if not enabled:
        return (
            VocalIntelligenceResult(
                status=ModuleStatus.DISABLED,
                display_status="Disabled by user",
                input_source="unavailable",
                limitations=["Vocal intelligence was disabled in analysis options."],
            ),
            {},
        )

    y = np.asarray(y_vocal, dtype=np.float32)
    if y.size == 0 or sr <= 0:
        return (
            VocalIntelligenceResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Unable to determine",
                input_source=input_source,
                limitations=["No vocal audio buffer available."],
                unable_to_determine_reason="Empty vocal signal.",
            ),
            {},
        )

    t0 = time.perf_counter()
    # Resample to 22050 Hz for consistent pYIN frame timing
    target_sr = 22050
    y_22k = librosa.resample(y, orig_sr=sr, target_sr=target_sr) if sr != target_sr else y
    duration_sec = float(len(y_22k)) / float(target_sr)

    peak_amp = float(np.max(np.abs(y_22k)))
    vocal_rms_linear = float(np.sqrt(np.mean(np.square(y_22k, dtype=np.float64))))
    vocal_rms_db_total = _to_dbfs(vocal_rms_linear)

    if peak_amp < 1e-4 or vocal_rms_db_total < -60.0:
        return (
            VocalIntelligenceResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Unable to determine",
                input_source=input_source,
                vocal_rms_dbfs=vocal_rms_db_total,
                limitations=[
                    "Vocal signal energy is silent or below -60 dBFS; track may be purely instrumental."
                ],
                unable_to_determine_reason="No significant vocal energy detected (RMS below -60 dBFS).",
            ),
            {},
        )

    # Vocal-to-accompaniment balance when isolated instrumental is available
    v_to_a_db: Optional[float] = None
    if y_accompaniment is not None and y_accompaniment.size > 0:
        acc_rms = float(np.sqrt(np.mean(np.square(y_accompaniment, dtype=np.float64))))
        if acc_rms > 1e-9 and vocal_rms_linear > 1e-9:
            v_to_a_db = round(float(20.0 * np.log10(vocal_rms_linear / acc_rms)), 2)

    # Vocal integrated LUFS via pyloudnorm where valid
    vocal_lufs: Optional[float] = None
    if duration_sec >= 0.45:
        try:
            meter = pyln.Meter(target_sr)
            lufs_val = float(meter.integrated_loudness(y_22k.astype(np.float64)))
            if np.isfinite(lufs_val):
                vocal_lufs = round(lufs_val, 2)
        except Exception:
            vocal_lufs = None

    hop_length = 512
    frame_dt = float(hop_length) / float(target_sr)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_22k,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=target_sr,
        hop_length=hop_length,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=target_sr, hop_length=hop_length)

    rms_frames = librosa.feature.rms(y=y_22k, frame_length=2048, hop_length=hop_length)[0]
    zcr_frames = librosa.feature.zero_crossing_rate(y=y_22k, frame_length=2048, hop_length=hop_length)[0]
    min_len = min(len(f0), len(rms_frames), len(zcr_frames))
    f0 = f0[:min_len]
    voiced_flag = voiced_flag[:min_len]
    voiced_probs = np.nan_to_num(voiced_probs[:min_len], nan=0.0)
    times = times[:min_len]
    rms_frames = rms_frames[:min_len]
    zcr_frames = zcr_frames[:min_len]

    rms_db_frames = np.array([_to_dbfs(float(r)) for r in rms_frames], dtype=np.float32)

    # Active vocal mask: above -48 dBFS and voiced_prob >= 0.45
    active_energy_mask = rms_db_frames > -48.0
    reliable_voiced_mask = (
        np.asarray(voiced_flag, dtype=bool)
        & np.isfinite(f0)
        & (f0 > 0)
        & (voiced_probs >= 0.45)
        & active_energy_mask
    )

    vocal_activity_ratio = round(float(np.mean(active_energy_mask)), 4)
    voiced_ratio = float(np.mean(reliable_voiced_mask))
    voiced_duration_sec = round(float(np.sum(reliable_voiced_mask) * frame_dt), 3)
    unvoiced_duration_sec = round(max(0.0, duration_sec - voiced_duration_sec), 3)

    # Breath-like / low-energy silent gaps: frames <= -42 dBFS or unvoiced low-RMS with elevated ZCR
    breath_silence_mask = (~reliable_voiced_mask) & ((rms_db_frames <= -45.0) | ((rms_db_frames <= -28.0) & (zcr_frames > 0.14)))
    silence_breath_ratio = round(float(np.mean(breath_silence_mask)), 4)

    if np.sum(reliable_voiced_mask) < 5:
        inf_s = round(time.perf_counter() - t0, 3)
        return (
            VocalIntelligenceResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Unable to determine",
                input_source=input_source,
                vocal_activity_ratio=vocal_activity_ratio,
                voiced_duration_sec=voiced_duration_sec,
                unvoiced_duration_sec=unvoiced_duration_sec,
                silence_breath_ratio=silence_breath_ratio,
                vocal_rms_dbfs=vocal_rms_db_total,
                vocal_lufs_integrated=vocal_lufs,
                vocal_to_accompaniment_db=v_to_a_db,
                limitations=[
                    "Insufficient reliable voiced vocal frames detected for pitch, range, or vibrato estimation.",
                ],
                unable_to_determine_reason="Too few reliable voiced pitch frames (< 5 frames).",
                inference_time_sec=inf_s,
            ),
            {},
        )

    valid_f0 = f0[reliable_voiced_mask]
    f0_min_rob = round(float(np.percentile(valid_f0, 5)), 2)
    f0_p10 = round(float(np.percentile(valid_f0, 10)), 2)
    f0_med = round(float(np.median(valid_f0)), 2)
    f0_p90 = round(float(np.percentile(valid_f0, 90)), 2)
    f0_max_rob = round(float(np.percentile(valid_f0, 95)), 2)

    range_semi = round(float(12.0 * np.log2(max(f0_max_rob, 1.0) / max(f0_min_rob, 1.0))), 2) if f0_min_rob > 0 else None
    range_oct = round(range_semi / 12.0, 2) if range_semi is not None else None
    note_low = str(librosa.hz_to_note(f0_min_rob, unicode=False))
    note_high = str(librosa.hz_to_note(f0_max_rob, unicode=False))
    note_range = f"{note_low} – {note_high}"

    # Pitch stability & transition rate on consecutive voiced frames
    cents_series = np.full(len(f0), np.nan, dtype=np.float64)
    cents_series[reliable_voiced_mask] = 1200.0 * np.log2(valid_f0 / 440.0)
    diffs_c = []
    large_transitions = 0
    for i in range(1, len(cents_series)):
        if np.isfinite(cents_series[i]) and np.isfinite(cents_series[i - 1]):
            dc = abs(float(cents_series[i] - cents_series[i - 1]))
            if dc < 700.0:  # ignore single-frame octave jumps
                diffs_c.append(dc)
                if dc >= 50.0:
                    large_transitions += 1

    pitch_stability_std = round(float(np.std(diffs_c)), 2) if diffs_c else None
    transition_rate = round(float(large_transitions / max(0.25, voiced_duration_sec)), 2)

    # Vibrato estimation
    vib_rate, vib_extent, _ = measure_vibrato_on_contour(f0, reliable_voiced_mask, frame_dt)

    # Experimental vocal clarity indicator (mean voiced prob weighted by active energy)
    mean_vp = float(np.mean(voiced_probs[active_energy_mask])) if np.any(active_energy_mask) else 0.0
    clarity_idx = round(max(0.0, min(1.0, mean_vp)), 3)

    # Segment-level vocal analysis
    segments: list[VocalSegmentAnalysis] = []
    n_segs = max(1, int(np.ceil(duration_sec / max(1.0, segment_sec))))
    for s_idx in range(n_segs):
        s_t = round(s_idx * segment_sec, 2)
        e_t = round(min(duration_sec, (s_idx + 1) * segment_sec), 2)
        if e_t - s_t < 0.3:
            continue
        mask_seg = (times >= s_t) & (times < e_t)
        if not np.any(mask_seg):
            continue
        seg_act = float(np.mean(active_energy_mask[mask_seg]))
        seg_rms_db = _to_dbfs(float(np.mean(rms_frames[mask_seg])))
        seg_voiced = reliable_voiced_mask[mask_seg]
        if np.sum(seg_voiced) < 4 or seg_act < 0.1:
            segments.append(
                VocalSegmentAnalysis(
                    start_sec=s_t,
                    end_sec=e_t,
                    duration_sec=round(e_t - s_t, 2),
                    status=ModuleStatus.UNABLE_TO_DETERMINE,
                    vocal_activity_ratio=round(seg_act, 3),
                    rms_dbfs=seg_rms_db,
                    signal_quality_note="Insufficient voiced vocal activity in segment.",
                    unable_to_determine_reason="Instrumental, silent, or unvoiced segment.",
                )
            )
            continue

        seg_f0 = f0[mask_seg][seg_voiced]
        seg_med = round(float(np.median(seg_f0)), 2)
        seg_min = round(float(np.percentile(seg_f0, 5)), 2)
        seg_max = round(float(np.percentile(seg_f0, 95)), 2)
        seg_cents = 1200.0 * np.log2(seg_f0 / 440.0)
        seg_diffs = np.abs(np.diff(seg_cents))
        seg_diffs = seg_diffs[seg_diffs < 700.0]
        seg_stab = round(float(np.std(seg_diffs)), 2) if seg_diffs.size else None
        sv_rate, sv_ext, _ = measure_vibrato_on_contour(f0[mask_seg], seg_voiced, frame_dt)

        segments.append(
            VocalSegmentAnalysis(
                start_sec=s_t,
                end_sec=e_t,
                duration_sec=round(e_t - s_t, 2),
                status=ModuleStatus.COMPLETED,
                vocal_activity_ratio=round(seg_act, 3),
                rms_dbfs=seg_rms_db,
                median_f0_hz=seg_med,
                f0_min_hz=seg_min,
                f0_max_hz=seg_max,
                pitch_stability_cents_std=seg_stab,
                vibrato_rate_hz=sv_rate,
                vibrato_extent_cents=sv_ext,
                signal_quality_note="Voiced vocal frames sufficient for pitch analysis.",
            )
        )

    # Downsample timelines for responsive Plotly plotting
    if len(times) > 650:
        idx_plot = np.linspace(0, len(times) - 1, 650, dtype=int)
        t_plot = times[idx_plot]
        f0_plot = f0[idx_plot]
        vp_plot = voiced_probs[idx_plot]
        mask_plot = reliable_voiced_mask[idx_plot]
    else:
        t_plot, f0_plot, vp_plot, mask_plot = times, f0, voiced_probs, reliable_voiced_mask

    f0_list = [
        round(float(v), 2) if (m and np.isfinite(v) and v > 0) else None
        for v, m in zip(f0_plot, mask_plot)
    ]
    rms_t_plot, rms_db_plot = downsample_1d(rms_db_frames, times, max_points=600)

    limitations = [
        "Pitch range reflects observed robust 5th–95th percentile F0 only; it does NOT classify voice type (e.g., soprano/tenor), gender, age, identity, or health.",
        "HDemucs outputs a single combined vocals stem; lead vs. backing vocals and harmony layers cannot be separated independently.",
    ]
    if input_source == "full_mix_fallback":
        limitations.insert(
            0,
            "Source separation was disabled; measurements ran on the full mix and may reflect accompaniment instruments rather than isolated vocals.",
        )

    exp_interp = [
        f"Experimental vocal clarity index ({clarity_idx:.3f}) reflects pYIN voicing probability across active frames; it is not a perceptual MOS rating.",
    ]
    if vib_rate is not None and vib_extent is not None:
        exp_interp.append(
            f"Detected periodic 3.5–8.5 Hz pitch modulation near {vib_rate:.2f} Hz (~{vib_extent:.1f} cents peak-to-peak extent) on sustained voiced passages."
        )

    inf_s = round(time.perf_counter() - t0, 3)
    result = VocalIntelligenceResult(
        status=ModuleStatus.COMPLETED if input_source == "isolated_vocal_stem" else ModuleStatus.PARTIAL,
        display_status="Completed (Isolated Vocal)" if input_source == "isolated_vocal_stem" else "Partial (Full-Mix Fallback)",
        input_source=input_source,
        pitch_method="librosa.pyin",
        vocal_activity_ratio=vocal_activity_ratio,
        voiced_duration_sec=voiced_duration_sec,
        unvoiced_duration_sec=unvoiced_duration_sec,
        silence_breath_ratio=silence_breath_ratio,
        f0_times_sec=[round(float(x), 4) for x in t_plot],
        f0_hz=f0_list,
        voiced_probabilities=[round(float(p), 4) for p in vp_plot],
        vocal_rms_times_sec=rms_t_plot,
        vocal_rms_db=rms_db_plot,
        f0_median_hz=f0_med,
        f0_p10_hz=f0_p10,
        f0_p90_hz=f0_p90,
        f0_min_robust_hz=f0_min_rob,
        f0_max_robust_hz=f0_max_rob,
        vocal_range_semitones=range_semi,
        vocal_range_octaves=range_oct,
        estimated_note_range=note_range,
        pitch_stability_cents_std=pitch_stability_std,
        pitch_transition_rate_hz=transition_rate,
        vocal_rms_dbfs=vocal_rms_db_total,
        vocal_lufs_integrated=vocal_lufs,
        vibrato_rate_hz=vib_rate,
        vibrato_extent_cents=vib_extent,
        vocal_to_accompaniment_db=v_to_a_db,
        vocal_clarity_index=clarity_idx,
        segments=segments,
        measured_features_summary={
            "f0_median_hz": f0_med,
            "f0_min_robust_hz": f0_min_rob,
            "f0_max_robust_hz": f0_max_rob,
            "vocal_range_semitones": range_semi,
            "voiced_duration_sec": voiced_duration_sec,
            "vocal_rms_dbfs": vocal_rms_db_total,
            "vocal_to_accompaniment_db": v_to_a_db,
        },
        experimental_interpretations=exp_interp,
        limitations=limitations,
        inference_time_sec=inf_s,
    )

    raw_arrays = {
        "f0": f0,
        "reliable_voiced_mask": reliable_voiced_mask,
        "voiced_probs": voiced_probs,
        "times": times,
        "frame_dt": frame_dt,
        "rms_db_frames": rms_db_frames,
    }
    return result, raw_arrays


def run_vocal_analysis(*_args, **_kwargs) -> FutureModuleResult:
    """Legacy wrapper retained only if external caller expects FutureModuleResult."""
    return FutureModuleResult(
        module_name="vocal_analysis",
        status=ModuleStatus.NOT_CONFIGURED,
        display_status="Use analyze_vocals()",
    )
