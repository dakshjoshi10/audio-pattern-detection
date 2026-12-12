"""Phase 5 Predominant Melody Extraction Engine (Vocal, HPSS-Harmonic Instrumental, or Full Mix)."""

from __future__ import annotations

from typing import Any, Optional

import librosa
import numpy as np
from scipy.signal import medfilt

from core.schemas import MelodyExtractionResult, ModuleStatus


def extract_predominant_melody(
    y_mono: np.ndarray,
    sr: int,
    source_mode: str = "auto",
    isolated_vocal_arrays: Optional[dict[str, Any]] = None,
    y_isolated_vocal: Optional[np.ndarray] = None,
    vocal_sr: Optional[int] = None,
) -> tuple[MelodyExtractionResult, dict[str, Any]]:
    """Extract timestamped F0 contour from isolated vocal stem or HPSS-filtered audio.

    Supports both vocal and instrumental Indian classical recordings.
    Reuses existing Phase 4 pYIN arrays when available to avoid redundant computation.
    """
    # 1. Reuse existing Phase 4 isolated vocal F0 arrays if valid & requested
    if source_mode in {"auto", "isolated_vocal"} and isolated_vocal_arrays and "f0" in isolated_vocal_arrays:
        f0 = np.asarray(isolated_vocal_arrays["f0"], dtype=np.float64)
        voiced_mask = np.asarray(isolated_vocal_arrays["reliable_voiced_mask"], dtype=bool)
        voiced_probs = np.asarray(isolated_vocal_arrays["voiced_probs"], dtype=np.float64)
        times = np.asarray(isolated_vocal_arrays["times"], dtype=np.float64)
        frame_dt = float(isolated_vocal_arrays["frame_dt"])
        dur = float(times[-1] + frame_dt) if times.size else 0.0
        voiced_dur = float(np.sum(voiced_mask) * frame_dt)
        voiced_ratio = float(np.mean(voiced_mask)) if voiced_mask.size else 0.0
        mean_vp = float(np.mean(voiced_probs[voiced_mask])) if np.any(voiced_mask) else 0.0

        return _build_melody_bundle(
            f0=f0,
            voiced_mask=voiced_mask,
            voiced_probs=voiced_probs,
            times=times,
            frame_dt=frame_dt,
            duration_sec=dur,
            voiced_dur=voiced_dur,
            voiced_ratio=voiced_ratio,
            mean_vp=mean_vp,
            source_used="isolated_vocal_stem",
            method="librosa.pyin_reused_vocal_stem",
        )

    # 2. Select audio buffer based on source_mode
    if source_mode == "isolated_vocal" and (y_isolated_vocal is None or y_isolated_vocal.size == 0):
        return (
            MelodyExtractionResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="No isolated vocal stem",
                source_used="unavailable",
                unable_to_determine_reason="Isolated vocal source was requested, but source separation has not been run.",
            ),
            {},
        )

    if source_mode in {"auto", "isolated_vocal"} and y_isolated_vocal is not None and y_isolated_vocal.size > 0:
        src_audio = np.asarray(y_isolated_vocal, dtype=np.float32)
        src_sr = int(vocal_sr or sr)
        source_used = "isolated_vocal_stem"
    else:
        src_audio = np.asarray(y_mono, dtype=np.float32)
        src_sr = int(sr)
        source_used = "original_hpss_harmonic" if source_mode != "original_mix" else "original_mix"

    if src_audio.size == 0 or src_sr <= 0 or float(np.max(np.abs(src_audio))) < 1e-5:
        return (
            MelodyExtractionResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Unable to determine",
                source_used=source_used,
                unable_to_determine_reason="Audio signal is silent or near-zero amplitude.",
            ),
            {},
        )

    target_sr = 22050
    y_22k = librosa.resample(src_audio, orig_sr=src_sr, target_sr=target_sr) if src_sr != target_sr else src_audio
    duration_sec = float(len(y_22k)) / float(target_sr)

    # Harmonic-Percussive Source Separation to suppress tabla/mridangam/drum transients for instrumental & mix melody extraction
    if source_used == "original_hpss_harmonic":
        y_mel, _ = librosa.effects.hpss(y_22k, margin=1.8)
    else:
        y_mel = y_22k

    hop_length = 512
    frame_dt = float(hop_length) / float(target_sr)
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y_mel,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=target_sr,
        hop_length=hop_length,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=target_sr, hop_length=hop_length)
    rms = librosa.feature.rms(y=y_mel, frame_length=2048, hop_length=hop_length)[0]
    min_len = min(len(f0), len(rms), len(voiced_probs))
    f0 = np.asarray(f0[:min_len], dtype=np.float64)
    voiced_flag = np.asarray(voiced_flag[:min_len], dtype=bool)
    voiced_probs = np.nan_to_num(voiced_probs[:min_len], nan=0.0)
    times = times[:min_len]
    rms = rms[:min_len]

    rms_db = np.array([20.0 * np.log10(max(float(r), 1e-10)) for r in rms])
    voiced_mask = voiced_flag & np.isfinite(f0) & (f0 > 0) & (voiced_probs >= 0.42) & (rms_db > -52.0)

    # Drone-masked foreground recovery:
    # In Indian classical music, a continuous Tanpura/Shruti Sa-Pa drone can mask non-drone Swaras (e.g., M, D)
    # in YIN/pYIN periodicity even while the frame carries strong pitched harmonic energy.
    # For unvoiced energetic frames in full/HPSS mixes, gently suppress the stationary temporal median spectrum
    # and fill only frames where the foreground track yields confident pYIN pitch.
    unvoiced_energetic = (~voiced_mask) & (rms_db > -45.0)
    if source_used != "isolated_vocal_stem" and np.mean(unvoiced_energetic) >= 0.08:
        try:
            stft_h = librosa.stft(y_mel, n_fft=2048, hop_length=hop_length)
            mag_h = np.abs(stft_h)
            med_spec = np.median(mag_h, axis=1, keepdims=True)
            fg_mask = np.maximum(0.0, mag_h - 0.85 * med_spec) / (mag_h + 1e-8)
            y_fg = librosa.istft(stft_h * fg_mask, hop_length=hop_length, length=len(y_mel))
            if float(np.max(np.abs(y_fg))) > 1e-4:
                f0_fg, vf_fg, vp_fg = librosa.pyin(
                    y_fg,
                    fmin=float(librosa.note_to_hz("C2")),
                    fmax=float(librosa.note_to_hz("C7")),
                    sr=target_sr,
                    hop_length=hop_length,
                )
                fg_len = min(min_len, len(f0_fg), len(vf_fg), len(vp_fg))
                vp_fg_arr = np.nan_to_num(vp_fg[:fg_len], nan=0.0)
                f0_fg_arr = np.asarray(f0_fg[:fg_len], dtype=np.float64)
                fill_mask = (
                    unvoiced_energetic[:fg_len]
                    & np.asarray(vf_fg[:fg_len], dtype=bool)
                    & np.isfinite(f0_fg_arr)
                    & (f0_fg_arr > 0)
                    & (vp_fg_arr >= 0.45)
                )
                f0[:fg_len][fill_mask] = f0_fg_arr[fill_mask]
                voiced_probs[:fg_len][fill_mask] = np.maximum(voiced_probs[:fg_len][fill_mask], vp_fg_arr[fill_mask])
                voiced_mask[:fg_len][fill_mask] = True
                if np.any(fill_mask):
                    method = f"{method}+drone_fg"
        except Exception:
            pass

    # Single-frame octave-spike mitigation on contiguous voiced runs
    if np.sum(voiced_mask) >= 5:
        log_f0 = np.where(voiced_mask, np.log2(np.maximum(f0, 1.0)), np.nan)
        med_log = medfilt(np.nan_to_num(log_f0, nan=0.0), kernel_size=5)
        for i in range(2, len(f0) - 2):
            if voiced_mask[i] and voiced_mask[i - 1] and voiced_mask[i + 1]:
                diff_oct = abs(log_f0[i] - med_log[i])
                if 0.85 <= diff_oct <= 1.15 and med_log[i] > 0:
                    # Reject isolated 1-frame octave glitch
                    if abs(log_f0[i - 1] - log_f0[i + 1]) < 0.25:
                        f0[i] = 2.0 ** ((log_f0[i - 1] + log_f0[i + 1]) / 2.0)

    voiced_dur = float(np.sum(voiced_mask) * frame_dt)
    voiced_ratio = float(np.mean(voiced_mask)) if voiced_mask.size else 0.0
    mean_vp = float(np.mean(voiced_probs[voiced_mask])) if np.any(voiced_mask) else 0.0

    return _build_melody_bundle(
        f0=f0,
        voiced_mask=voiced_mask,
        voiced_probs=voiced_probs,
        times=times,
        frame_dt=frame_dt,
        duration_sec=duration_sec,
        voiced_dur=voiced_dur,
        voiced_ratio=voiced_ratio,
        mean_vp=mean_vp,
        source_used=source_used,
        method="librosa.pyin_hpss_filtered" if source_used == "original_hpss_harmonic" else "librosa.pyin",
    )


def _build_melody_bundle(
    f0: np.ndarray,
    voiced_mask: np.ndarray,
    voiced_probs: np.ndarray,
    times: np.ndarray,
    frame_dt: float,
    duration_sec: float,
    voiced_dur: float,
    voiced_ratio: float,
    mean_vp: float,
    source_used: str,
    method: str,
) -> tuple[MelodyExtractionResult, dict[str, Any]]:
    if np.sum(voiced_mask) < 8 or voiced_dur < 0.5:
        return (
            MelodyExtractionResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Insufficient melody",
                source_used=source_used,
                method=method,
                duration_sec=round(duration_sec, 3),
                voiced_ratio=round(voiced_ratio, 4),
                voiced_duration_sec=round(voiced_dur, 3),
                mean_voicing_prob=round(mean_vp, 3),
                quality_label="insufficient",
                limitations=[
                    "Too few reliable pitched melody frames detected (audio may be percussive, silent, noisy, or heavily polyphonic)."
                ],
                unable_to_determine_reason=f"Insufficient melodic contour ({voiced_dur:.2f}s voiced).",
            ),
            {},
        )

    if voiced_ratio >= 0.45 and mean_vp >= 0.65:
        q_lbl = "good"
    elif voiced_ratio >= 0.20 and mean_vp >= 0.50:
        q_lbl = "moderate"
    else:
        q_lbl = "low_polyphonic_risk"

    # Downsample for UI charts while preserving full arrays in raw_dict
    if len(times) > 700:
        idx = np.linspace(0, len(times) - 1, 700, dtype=int)
        t_out, f_out, vp_out, m_out = times[idx], f0[idx], voiced_probs[idx], voiced_mask[idx]
    else:
        t_out, f_out, vp_out, m_out = times, f0, voiced_probs, voiced_mask

    f_list = [round(float(v), 2) if (ok and np.isfinite(v) and v > 0) else None for v, ok in zip(f_out, m_out)]

    res = MelodyExtractionResult(
        status=ModuleStatus.COMPLETED if q_lbl != "low_polyphonic_risk" else ModuleStatus.PARTIAL,
        display_status=f"{source_used.replace('_', ' ').title()} ({q_lbl})",
        source_used=source_used,
        method=method,
        duration_sec=round(duration_sec, 3),
        voiced_ratio=round(voiced_ratio, 4),
        voiced_duration_sec=round(voiced_dur, 3),
        mean_voicing_prob=round(mean_vp, 3),
        quality_label=q_lbl,
        times_sec=[round(float(x), 4) for x in t_out],
        f0_hz=f_list,
        voiced_probabilities=[round(float(p), 4) for p in vp_out],
        limitations=[
            "Predominant F0 tracking follows the loudest monophonic pitch line; dense polyphonic accompaniments can introduce octave errors or unvoiced gaps."
        ],
    )
    raw = {
        "f0": f0,
        "voiced_mask": voiced_mask,
        "voiced_probs": voiced_probs,
        "times": times,
        "frame_dt": frame_dt,
    }
    return res, raw
