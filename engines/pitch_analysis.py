"""Fundamental frequency (F0) pitch estimation using pYIN and musical key estimation."""

from __future__ import annotations

import librosa
import numpy as np

from core.schemas import ModuleStatus, PitchAnalysisResult

_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Schmuckler major & minor key-finding profiles
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def _estimate_key_from_chroma(y: np.ndarray, sr: int) -> tuple[str, str, float | None, bool, list[dict], list[str]]:
    notes: list[str] = []
    chroma = librosa.feature.chroma_stft(y=np.asarray(y, dtype=np.float64), sr=sr)
    mean_chroma = np.mean(chroma, axis=1)
    total_energy = float(np.sum(mean_chroma))
    if total_energy <= 1e-8 or float(np.std(mean_chroma)) < 1e-6:
        return (
            "Unable to determine",
            "unknown",
            None,
            True,
            [],
            ["Chroma profile has insufficient tonal variation to estimate a musical key."],
        )

    # Check if signal energy is concentrated in essentially a single pitch class (e.g. pure sine tone)
    norm_chroma = mean_chroma / total_energy
    active_classes = int(np.sum(norm_chroma > 0.06))
    if active_classes <= 2:
        top_pc = _PITCH_CLASSES[int(np.argmax(norm_chroma))]
        notes.append(
            f"Signal energy is concentrated in {active_classes} pitch class(es) around {top_pc}; "
            "a single pitch or sparse tone cannot distinguish major/minor keys."
        )
        return (
            f"Unable to determine (pitch center ~{top_pc})",
            "ambiguous",
            None,
            True,
            [{"key": f"{top_pc} (tonal center only)", "correlation": 0.0}],
            notes,
        )

    candidates: list[dict] = []
    for shift in range(12):
        maj_prof = np.roll(_MAJOR_PROFILE, shift)
        min_prof = np.roll(_MINOR_PROFILE, shift)
        maj_corr = float(np.corrcoef(mean_chroma, maj_prof)[0, 1])
        min_corr = float(np.corrcoef(mean_chroma, min_prof)[0, 1])
        candidates.append({"key": f"{_PITCH_CLASSES[shift]} Major", "mode": "major", "correlation": round(maj_corr, 4)})
        candidates.append({"key": f"{_PITCH_CLASSES[shift]} Minor", "mode": "minor", "correlation": round(min_corr, 4)})

    candidates.sort(key=lambda c: c["correlation"], reverse=True)
    top = candidates[0]
    second = candidates[1]
    gap = top["correlation"] - second["correlation"]

    ambiguous = False
    if top["correlation"] < 0.45:
        ambiguous = True
        notes.append(
            f"Low chroma-template correlation ({top['correlation']:.2f}); signal may be noisy, atonal, percussive, or modulatory."
        )
        return (
            "Unable to determine (low confidence)",
            "ambiguous",
            top["correlation"],
            True,
            candidates[:3],
            notes,
        )

    if gap < 0.06:
        ambiguous = True
        notes.append(
            f"Close correlation between {top['key']} ({top['correlation']:.2f}) and {second['key']} ({second['correlation']:.2f})."
        )

    return (
        top["key"],
        top["mode"],
        top["correlation"],
        ambiguous,
        candidates[:3],
        notes,
    )


def analyze_pitch(y_mono: np.ndarray, sr: int, max_pyin_duration_sec: int = 180) -> PitchAnalysisResult:
    """Estimate F0 contour via pYIN and musical key with explicit ambiguity handling."""
    y = np.asarray(y_mono, dtype=np.float32)
    limitations: list[str] = []

    if y.size == 0 or sr <= 0:
        return PitchAnalysisResult(
            status=ModuleStatus.FAILED,
            limitations=["Empty audio signal."],
        )

    if float(np.max(np.abs(y))) < 1e-5:
        return PitchAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            estimated_key="Unable to determine",
            key_mode="unknown",
            key_ambiguity=True,
            limitations=["Audio is silent or near-zero amplitude; pitch and key cannot be determined."],
        )

    duration_sec = float(len(y)) / float(sr)

    # Key estimation
    est_key, key_mode, key_corr, key_ambig, key_candidates, key_notes = _estimate_key_from_chroma(y, sr)
    limitations.extend(key_notes)

    if duration_sec > max_pyin_duration_sec:
        limitations.append(
            f"Track duration ({duration_sec:.1f}s) exceeds pYIN computation limit ({max_pyin_duration_sec}s)."
        )
        return PitchAnalysisResult(
            status=ModuleStatus.PARTIAL,
            estimated_key=est_key,
            key_mode=key_mode,
            key_correlation_score=key_corr,
            key_ambiguity=key_ambig,
            key_candidates=key_candidates,
            limitations=limitations,
        )

    hop_length = 512
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)

    valid_mask = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0)
    voiced_ratio = float(np.mean(valid_mask)) if len(valid_mask) > 0 else 0.0

    f0_min = f0_med = f0_max = range_semi = None
    if np.any(valid_mask):
        valid_f0 = f0[valid_mask]
        f0_min = round(float(np.percentile(valid_f0, 5)), 2)
        f0_med = round(float(np.median(valid_f0)), 2)
        f0_max = round(float(np.percentile(valid_f0, 95)), 2)
        if f0_min > 0 and f0_max >= f0_min:
            range_semi = round(float(12.0 * np.log2(f0_max / f0_min)), 2)

    # Downsample timeline cleanly to max 600 points for interactive visualization
    if len(times) > 600:
        idx = np.linspace(0, len(times) - 1, 600, dtype=int)
        times_out = times[idx]
        f0_out = f0[idx]
        probs_out = voiced_probs[idx]
    else:
        times_out = times
        f0_out = f0
        probs_out = voiced_probs

    f0_list: list[float | None] = [
        round(float(v), 2) if (np.isfinite(v) and v > 0) else None for v in f0_out
    ]

    status = ModuleStatus.COMPLETED
    if voiced_ratio < 0.05:
        status = ModuleStatus.PARTIAL
        limitations.append(
            f"Only {voiced_ratio * 100:.1f}% of frames are strongly voiced/pitched; pYIN F0 is most reliable on monophonic vocals or solo instruments."
        )
    else:
        limitations.append(
            "pYIN targets monophonic/predominant pitch; polyphonic mixes with dense harmony can produce octave jumps or unvoiced gaps."
        )

    return PitchAnalysisResult(
        status=status,
        f0_method="librosa.pyin",
        f0_times_sec=[round(float(t), 4) for t in times_out],
        f0_hz=f0_list,
        voiced_probabilities=[
            round(float(p), 4) if np.isfinite(p) else 0.0 for p in probs_out
        ],
        voiced_ratio=round(voiced_ratio, 4),
        f0_min_hz=f0_min,
        f0_median_hz=f0_med,
        f0_max_hz=f0_max,
        pitch_range_semitones=range_semi,
        estimated_key=est_key,
        key_mode=key_mode,
        key_correlation_score=key_corr,
        key_ambiguity=key_ambig,
        key_candidates=key_candidates,
        limitations=limitations,
    )
