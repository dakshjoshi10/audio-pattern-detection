"""Tempo, beat tracking, and onset activity estimation engine."""

from __future__ import annotations

import librosa
import numpy as np

from core.preprocessing import downsample_1d
from core.schemas import ModuleStatus, RhythmAnalysisResult


def analyze_rhythm(y_mono: np.ndarray, sr: int) -> RhythmAnalysisResult:
    """Estimate BPM, beat positions, onset timestamps, and tempo ambiguity."""
    y = np.asarray(y_mono, dtype=np.float32)
    limitations: list[str] = []

    if y.size == 0 or sr <= 0:
        return RhythmAnalysisResult(
            status=ModuleStatus.FAILED,
            is_ambiguous=True,
            stability_label="unavailable",
            limitations=["Empty audio signal."],
        )

    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return RhythmAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            bpm=None,
            is_ambiguous=True,
            stability_label="unable_to_determine",
            limitations=[
                "Audio is silent or near-zero amplitude; tempo and beats cannot be reliably estimated."
            ],
        )

    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    env_times = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)
    tl_times, tl_vals = downsample_1d(onset_env, env_times, max_points=600)

    onset_mean = float(np.mean(onset_env)) if onset_env.size else 0.0
    onset_max = float(np.max(onset_env)) if onset_env.size else 0.0
    onset_std = float(np.std(onset_env)) if onset_env.size else 0.0

    # Detect discrete onsets
    onset_times = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length, units="time"
    )

    # Check if there is minimal rhythmic pulse (e.g. steady sine wave or ambient drone)
    if onset_max < 0.15 or (onset_std < 0.15 and len(onset_times) < 3):
        return RhythmAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            bpm=None,
            is_ambiguous=True,
            stability_label="no_clear_pulse",
            onset_times_sec=[round(float(t), 4) for t in onset_times],
            onset_envelope_times_sec=tl_times,
            onset_strength_envelope=tl_vals,
            onset_strength_mean=round(onset_mean, 4),
            limitations=[
                "No clear percussive or rhythmic pulse detected (e.g., sustained drone or steady tone); BPM is reported as unable to determine."
            ],
        )

    tempo_arr, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length, units="frames"
    )
    bpm = float(np.atleast_1d(tempo_arr)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)

    # Tempogram candidates for ambiguity detection (half-time / double-time / unstable beat intervals)
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop_length)
    tempo_freqs = librosa.tempo_frequencies(tempogram.shape[0], sr=sr, hop_length=hop_length)
    mean_tg = np.mean(tempogram, axis=1)

    valid_mask = (tempo_freqs >= 40.0) & (tempo_freqs <= 220.0)
    candidates: list[dict[str, float]] = []
    if np.any(valid_mask):
        valid_freqs = tempo_freqs[valid_mask]
        valid_scores = mean_tg[valid_mask]
        top_indices = np.argsort(valid_scores)[::-1][:4]
        max_score = float(np.max(valid_scores)) if float(np.max(valid_scores)) > 1e-9 else 1.0
        for idx in top_indices:
            candidates.append(
                {
                    "bpm": round(float(valid_freqs[idx]), 2),
                    "relative_strength": round(float(valid_scores[idx] / max_score), 4),
                }
            )

    # Assess beat interval consistency
    is_ambiguous = False
    stability_label = "stable"
    if len(beat_times) >= 4:
        ibis = np.diff(beat_times)
        cv = float(np.std(ibis) / max(1e-6, float(np.mean(ibis))))
        if cv > 0.18:
            is_ambiguous = True
            stability_label = "variable_or_ambiguous"
            limitations.append(
                f"Inter-beat intervals vary noticeably (CV={cv:.2f}); tempo may shift or exhibit rubato."
            )
    else:
        is_ambiguous = True
        stability_label = "insufficient_beats"
        limitations.append("Too few beats detected for high confidence in tempo stability.")

    # Check if secondary candidate is nearly as strong and non-harmonic or octave-ambiguous
    if len(candidates) >= 2 and candidates[1]["relative_strength"] > 0.88:
        ratio = candidates[1]["bpm"] / max(1.0, candidates[0]["bpm"])
        if abs(ratio - 2.0) < 0.12 or abs(ratio - 0.5) < 0.08:
            limitations.append(
                f"Possible half-time/double-time octave ambiguity near {candidates[1]['bpm']:.1f} BPM."
            )
        else:
            is_ambiguous = True
            stability_label = "ambiguous"
            limitations.append(
                f"Competing tempo candidate detected near {candidates[1]['bpm']:.1f} BPM."
            )

    limitations.append(
        "Librosa beat tracking assumes relatively steady pulse; complex Indian talas or free-rhythm alap passages may show octave or ambiguity effects."
    )

    return RhythmAnalysisResult(
        status=ModuleStatus.COMPLETED,
        bpm=round(bpm, 2),
        is_ambiguous=is_ambiguous,
        stability_label=stability_label,
        tempo_candidates=candidates,
        beat_times_sec=[round(float(t), 4) for t in beat_times],
        beat_count=int(len(beat_times)),
        onset_times_sec=[round(float(t), 4) for t in onset_times],
        onset_envelope_times_sec=tl_times,
        onset_strength_envelope=tl_vals,
        onset_strength_mean=round(onset_mean, 4),
        limitations=limitations,
    )
