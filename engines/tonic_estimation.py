"""Phase 5 Indian Classical Tonic (Sa) Estimation Engine.

Combines multi-pitch harmonic salience (CQT across 4 octaves with harmonic summation),
temporal drone/tanpura constancy weighting, and predominant F0 phrase-resting support.
Inspired by Gulati, Salamon & Serra (CompMusic / Essentia TonicIndianArtMusic),
implemented cleanly with BSD/ISC libraries (Librosa/SciPy/NumPy) to avoid AGPLv3 dependencies.
"""

from __future__ import annotations

from typing import Optional

import librosa
import numpy as np

from core.schemas import ModuleStatus, TonicCandidate, TonicEstimationResult


def _hz_to_note_safe(hz: float) -> str:
    try:
        return str(librosa.hz_to_note(float(hz), unicode=False))
    except Exception:
        return "Unknown"


def estimate_tonic(
    y_mono: np.ndarray,
    sr: int,
    f0_hz: Optional[np.ndarray] = None,
    voiced_mask: Optional[np.ndarray] = None,
    manual_tonic_hz: Optional[float] = None,
    manual_tonic_note: Optional[str] = None,
) -> TonicEstimationResult:
    """Estimate reference tonic (Sa) in Hz, or apply user manual override."""
    if manual_tonic_hz is not None and manual_tonic_hz > 0:
        hz = round(float(manual_tonic_hz), 2)
        return TonicEstimationResult(
            status=ModuleStatus.COMPLETED,
            display_status="Manual Sa Override",
            method="manual_override",
            manual_override_used=True,
            estimated_tonic_hz=hz,
            note_name=_hz_to_note_safe(hz),
            reliability_score=1.0,
            reliability_label="manual_override",
            candidates=[
                TonicCandidate(
                    tonic_hz=hz,
                    note_name=_hz_to_note_safe(hz),
                    salience_score=1.0,
                )
            ],
            supporting_measurements={"manual_tonic_hz": hz},
            limitations=["Tonic frequency was explicitly overridden by user input."],
        )

    if manual_tonic_note and manual_tonic_note.strip():
        try:
            hz = round(float(librosa.note_to_hz(manual_tonic_note.strip())), 2)
            return TonicEstimationResult(
                status=ModuleStatus.COMPLETED,
                display_status="Manual Sa Override",
                method="manual_override_note",
                manual_override_used=True,
                estimated_tonic_hz=hz,
                note_name=manual_tonic_note.strip(),
                reliability_score=1.0,
                reliability_label="manual_override",
                candidates=[
                    TonicCandidate(
                        tonic_hz=hz,
                        note_name=manual_tonic_note.strip(),
                        salience_score=1.0,
                    )
                ],
                supporting_measurements={"manual_tonic_note": manual_tonic_note.strip(), "tonic_hz": hz},
                limitations=["Tonic frequency was explicitly overridden by user note selection."],
            )
        except Exception as exc:
            return TonicEstimationResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Invalid manual Sa note",
                unable_to_determine_reason=f"Could not parse manual Sa note '{manual_tonic_note}': {exc}",
            )

    y = np.asarray(y_mono, dtype=np.float32)
    if y.size == 0 or sr <= 0 or float(np.max(np.abs(y))) < 1e-5:
        return TonicEstimationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            limitations=["Silent or near-zero amplitude audio has no detectable tonic."],
            unable_to_determine_reason="Audio signal is silent or near-zero amplitude.",
        )

    # High-resolution CQT: 60 bins/octave (20 cents/bin) across 4 octaves starting at C2 (65.41 Hz)
    bins_per_oct = 60
    n_octaves = 4
    fmin = float(librosa.note_to_hz("C2"))
    hop_length = 1024
    # Cap length analyzed for CQT to 90s for fast CPU execution while keeping rich drone context
    max_samples = min(len(y), int(90 * sr))
    y_seg = y[:max_samples]

    cqt = np.abs(
        librosa.cqt(
            y_seg,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin,
            n_bins=bins_per_oct * n_octaves,
            bins_per_octave=bins_per_oct,
        )
    )
    cqt_freqs = librosa.cqt_frequencies(
        n_bins=bins_per_oct * n_octaves, fmin=fmin, bins_per_octave=bins_per_oct
    )

    # 1. Harmonic summation over harmonics 1..5 to emphasize true fundamentals & tanpura harmonics
    n_bins = cqt.shape[0]
    salience = np.zeros_like(cqt)
    for h in range(1, 6):
        shift = int(round(bins_per_oct * np.log2(h)))
        weight = 1.0 / (h ** 0.85)
        if shift == 0:
            salience += weight * cqt
        elif shift < n_bins:
            salience[: n_bins - shift] += weight * cqt[shift:]

    # Normalize per frame
    frame_max = np.max(salience, axis=0, keepdims=True)
    active_frames = frame_max[0] > 1e-6
    if not np.any(active_frames):
        return TonicEstimationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            unable_to_determine_reason="No pitched harmonic salience found.",
        )
    sal_norm = salience[:, active_frames] / np.maximum(frame_max[:, active_frames], 1e-8)

    # 2. Temporal drone constancy: low temporal CV + high median presence across frames
    median_sal = np.median(sal_norm, axis=1)
    mean_sal = np.mean(sal_norm, axis=1)

    # 3. F0 phrase-histogram support (folded to 60 bins within [90, 380] Hz range)
    f0_hist = np.zeros(n_bins, dtype=np.float64)
    if f0_hz is not None and voiced_mask is not None and np.any(voiced_mask):
        valid_f0 = f0_hz[voiced_mask]
        valid_f0 = valid_f0[np.isfinite(valid_f0) & (valid_f0 > 0)]
        if valid_f0.size > 0:
            bin_idx = np.round(bins_per_oct * np.log2(valid_f0 / fmin)).astype(int)
            bin_idx = np.clip(bin_idx, 0, n_bins - 1)
            for b in bin_idx:
                f0_hist[b] += 1.0
            # Fold octave support onto candidate bins
            if np.max(f0_hist) > 0:
                f0_hist /= np.max(f0_hist)

    # Evaluate candidate tonic bins within typical Indian art music tonic range: [90 Hz, 380 Hz]
    pa_shift = int(round(bins_per_oct * np.log2(1.5)))  # +702 cents (Pancham / fifth)
    oct_shift = bins_per_oct  # +1200 cents (Tara Sa)
    cand_mask = (cqt_freqs >= 90.0) & (cqt_freqs <= 380.0)
    cand_indices = np.where(cand_mask)[0]

    scores = np.zeros(len(cand_indices), dtype=np.float64)
    drone_scores = np.zeros(len(cand_indices), dtype=np.float64)
    f0_supports = np.zeros(len(cand_indices), dtype=np.float64)

    for idx_pos, b in enumerate(cand_indices):
        sa_presence = float(mean_sal[b])
        sa_drone = float(median_sal[b])
        pa_presence = float(median_sal[b + pa_shift]) if (b + pa_shift) < n_bins else 0.0
        oct_presence = float(mean_sal[b + oct_shift]) if (b + oct_shift) < n_bins else 0.0
        # Also aggregate F0 support across octaves of this pitch class
        f0_sup = float(f0_hist[b])
        if b + oct_shift < n_bins:
            f0_sup += 0.7 * float(f0_hist[b + oct_shift])
        if b - oct_shift >= 0:
            f0_sup += 0.5 * float(f0_hist[b - oct_shift])

        drone_ev = 0.60 * sa_drone + 0.40 * pa_presence
        total_sc = 0.40 * sa_presence + 0.35 * drone_ev + 0.15 * oct_presence + 0.10 * min(1.0, f0_sup)
        scores[idx_pos] = total_sc
        drone_scores[idx_pos] = drone_ev
        f0_supports[idx_pos] = min(1.0, f0_sup)

    # Peak pick distinct pitch-class candidates separated by >= 3 bins (~60 cents)
    order = np.argsort(scores)[::-1]
    selected: list[TonicCandidate] = []
    max_sc = float(np.max(scores)) if scores.size else 1.0
    med_sc = float(np.median(scores)) if scores.size else 0.0

    for pos in order:
        b = int(cand_indices[pos])
        hz = float(cqt_freqs[b])
        if any(abs(1200.0 * np.log2(hz / c.tonic_hz)) < 75.0 for c in selected):
            continue
        selected.append(
            TonicCandidate(
                tonic_hz=round(hz, 2),
                note_name=_hz_to_note_safe(hz),
                salience_score=round(float(scores[pos] / max(max_sc, 1e-9)), 4),
                drone_evidence_score=round(float(drone_scores[pos]), 4),
                pitch_histogram_support=round(float(f0_supports[pos]), 4),
            )
        )
        if len(selected) >= 4:
            break

    if not selected or max_sc < 0.08:
        return TonicEstimationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            limitations=["Insufficient harmonic salience or tanpura drone support to estimate Sa."],
            unable_to_determine_reason="Tonic salience fell below minimum threshold.",
        )

    top = selected[0]
    # Reliability combines prominence over background median + gap to #2 candidate + drone evidence
    prominence = (max_sc - med_sc) / max(max_sc, 1e-9)
    gap = (1.0 - selected[1].salience_score) if len(selected) > 1 else 0.5
    reliability = round(min(1.0, max(0.0, 0.45 * prominence + 0.30 * min(1.0, gap * 2.5) + 0.25 * min(1.0, top.drone_evidence_score * 2.0))), 3)

    if reliability >= 0.65:
        rel_label = "high"
    elif reliability >= 0.40:
        rel_label = "moderate"
    else:
        rel_label = "low_ambiguous"

    return TonicEstimationResult(
        status=ModuleStatus.COMPLETED if reliability >= 0.30 else ModuleStatus.PARTIAL,
        display_status=f"{top.note_name} ({top.tonic_hz:.1f} Hz)",
        method="harmonic_salience_drone_histogram",
        manual_override_used=False,
        estimated_tonic_hz=top.tonic_hz,
        note_name=top.note_name,
        reliability_score=reliability,
        reliability_label=rel_label,
        candidates=selected,
        supporting_measurements={
            "cqt_bins_per_octave": bins_per_oct,
            "search_range_hz": [90.0, 380.0],
            "prominence_ratio": round(prominence, 3),
            "drone_evidence_score": top.drone_evidence_score,
        },
        limitations=[
            "Automated Sa estimation can experience fifth (Pa) or octave ambiguity in unaccompanied or modulated recordings; use Manual Sa Override if known.",
        ],
    )
