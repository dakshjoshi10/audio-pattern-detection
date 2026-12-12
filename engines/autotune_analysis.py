"""Phase 4 Experimental Auto-Tune and Pitch-Correction Evidence Estimator.

Scientific & Product Boundaries:
- Uses multiple pitch-contour indicators rather than a single threshold.
- Valid output categories:
    1. 'Strong evidence of pitch correction' (GATED OFF until independent labelled validation exists)
    2. 'Possible evidence of pitch correction'
    3. 'No strong evidence detected'
    4. 'Unable to determine'
- Never claims a specific commercial plugin or software (e.g., Auto-Tune, Melodyne) was used.
- Never reports uncalibrated scores as calibrated probabilities.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.schemas import AutoTuneEvidenceResult, ModuleStatus
from engines.vocal_analysis import measure_vibrato_on_contour

VALID_AUTOTUNE_CATEGORIES = (
    "Strong evidence of pitch correction",
    "Possible evidence of pitch correction",
    "No strong evidence detected",
    "Unable to determine",
)

_STANDARD_ALTERNATIVE_EXPLANATIONS = [
    "Naturally accurate intonation or classically trained sustained pitch control.",
    "Manual studio pitch editing or vocal comping rather than real-time automatic correction.",
    "Source-separation bleed or spectral artifacts distorting F0 frame estimates.",
    "Melodic phrasing with deliberate staccato/stepwise jumps (e.g., classical gamaka or arpeggios).",
]


def _analyze_pitch_indicators(
    f0: np.ndarray,
    voiced_mask: np.ndarray,
    voiced_probs: np.ndarray,
    frame_dt: float,
) -> dict[str, Any]:
    """Compute multi-indicator pitch-correction measurements on reliable voiced frames."""
    valid_f0 = f0[voiced_mask]
    # Convert Hz to continuous MIDI note numbers (A4 = 69 = 440 Hz)
    midi = 69.0 + 12.0 * np.log2(np.maximum(valid_f0, 1.0) / 440.0)
    nearest_midi = np.round(midi)
    cent_dev = (midi - nearest_midi) * 100.0
    abs_cent_dev = np.abs(cent_dev)

    mean_abs_dev = float(np.mean(abs_cent_dev))
    near_grid_ratio = float(np.mean(abs_cent_dev <= 12.0))  # within +/-12 cents of 12-TET

    # Identify sustained pitch segments (>= 0.22s contiguous voiced without large jumps > 70c)
    min_sustained_frames = max(5, int(round(0.22 / frame_dt)))
    sustained_stds: list[float] = []
    stabilized_count = 0
    total_sustained = 0

    full_midi = np.full(len(f0), np.nan, dtype=np.float64)
    full_midi[voiced_mask] = midi

    cur_seg: list[float] = []
    for i in range(len(full_midi)):
        val = full_midi[i]
        if np.isfinite(val):
            if not cur_seg or abs((val - cur_seg[-1]) * 100.0) <= 65.0:
                cur_seg.append(float(val))
            else:
                if len(cur_seg) >= min_sustained_frames:
                    total_sustained += 1
                    seg_std_c = float(np.std(np.array(cur_seg) * 100.0))
                    sustained_stds.append(seg_std_c)
                    if seg_std_c <= 11.0:
                        stabilized_count += 1
                cur_seg = [float(val)]
        else:
            if len(cur_seg) >= min_sustained_frames:
                total_sustained += 1
                seg_std_c = float(np.std(np.array(cur_seg) * 100.0))
                sustained_stds.append(seg_std_c)
                if seg_std_c <= 11.0:
                    stabilized_count += 1
            cur_seg = []
    if len(cur_seg) >= min_sustained_frames:
        total_sustained += 1
        seg_std_c = float(np.std(np.array(cur_seg) * 100.0))
        sustained_stds.append(seg_std_c)
        if seg_std_c <= 11.0:
            stabilized_count += 1

    median_sustained_std = float(np.median(sustained_stds)) if sustained_stds else None
    stabilized_ratio = float(stabilized_count / total_sustained) if total_sustained > 0 else 0.0

    # Abrupt vs smooth note transitions: step >= 80 cents within <= 60 ms (approx 2-3 frames)
    step_frames = max(1, int(round(0.06 / frame_dt)))
    abrupt_count = 0
    total_note_shifts = 0
    transition_durations_ms: list[float] = []

    i = 0
    while i + step_frames < len(full_midi):
        if np.isfinite(full_midi[i]) and np.isfinite(full_midi[i + step_frames]):
            delta_c = abs(float((full_midi[i + step_frames] - full_midi[i]) * 100.0))
            if 80.0 <= delta_c <= 1100.0:
                total_note_shifts += 1
                # Check if target settles immediately after jump
                if i + step_frames + 2 < len(full_midi) and np.isfinite(full_midi[i + step_frames + 2]):
                    settle_c = abs(float((full_midi[i + step_frames + 2] - full_midi[i + step_frames]) * 100.0))
                    if settle_c <= 18.0:
                        abrupt_count += 1
                        transition_durations_ms.append(round(step_frames * frame_dt * 1000.0, 1))
                i += step_frames + 1
                continue
        i += 1

    abrupt_ratio = float(abrupt_count / max(1, total_note_shifts)) if total_note_shifts > 0 else 0.0
    vib_rate, vib_extent, _ = measure_vibrato_on_contour(f0, voiced_mask, frame_dt)
    mean_vp = float(np.mean(voiced_probs[voiced_mask]))

    return {
        "mean_abs_cent_deviation": round(mean_abs_dev, 2),
        "near_12tet_grid_ratio_12c": round(near_grid_ratio, 4),
        "sustained_segments_analyzed": total_sustained,
        "median_sustained_pitch_std_cents": round(median_sustained_std, 2) if median_sustained_std is not None else None,
        "stabilized_segment_ratio": round(stabilized_ratio, 4),
        "note_shifts_detected": total_note_shifts,
        "abrupt_quantized_transitions": abrupt_count,
        "abrupt_transition_ratio": round(abrupt_ratio, 4),
        "median_abrupt_transition_ms": round(float(np.median(transition_durations_ms)), 1) if transition_durations_ms else None,
        "vibrato_detected": vib_rate is not None,
        "vibrato_rate_hz": vib_rate,
        "vibrato_extent_cents": vib_extent,
        "mean_voicing_reliability": round(mean_vp, 4),
    }


def analyze_pitch_correction_evidence(
    raw_vocal_arrays: dict[str, Any],
    input_source: str,
    vocal_to_accompaniment_db: Optional[float] = None,
    segment_sec: float = 5.0,
    enabled: bool = True,
    allow_calibrated_strong_evidence: bool = False,
) -> AutoTuneEvidenceResult:
    """Estimate experimental evidence of pitch correction using multiple acoustic indicators."""
    base_limitations = [
        "Experimental estimator only: has not yet been calibrated on an independent labelled benchmark of natural, manually edited, and automatically corrected vocals.",
        "This tool never claims to identify a specific commercial plugin or prove Auto-Tune software was used.",
        "Natural trained singing, vibrato variation, backing harmonies, and source-separation artifacts can mimic or mask pitch-correction cues.",
    ]

    if not enabled:
        return AutoTuneEvidenceResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            evidence_category="Unable to determine",
            limitations=base_limitations,
            unable_to_determine_reason="Pitch-correction evidence estimator was disabled in options.",
        )

    if input_source != "isolated_vocal_stem":
        return AutoTuneEvidenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            evidence_category="Unable to determine",
            data_quality_indicators={"input_source": input_source, "isolated_vocal_available": False},
            reasons_for_uncertainty=[
                "Source separation was not run; evaluating pitch correction on an unseparated polyphonic mix is unreliable."
            ],
            alternative_explanations=_STANDARD_ALTERNATIVE_EXPLANATIONS,
            limitations=base_limitations,
            unable_to_determine_reason="Isolated vocal stem is required; full-mix audio is inadequate for pitch-correction evidence.",
        )

    if not raw_vocal_arrays or "f0" not in raw_vocal_arrays:
        return AutoTuneEvidenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            evidence_category="Unable to determine",
            reasons_for_uncertainty=["No valid vocal F0 pitch contour was extracted."],
            limitations=base_limitations,
            unable_to_determine_reason="Vocal F0 contour unavailable (silent or non-vocal track).",
        )

    f0 = np.asarray(raw_vocal_arrays["f0"], dtype=np.float64)
    voiced_mask = np.asarray(raw_vocal_arrays["reliable_voiced_mask"], dtype=bool)
    voiced_probs = np.asarray(raw_vocal_arrays["voiced_probs"], dtype=np.float64)
    times = np.asarray(raw_vocal_arrays["times"], dtype=np.float64)
    frame_dt = float(raw_vocal_arrays["frame_dt"])

    voiced_sec = float(np.sum(voiced_mask) * frame_dt)
    if voiced_sec < 1.5 or np.sum(voiced_mask) < 25:
        return AutoTuneEvidenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            evidence_category="Unable to determine",
            data_quality_indicators={"voiced_duration_sec": round(voiced_sec, 2), "adequate_duration": False},
            reasons_for_uncertainty=[
                f"Only {voiced_sec:.2f}s of reliable voiced vocals detected (minimum 1.5s required)."
            ],
            alternative_explanations=_STANDARD_ALTERNATIVE_EXPLANATIONS,
            limitations=base_limitations,
            unable_to_determine_reason=f"Insufficient voiced vocal duration ({voiced_sec:.2f}s < 1.5s).",
        )

    m = _analyze_pitch_indicators(f0, voiced_mask, voiced_probs, frame_dt)
    mean_vp = m["mean_voicing_reliability"]

    bleed_risk = "low"
    uncertainty_reasons: list[str] = []
    if vocal_to_accompaniment_db is not None and vocal_to_accompaniment_db < -12.0:
        bleed_risk = "high"
        uncertainty_reasons.append(
            f"Low vocal-to-accompaniment ratio ({vocal_to_accompaniment_db:.1f} dB) increases risk of accompaniment bleed or separation artifacts."
        )
    if mean_vp < 0.58:
        uncertainty_reasons.append(
            f"Moderate pYIN voicing reliability ({mean_vp:.2f}); polyphonic harmonies or breathy vocals reduce F0 precision."
        )
    if m["sustained_segments_analyzed"] < 2:
        uncertainty_reasons.append("Few sustained vocal notes (>= 0.22s) available to measure note-internal pitch stabilization.")

    data_quality = {
        "input_source": input_source,
        "voiced_duration_sec": round(voiced_sec, 2),
        "mean_voicing_reliability": mean_vp,
        "vocal_to_accompaniment_db": vocal_to_accompaniment_db,
        "separation_bleed_risk": bleed_risk,
    }

    if bleed_risk == "high" and mean_vp < 0.52:
        return AutoTuneEvidenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            evidence_category="Unable to determine",
            supporting_measurements=m,
            data_quality_indicators=data_quality,
            reasons_for_uncertainty=uncertainty_reasons,
            alternative_explanations=_STANDARD_ALTERNATIVE_EXPLANATIONS,
            limitations=base_limitations,
            unable_to_determine_reason="High accompaniment-bleed risk and low voicing reliability prevent reliable estimation.",
        )

    # Multi-indicator experimental heuristic scoring (NOT a calibrated probability)
    ind_grid = 1.0 if m["near_12tet_grid_ratio_12c"] >= 0.72 else (0.5 if m["near_12tet_grid_ratio_12c"] >= 0.58 else 0.0)
    stab_ratio = m["stabilized_segment_ratio"]
    med_std = m["median_sustained_pitch_std_cents"]
    ind_stab = 1.0 if (stab_ratio >= 0.55 and med_std is not None and med_std <= 11.0) else (0.5 if stab_ratio >= 0.35 else 0.0)
    ind_abrupt = 1.0 if (m["abrupt_quantized_transitions"] >= 2 and m["abrupt_transition_ratio"] >= 0.35) else (0.5 if m["abrupt_quantized_transitions"] >= 1 else 0.0)
    ind_vib_absent = 0.5 if (not m["vibrato_detected"] and m["sustained_segments_analyzed"] >= 2) else 0.0

    # Combine normalized heuristic in [0, 1]
    heur_score = round(
        min(1.0, (0.30 * ind_grid + 0.35 * ind_stab + 0.25 * ind_abrupt + 0.10 * ind_vib_absent)),
        3,
    )

    # Require >= 2 active indicators for "Possible evidence of pitch correction"
    active_indicators = sum(1 for x in (ind_grid, ind_stab, ind_abrupt) if x >= 0.5)

    # Policy check: Strong evidence stays disabled until independent labelled validation exists
    if allow_calibrated_strong_evidence and heur_score >= 0.85 and active_indicators == 3:
        category = "Strong evidence of pitch correction"
    elif heur_score >= 0.52 and active_indicators >= 2:
        category = "Possible evidence of pitch correction"
    else:
        category = "No strong evidence detected"

    # Segment-level evidence breakdown
    segments: list[dict[str, Any]] = []
    dur_total = float(times[-1]) if len(times) else 0.0
    n_segs = max(1, int(np.ceil(dur_total / max(1.0, segment_sec))))
    for s_idx in range(n_segs):
        s_t = round(s_idx * segment_sec, 2)
        e_t = round(min(dur_total, (s_idx + 1) * segment_sec), 2)
        mask_s = (times >= s_t) & (times < e_t)
        v_s = voiced_mask[mask_s]
        if np.sum(v_s) < 10:
            segments.append(
                {
                    "start_sec": s_t,
                    "end_sec": e_t,
                    "category": "Unable to determine",
                    "near_grid_ratio": None,
                    "stabilized_ratio": None,
                    "note": "Insufficient voiced frames in segment.",
                }
            )
            continue
        sm = _analyze_pitch_indicators(f0[mask_s], v_s, voiced_probs[mask_s], frame_dt)
        seg_cat = (
            "Possible indicators"
            if (sm["near_12tet_grid_ratio_12c"] >= 0.65 and (sm["stabilized_segment_ratio"] >= 0.45 or sm["abrupt_quantized_transitions"] >= 1))
            else "No strong indicators"
        )
        segments.append(
            {
                "start_sec": s_t,
                "end_sec": e_t,
                "category": seg_cat,
                "near_grid_ratio": sm["near_12tet_grid_ratio_12c"],
                "stabilized_ratio": sm["stabilized_segment_ratio"],
                "abrupt_transitions": sm["abrupt_quantized_transitions"],
                "median_sustained_std_cents": sm["median_sustained_pitch_std_cents"],
            }
        )

    if category == "No strong evidence detected":
        uncertainty_reasons.append(
            "Absence of strong detected indicators does not prove that no manual or subtle pitch editing occurred."
        )

    return AutoTuneEvidenceResult(
        status=ModuleStatus.COMPLETED,
        display_status=category,
        evidence_category=category,
        experimental_heuristic_score=heur_score,
        supporting_measurements=m,
        segments=segments,
        data_quality_indicators=data_quality,
        alternative_explanations=_STANDARD_ALTERNATIVE_EXPLANATIONS,
        reasons_for_uncertainty=uncertainty_reasons,
        limitations=base_limitations,
    )


def run_autotune_analysis(*_args, **_kwargs) -> AutoTuneEvidenceResult:
    """Backward-compatible helper returning Unable to determine when no vocal stem exists."""
    return AutoTuneEvidenceResult(
        status=ModuleStatus.UNABLE_TO_DETERMINE,
        display_status="Unable to determine",
        evidence_category="Unable to determine",
        unable_to_determine_reason="No isolated vocal stem provided.",
    )
