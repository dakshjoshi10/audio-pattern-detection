"""Phase 5 Indian Classical Music & Multiple-Raag Intelligence Orchestrator."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from core.schemas import (
    FutureModuleResult,
    ModuleStatus,
    RaagIntelligenceResult,
)
from engines.melody_extraction import extract_predominant_melody
from engines.pakad_matching import load_raag_catalog
from engines.raag_classifier import classify_raag_reference_based
from engines.raag_features import extract_raag_feature_vector
from engines.raag_segmentation import segment_multiple_raags
from engines.swara_analysis import analyze_swaras
from engines.tonic_estimation import estimate_tonic


def load_seed_raag_catalog() -> dict[str, Any]:
    """Backward-compatible wrapper returning both full catalog and tradition splits."""
    cat = load_raag_catalog()
    raags = cat.get("raags", [])
    return {
        **cat,
        "hindustani_examples": [r for r in raags if r.get("tradition") == "Hindustani"],
        "carnatic_examples": [r for r in raags if r.get("tradition") == "Carnatic"],
    }


def analyze_raag(
    y_mono: np.ndarray,
    sr: int,
    isolated_vocal_arrays: Optional[dict[str, Any]] = None,
    y_isolated_vocal: Optional[np.ndarray] = None,
    vocal_sr: Optional[int] = None,
    manual_tonic_hz: Optional[float] = None,
    manual_tonic_note: Optional[str] = None,
    tradition_filter: str = "auto",
    melody_source: str = "auto",
    window_sec: float = 20.0,
    hop_sec: float = 10.0,
    min_segment_sec: float = 15.0,
    enabled: bool = True,
) -> RaagIntelligenceResult:
    """Execute full Phase 5 Raag intelligence pipeline cleanly and independently of Streamlit."""
    base_limitations = [
        "Reference-based experimental analysis only: no supervised Raag classifier has been trained yet because an appropriately licensed labelled Raag audio dataset is not bundled.",
        "Scores are uncalibrated heuristic/DTW alignment scores, NOT calibrated probabilities.",
        "Multiple-Raag transition markers are experimental and have not yet been validated on labelled multi-Raag recordings.",
    ]

    if not enabled:
        return RaagIntelligenceResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            recognition_outcome="disabled",
            tradition_filter=tradition_filter,
            limitations=base_limitations,
        )

    t0 = time.perf_counter()

    # 1. Extract predominant melody (reusing Phase 4 vocal stem if present, else HPSS harmonic)
    mel_res, raw_mel = extract_predominant_melody(
        y_mono=y_mono,
        sr=sr,
        source_mode=melody_source,
        isolated_vocal_arrays=isolated_vocal_arrays,
        y_isolated_vocal=y_isolated_vocal,
        vocal_sr=vocal_sr,
    )

    # 2. Estimate tonic (Sa) or apply manual override
    tonic_res = estimate_tonic(
        y_mono=y_mono,
        sr=sr,
        f0_hz=raw_mel.get("f0") if raw_mel else None,
        voiced_mask=raw_mel.get("voiced_mask") if raw_mel else None,
        manual_tonic_hz=manual_tonic_hz,
        manual_tonic_note=manual_tonic_note,
    )

    if mel_res.status == ModuleStatus.UNABLE_TO_DETERMINE or not raw_mel:
        return RaagIntelligenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Insufficient melody",
            recognition_outcome="insufficient_melodic_evidence",
            tradition_filter=tradition_filter,
            tonic=tonic_res,
            melody=mel_res,
            limitations=base_limitations,
            unable_to_determine_reason=mel_res.unable_to_determine_reason or "Melody contour unavailable.",
            inference_time_sec=round(time.perf_counter() - t0, 3),
        )

    if tonic_res.status == ModuleStatus.UNABLE_TO_DETERMINE or tonic_res.estimated_tonic_hz is None:
        return RaagIntelligenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to estimate Sa",
            recognition_outcome="unable_to_determine_tonic",
            tradition_filter=tradition_filter,
            tonic=tonic_res,
            melody=mel_res,
            limitations=base_limitations,
            unable_to_determine_reason=tonic_res.unable_to_determine_reason or "Tonic (Sa) could not be determined.",
            inference_time_sec=round(time.perf_counter() - t0, 3),
        )

    # 3. Tonic-relative Swara & continuous cent analysis
    swara_res, raw_swara = analyze_swaras(raw_mel, tonic_hz=tonic_res.estimated_tonic_hz)
    if swara_res.status != ModuleStatus.COMPLETED or not raw_swara:
        return RaagIntelligenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Insufficient Swara events",
            recognition_outcome="insufficient_melodic_evidence",
            tradition_filter=tradition_filter,
            tonic=tonic_res,
            melody=mel_res,
            swara=swara_res,
            limitations=base_limitations,
            unable_to_determine_reason=swara_res.unable_to_determine_reason,
            inference_time_sec=round(time.perf_counter() - t0, 3),
        )

    # Compute normalized feature vector (ready for supervised training/inference)
    _ = extract_raag_feature_vector(swara_res, raw_swara)

    # 4. Reference-based candidate classification + Pakad DTW matching
    clf = classify_raag_reference_based(swara_res, raw_swara, tradition_filter=tradition_filter, top_k=5)

    # 5. Experimental multiple-Raag sliding-window segmentation
    segments, transitions = segment_multiple_raags(
        raw_melody=raw_mel,
        tonic_hz=tonic_res.estimated_tonic_hz,
        tradition_filter=tradition_filter,
        window_sec=window_sec,
        hop_sec=hop_sec,
        min_segment_sec=min_segment_sec,
    )

    prim = clf.get("primary_candidate")
    alts = clf.get("alternative_candidates", [])
    pakads = clf.get("pakad_matches", [])
    outcome = str(clf.get("recognition_outcome", "unable_to_determine"))
    status = clf.get("status", ModuleStatus.UNABLE_TO_DETERMINE)
    reason = clf.get("reason")

    recognized_segs = [s for s in segments if s.primary_raag_id is not None]
    distinct_seg_raags = {s.primary_raag_id for s in recognized_segs}

    if prim is not None:
        disp = f"{prim.name_en} ({prim.tradition} • Exp.)"
        # Expose structured reference IDs for future Phase 7 wellness lookup (NO medical claims here)
        wellness_refs = ["R8", "R9"] if "bhairavi" in prim.raag_id else ["R8"]
    elif len(distinct_seg_raags) >= 2 and len(recognized_segs) >= 2:
        # Medley / multi-Raag performance where global pitch histogram merges multiple Raag scales
        status = ModuleStatus.PARTIAL
        outcome = "multiple_raag_segments_experimental"
        disp = f"Multiple Raag Segments ({len(distinct_seg_raags)} • Exp.)"
        reason = (
            "Whole-track pitch-class profile merges notes across distinct sections; "
            "see Multiple-Raag Timeline for coherent per-segment candidates."
        )
        wellness_refs = []
    else:
        disp = "Unknown / Non-Raag" if outcome == "unknown_raag_or_non_raag" else "Unable to determine"
        wellness_refs = []

    return RaagIntelligenceResult(
        status=status,
        display_status=disp,
        recognition_outcome=outcome,
        tradition_filter=tradition_filter,
        primary_candidate=prim,
        alternative_candidates=alts,
        tonic=tonic_res,
        melody=mel_res,
        swara=swara_res,
        pakad_matches=pakads,
        segments=segments,
        transitions=transitions,
        wellness_reference_ids=wellness_refs,
        limitations=base_limitations,
        unable_to_determine_reason=reason,
        inference_time_sec=round(time.perf_counter() - t0, 3),
    )


def run_raag_detection(*_args, **_kwargs) -> FutureModuleResult:
    """Legacy wrapper retained only for backwards-compatibility checks."""
    return FutureModuleResult(
        module_name="raag_detection",
        status=ModuleStatus.NOT_CONFIGURED,
        display_status="Use analyze_raag()",
    )
