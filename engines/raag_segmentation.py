"""Phase 5 Experimental Multiple-Raag Temporal Segmentation & Transition Detection."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.schemas import ModuleStatus, RaagSegmentResult, RaagTransitionMarker
from engines.raag_classifier import classify_raag_reference_based
from engines.swara_analysis import analyze_swaras


def segment_multiple_raags(
    raw_melody: dict[str, Any],
    tonic_hz: Optional[float],
    tradition_filter: str = "auto",
    window_sec: float = 20.0,
    hop_sec: float = 10.0,
    min_segment_sec: float = 15.0,
) -> tuple[list[RaagSegmentResult], list[RaagTransitionMarker]]:
    """Run sliding-window Raag candidate matching with temporal smoothing and transition markers.

    Does NOT force every segment to contain a Raag. Requires sustained melodic shift across
    merged windows before proposing an experimental transition marker.
    """
    if tonic_hz is None or tonic_hz <= 0 or not raw_melody or "times" not in raw_melody:
        return [], []

    times = np.asarray(raw_melody["times"], dtype=np.float64)
    f0 = np.asarray(raw_melody["f0"], dtype=np.float64)
    voiced_mask = np.asarray(raw_melody["voiced_mask"], dtype=bool)
    voiced_probs = np.asarray(raw_melody["voiced_probs"], dtype=np.float64)
    frame_dt = float(raw_melody["frame_dt"])

    if times.size == 0:
        return [], []

    total_dur = float(times[-1] + frame_dt)
    win = max(6.0, float(window_sec))
    hop = max(3.0, float(hop_sec))

    # Build window boundaries; if track is shorter than window, analyze single full-track window
    if total_dur <= win * 1.15:
        starts = [0.0]
    else:
        starts = np.arange(0.0, max(0.01, total_dur - win * 0.5), hop).tolist()

    raw_windows: list[RaagSegmentResult] = []
    for st in starts:
        ed = min(total_dur, st + win)
        if ed - st < 4.0 and raw_windows:
            continue
        mask = (times >= st) & (times < ed)
        if not np.any(mask):
            continue

        sub_melody = {
            "f0": f0[mask],
            "voiced_mask": voiced_mask[mask],
            "voiced_probs": voiced_probs[mask],
            "times": times[mask],
            "frame_dt": frame_dt,
        }
        sw_win, raw_sw_win = analyze_swaras(sub_melody, tonic_hz=tonic_hz)
        if sw_win.status != ModuleStatus.COMPLETED or len(raw_sw_win.get("events", [])) < 4:
            raw_windows.append(
                RaagSegmentResult(
                    start_sec=round(st, 2),
                    end_sec=round(ed, 2),
                    duration_sec=round(ed - st, 2),
                    status="insufficient_melodic_evidence",
                    primary_candidate="Unknown / Insufficient melody",
                    uncertainty_note="Segment lacks sustained pitched melody (silence, percussion solo, or unvoiced).",
                )
            )
            continue

        clf = classify_raag_reference_based(sw_win, raw_sw_win, tradition_filter=tradition_filter, top_k=3)
        prim = clf.get("primary_candidate")
        alts = clf.get("alternative_candidates", [])
        if prim is None:
            raw_windows.append(
                RaagSegmentResult(
                    start_sec=round(st, 2),
                    end_sec=round(ed, 2),
                    duration_sec=round(ed - st, 2),
                    status=str(clf.get("recognition_outcome", "unknown_or_non_raag")),
                    primary_candidate="Unknown / No reliable match",
                    alternative_candidates=[f"{a.name_en} ({a.score:.2f})" for a in alts[:2]],
                    uncertainty_note=str(clf.get("reason") or "Below rejection threshold."),
                )
            )
        else:
            raw_windows.append(
                RaagSegmentResult(
                    start_sec=round(st, 2),
                    end_sec=round(ed, 2),
                    duration_sec=round(ed - st, 2),
                    status=str(clf.get("recognition_outcome", "recognized_candidate")),
                    primary_candidate=prim.name_en,
                    primary_raag_id=prim.raag_id,
                    tradition=prim.tradition,
                    alternative_candidates=[f"{a.name_en} ({a.score:.2f})" for a in alts[:2]],
                    score=prim.score,
                    supporting_evidence="; ".join(prim.supporting_evidence[:2]),
                    uncertainty_note=(
                        "Multiple close candidates in window."
                        if clf.get("recognition_outcome") == "multiple_plausible_candidates"
                        else ""
                    ),
                )
            )

    if not raw_windows:
        return [], []

    # Temporal smoothing: single isolated 1-window blip surrounded by identical Raag is smoothed out
    smoothed = list(raw_windows)
    for i in range(1, len(raw_windows) - 1):
        prev_id = raw_windows[i - 1].primary_raag_id
        cur_id = raw_windows[i].primary_raag_id
        next_id = raw_windows[i + 1].primary_raag_id
        if prev_id is not None and prev_id == next_id and cur_id != prev_id:
            smoothed[i] = smoothed[i].model_copy(
                update={
                    "primary_candidate": raw_windows[i - 1].primary_candidate,
                    "primary_raag_id": prev_id,
                    "tradition": raw_windows[i - 1].tradition,
                    "status": raw_windows[i - 1].status,
                    "uncertainty_note": "Temporally smoothed across adjacent consistent context.",
                }
            )

    # Merge contiguous windows sharing the same primary_raag_id (or both Unknown)
    merged: list[RaagSegmentResult] = []
    for seg in smoothed:
        if not merged:
            merged.append(seg)
            continue
        last = merged[-1]
        same_id = (last.primary_raag_id == seg.primary_raag_id) and (last.primary_candidate == seg.primary_candidate)
        if same_id:
            new_ed = max(last.end_sec, seg.end_sec)
            avg_sc = (
                round(float(np.mean([x for x in (last.score, seg.score) if x is not None])), 4)
                if (last.score is not None or seg.score is not None)
                else None
            )
            merged[-1] = last.model_copy(
                update={
                    "end_sec": new_ed,
                    "duration_sec": round(new_ed - last.start_sec, 2),
                    "score": avg_sc,
                }
            )
        else:
            # Make boundary contiguous at midpoint of overlap
            if seg.start_sec < last.end_sec:
                mid = round((seg.start_sec + last.end_sec) * 0.5, 2)
                merged[-1] = last.model_copy(
                    update={"end_sec": mid, "duration_sec": round(mid - last.start_sec, 2)}
                )
                seg = seg.model_copy(
                    update={"start_sec": mid, "duration_sec": round(seg.end_sec - mid, 2)}
                )
            merged.append(seg)

    # Propose experimental transition markers ONLY between two distinct recognized segments >= min_segment_sec
    transitions: list[RaagTransitionMarker] = []
    for i in range(1, len(merged)):
        prev_s, cur_s = merged[i - 1], merged[i]
        if (
            prev_s.primary_raag_id is not None
            and cur_s.primary_raag_id is not None
            and prev_s.primary_raag_id != cur_s.primary_raag_id
            and prev_s.duration_sec >= min_segment_sec * 0.75
            and cur_s.duration_sec >= min_segment_sec * 0.75
        ):
            transitions.append(
                RaagTransitionMarker(
                    timestamp_sec=cur_s.start_sec,
                    from_raag=f"{prev_s.primary_candidate} ({prev_s.tradition})",
                    to_raag=f"{cur_s.primary_candidate} ({cur_s.tradition})",
                    score_delta=round(abs((cur_s.score or 0.0) - (prev_s.score or 0.0)), 3),
                )
            )

    return merged, transitions
