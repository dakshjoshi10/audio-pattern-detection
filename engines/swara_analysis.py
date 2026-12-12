"""Phase 5 Tonic-Relative Swara & Continuous Intonation Analysis Engine.

Converts absolute F0 (Hz) into continuous Sa-relative cents:
    relative_cents = 1200 * log2(pitch_hz / tonic_hz)
Retains microtonal cent distributions and continuous pitch movement alongside
discrete 12-Swara candidate occupancy, note durations, transitions, and ornamentation.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.schemas import ModuleStatus, SwaraAnalysisResult

SWARA_LABELS: tuple[str, ...] = ("S", "r", "R", "g", "G", "m", "M", "P", "d", "D", "n", "N")


def cents_to_swara_index(cents: float, tolerance_cents: float = 48.0) -> Optional[int]:
    """Map continuous Sa-relative cents to nearest 12-Swara index [0..11], or None if outside tolerance."""
    pc_cents = cents % 1200.0
    nearest_semi = int(round(pc_cents / 100.0)) % 12
    target_c = nearest_semi * 100.0
    diff = abs(((pc_cents - target_c + 600.0) % 1200.0) - 600.0)
    if diff <= tolerance_cents:
        return nearest_semi
    return None


def analyze_swaras(
    raw_melody: dict[str, Any],
    tonic_hz: Optional[float],
) -> tuple[SwaraAnalysisResult, dict[str, Any]]:
    """Compute Sa-relative cent contour, Swara occupancy, transitions, and ornamentation."""
    if tonic_hz is None or tonic_hz <= 0:
        return (
            SwaraAnalysisResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="No tonic (Sa)",
                unable_to_determine_reason="Valid tonic (Sa) frequency is required for relative Swara analysis.",
            ),
            {},
        )

    if not raw_melody or "f0" not in raw_melody:
        return (
            SwaraAnalysisResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="No melody contour",
                tonic_hz=tonic_hz,
                unable_to_determine_reason="Predominant melody contour unavailable.",
            ),
            {},
        )

    f0 = np.asarray(raw_melody["f0"], dtype=np.float64)
    voiced_mask = np.asarray(raw_melody["voiced_mask"], dtype=bool)
    times = np.asarray(raw_melody["times"], dtype=np.float64)
    frame_dt = float(raw_melody["frame_dt"])

    if np.sum(voiced_mask) < 8:
        return (
            SwaraAnalysisResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Insufficient voiced frames",
                tonic_hz=tonic_hz,
                unable_to_determine_reason="Insufficient voiced pitch frames for Swara analysis.",
            ),
            {},
        )

    rel_cents = np.full(len(f0), np.nan, dtype=np.float64)
    rel_cents[voiced_mask] = 1200.0 * np.log2(np.maximum(f0[voiced_mask], 1.0) / float(tonic_hz))

    # Continuous cent histogram across [0, 1200) in 20-cent bins (60 bins)
    valid_c = rel_cents[voiced_mask]
    pc_cents = np.mod(valid_c, 1200.0)
    hist_counts, edges = np.histogram(pc_cents, bins=60, range=(0.0, 1200.0))
    hist_weights = hist_counts.astype(np.float64) / max(1, int(np.sum(hist_counts)))
    bin_centers = [round(float((edges[i] + edges[i + 1]) * 0.5), 1) for i in range(len(hist_counts))]

    # Map frames to discrete Swara candidates while preserving continuous cents
    swara_idx_frames: list[Optional[int]] = [
        cents_to_swara_index(float(c)) if (ok and np.isfinite(c)) else None
        for c, ok in zip(rel_cents, voiced_mask)
    ]

    # Occupancy % across 12 Swaras
    assigned = [idx for idx in swara_idx_frames if idx is not None]
    total_assigned = max(1, len(assigned))
    occupancy = {
        SWARA_LABELS[i]: round((assigned.count(i) / total_assigned) * 100.0, 2)
        for i in range(12)
    }

    # Run-length compression for sustained Swara events (>= 3 frames ~ 70 ms)
    events: list[dict[str, Any]] = []
    cur_idx: Optional[int] = None
    cur_start_i = 0
    cur_cents: list[float] = []

    for i, s_idx in enumerate(swara_idx_frames):
        if s_idx is not None and s_idx == cur_idx:
            cur_cents.append(float(rel_cents[i]))
        else:
            if cur_idx is not None and (i - cur_start_i) >= 3:
                dur = (i - cur_start_i) * frame_dt
                events.append(
                    {
                        "swara_idx": cur_idx,
                        "swara": SWARA_LABELS[cur_idx],
                        "start_sec": round(float(times[cur_start_i]), 3),
                        "end_sec": round(float(times[i - 1] + frame_dt), 3),
                        "duration_sec": round(dur, 3),
                        "mean_cents": round(float(np.mean(cur_cents)), 1),
                        "cents_std": round(float(np.std(cur_cents)), 1),
                    }
                )
            cur_idx = s_idx
            cur_start_i = i
            cur_cents = [float(rel_cents[i])] if s_idx is not None else []
    if cur_idx is not None and (len(swara_idx_frames) - cur_start_i) >= 3:
        dur = (len(swara_idx_frames) - cur_start_i) * frame_dt
        events.append(
            {
                "swara_idx": cur_idx,
                "swara": SWARA_LABELS[cur_idx],
                "start_sec": round(float(times[cur_start_i]), 3),
                "end_sec": round(float(times[-1] + frame_dt), 3),
                "duration_sec": round(dur, 3),
                "mean_cents": round(float(np.mean(cur_cents)), 1),
                "cents_std": round(float(np.std(cur_cents)), 1),
            }
        )

    # Mean duration per Swara
    dur_buckets: dict[str, list[float]] = {lbl: [] for lbl in SWARA_LABELS}
    for ev in events:
        dur_buckets[ev["swara"]].append(ev["duration_sec"])
    mean_durations = {
        lbl: round(float(np.mean(vals)), 3) if vals else 0.0
        for lbl, vals in dur_buckets.items()
    }

    # Ascending / descending transitions, interval histogram & 12x12 transition matrix
    trans_counts = np.zeros((12, 12), dtype=np.float64)
    asc_count = 0
    desc_count = 0
    interval_hist: dict[str, int] = {}
    seq_labels: list[str] = []
    seq_indices: list[int] = []

    for idx_ev, ev in enumerate(events):
        seq_labels.append(ev["swara"])
        seq_indices.append(ev["swara_idx"])
        if idx_ev == 0:
            continue
        prev = events[idx_ev - 1]
        if prev["start_sec"] >= 0 and (ev["start_sec"] - prev["end_sec"]) <= 0.6:
            diff_c = ev["mean_cents"] - prev["mean_cents"]
            if abs(diff_c) < 1500.0:
                trans_counts[prev["swara_idx"], ev["swara_idx"]] += 1.0
                if diff_c > 25.0:
                    asc_count += 1
                elif diff_c < -25.0:
                    desc_count += 1
                semi_step = int(round(diff_c / 100.0))
                if -12 <= semi_step <= 12 and semi_step != 0:
                    key = f"{semi_step:+d}"
                    interval_hist[key] = interval_hist.get(key, 0) + 1

    # Row-normalize transition matrix
    row_sums = np.sum(trans_counts, axis=1, keepdims=True)
    trans_probs = np.where(row_sums > 0, trans_counts / np.maximum(row_sums, 1.0), 0.0)
    trans_mat_list = [[round(float(x), 4) for x in row] for row in trans_probs]

    # Sustained patterns (>= 0.25s)
    sustained = sorted([e for e in events if e["duration_sec"] >= 0.25], key=lambda x: x["duration_sec"], reverse=True)[:12]

    # Ornamentation indicators: glides (meend), oscillations (andolan), brief grace notes (kan)
    meend_glides = 0
    for i in range(1, len(rel_cents)):
        if voiced_mask[i] and voiced_mask[i - 1]:
            step = abs(float(rel_cents[i] - rel_cents[i - 1]))
            if 18.0 <= step <= 110.0:
                meend_glides += 1
    voiced_dur = float(np.sum(voiced_mask) * frame_dt)
    kan_touches = sum(1 for e in events if e["duration_sec"] <= 0.14)
    andolan_cands = sum(1 for e in events if e["duration_sec"] >= 0.35 and e["cents_std"] >= 18.0)

    ornamentation = {
        "meend_glide_density_per_sec": round(meend_glides / max(0.5, voiced_dur), 2),
        "andolan_oscillating_sustains": andolan_cands,
        "kan_brief_touch_count": kan_touches,
        "total_swara_events": len(events),
    }

    # Downsample timeline for UI
    if len(times) > 700:
        idx_p = np.linspace(0, len(times) - 1, 700, dtype=int)
        t_out = times[idx_p]
        c_out = rel_cents[idx_p]
        s_out = [swara_idx_frames[i] for i in idx_p]
    else:
        t_out, c_out, s_out = times, rel_cents, swara_idx_frames

    res = SwaraAnalysisResult(
        status=ModuleStatus.COMPLETED,
        display_status="Completed",
        tonic_hz=round(float(tonic_hz), 2),
        relative_cents_times_sec=[round(float(x), 4) for x in t_out],
        relative_cents=[round(float(c), 1) if np.isfinite(c) else None for c in c_out],
        swara_labels_timeline=[SWARA_LABELS[idx] if idx is not None else None for idx in s_out],
        swara_occupancy_pct=occupancy,
        swara_mean_duration_sec=mean_durations,
        cent_histogram_bins=bin_centers,
        cent_histogram_weights=[round(float(w), 5) for w in hist_weights],
        ascending_transitions=asc_count,
        descending_transitions=desc_count,
        interval_distribution=interval_hist,
        sustained_swara_patterns=sustained,
        ornamentation_indicators=ornamentation,
        transition_matrix_labels=list(SWARA_LABELS),
        transition_matrix=trans_mat_list,
        detected_swara_sequence=seq_labels[:250],
        limitations=[
            "Continuous cent contours preserve microtonal intonation; discrete 12-Swara assignments (±48c tolerance) are structural approximations.",
        ],
    )
    raw_swara = {
        "events": events,
        "seq_indices": seq_indices,
        "trans_probs": trans_probs,
        "occupancy_vec": np.array([occupancy[lbl] / 100.0 for lbl in SWARA_LABELS], dtype=np.float64),
    }
    return res, raw_swara
