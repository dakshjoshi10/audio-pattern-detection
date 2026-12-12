"""Phase 5 Tonic-Normalized Melodic Feature Extraction for Raag Matching & Training."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.schemas import SwaraAnalysisResult
from engines.swara_analysis import SWARA_LABELS

FEATURE_NAMES: list[str] = (
    [f"occ_{s}" for s in SWARA_LABELS]
    + [f"dur_{s}" for s in SWARA_LABELS]
    + [f"diag_or_in_{s}" for s in SWARA_LABELS]
    + [
        "asc_desc_ratio",
        "meend_glide_density",
        "andolan_count_norm",
        "kan_rate",
        "active_swara_count_norm",
    ]
)


def extract_raag_feature_vector(
    swara_res: SwaraAnalysisResult,
    raw_swara: dict[str, Any],
) -> np.ndarray:
    """Build a 41-dim tonic-normalized melodic feature vector invariant to Sa transposition."""
    occ = np.array([swara_res.swara_occupancy_pct.get(s, 0.0) / 100.0 for s in SWARA_LABELS], dtype=np.float32)

    durs = np.array([swara_res.swara_mean_duration_sec.get(s, 0.0) for s in SWARA_LABELS], dtype=np.float32)
    max_d = float(np.max(durs)) if float(np.max(durs)) > 1e-6 else 1.0
    durs_norm = durs / max_d

    trans_probs = raw_swara.get("trans_probs")
    if trans_probs is not None and np.asarray(trans_probs).shape == (12, 12):
        # Incoming transition weight per Swara (nyas/landing prominence)
        in_weight = np.sum(np.asarray(trans_probs, dtype=np.float32), axis=0)
        if float(np.max(in_weight)) > 1e-6:
            in_weight = in_weight / float(np.max(in_weight))
    else:
        in_weight = np.zeros(12, dtype=np.float32)

    asc = float(swara_res.ascending_transitions)
    desc = float(swara_res.descending_transitions)
    asc_ratio = asc / max(1.0, asc + desc)

    orn = swara_res.ornamentation_indicators
    meend = min(1.0, float(orn.get("meend_glide_density_per_sec", 0.0)) / 10.0)
    andolan = min(1.0, float(orn.get("andolan_oscillating_sustains", 0.0)) / 10.0)
    total_ev = max(1.0, float(orn.get("total_swara_events", 1.0)))
    kan_rate = min(1.0, float(orn.get("kan_brief_touch_count", 0.0)) / total_ev)
    active_swaras = float(np.sum(occ > 0.03)) / 12.0

    scalars = np.array([asc_ratio, meend, andolan, kan_rate, active_swaras], dtype=np.float32)
    return np.concatenate([occ, durs_norm, in_weight, scalars], axis=0)
