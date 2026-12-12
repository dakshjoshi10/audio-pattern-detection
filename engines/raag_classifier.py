"""Phase 5 Reference-Based Experimental Raag Classifier & Open-Set Rejection Engine.

Important:
- Never identifies Raags using scale membership alone.
- Separates Hindustani and Carnatic candidates cleanly.
- Rejects non-Raag, chromatic/atonal, monotonous, or low-evidence audio into explicit unknown states.
- Clearly marks supervised classifier status as pending until a labelled audio corpus is supplied.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.schemas import (
    ModuleStatus,
    RaagCandidateItem,
    SwaraAnalysisResult,
)
from engines.pakad_matching import load_raag_catalog, match_raag_phrases
from engines.swara_analysis import SWARA_LABELS

_INDEX_BY_SWARA = {s: i for i, s in enumerate(SWARA_LABELS)}


def _important_swara_indices(raag_entry: dict[str, Any]) -> list[int]:
    imp = raag_entry.get("important_notes", {})
    indices: list[int] = []
    if "nyas_indices" in imp:
        indices.extend(int(x) for x in imp["nyas_indices"])
    for k in ("vadi", "samvadi"):
        val = imp.get(k)
        if isinstance(val, str) and val in _INDEX_BY_SWARA:
            indices.append(_INDEX_BY_SWARA[val])
    # Carnatic jeeva_swaras (strip digits like R2/G3/D1/N2 safely to map to 12-Swara index if possible)
    # Better: use raag's own swara_indices alignment via relative_swaras lookup!
    rel_swaras = raag_entry.get("relative_swaras", [])
    sw_indices = raag_entry.get("swara_indices", [])
    for j in imp.get("jeeva_swaras", []):
        if j in rel_swaras:
            pos = rel_swaras.index(j)
            if pos < len(sw_indices):
                indices.append(int(sw_indices[pos]))
    return list(dict.fromkeys(indices))


def _directional_transition_alignment(
    raag_entry: dict[str, Any],
    events: list[dict[str, Any]],
) -> float:
    """Measure how well observed ascending/descending Swara transitions obey Aroha & Avaroha grammar."""
    aroha = [int(x) for x in raag_entry.get("aroha", [])]
    avaroha = [int(x) for x in raag_entry.get("avaroha", [])]
    if len(aroha) < 3 or len(avaroha) < 3 or len(events) < 3:
        return 0.0

    asc_pairs = {(aroha[i], aroha[i + 1]) for i in range(len(aroha) - 1)}
    desc_pairs = {(avaroha[i], avaroha[i + 1]) for i in range(len(avaroha) - 1)}
    asc_set = set(aroha)
    desc_set = set(avaroha)

    obs_total = 0
    obs_aligned = 0.0
    for i in range(1, len(events)):
        prev_ev, cur_ev = events[i - 1], events[i]
        if cur_ev["start_sec"] - prev_ev["end_sec"] > 0.65:
            continue
        p_idx, c_idx = int(prev_ev["swara_idx"]), int(cur_ev["swara_idx"])
        if p_idx == c_idx:
            continue
        dc = cur_ev["mean_cents"] - prev_ev["mean_cents"]
        obs_total += 1
        if dc > 20.0:
            if (p_idx, c_idx) in asc_pairs:
                obs_aligned += 1.0
            elif p_idx in asc_set and c_idx in asc_set:
                obs_aligned += 0.55
        elif dc < -20.0:
            if (p_idx, c_idx) in desc_pairs:
                obs_aligned += 1.0
            elif p_idx in desc_set and c_idx in desc_set:
                obs_aligned += 0.55

    if obs_total == 0:
        return 0.0
    return round(min(1.0, obs_aligned / float(obs_total)), 4)


def classify_raag_reference_based(
    swara_res: SwaraAnalysisResult,
    raw_swara: dict[str, Any],
    tradition_filter: str = "auto",
    top_k: int = 5,
) -> dict[str, Any]:
    """Rank candidate Raags using Swara occupancy, Aroha/Avaroha transitions, Pakad DTW, and Nyas/Vadi.

    Applies explicit open-set rejection for non-Raag, atonal, or insufficient melodic inputs.
    """
    events = raw_swara.get("events", [])
    occ_vec = raw_swara.get("occupancy_vec")

    if swara_res.status != ModuleStatus.COMPLETED or occ_vec is None or len(events) < 4:
        return {
            "status": ModuleStatus.UNABLE_TO_DETERMINE,
            "recognition_outcome": "insufficient_melodic_evidence",
            "primary_candidate": None,
            "alternative_candidates": [],
            "pakad_matches": [],
            "reason": "Too few sustained Swara events (< 4) for melodic grammar matching.",
        }

    # Open-set check 1: Too monotonous (< 3 active Swaras with >= 4% occupancy)
    active_swaras = [i for i, w in enumerate(occ_vec) if w >= 0.04]
    if len(active_swaras) < 3:
        return {
            "status": ModuleStatus.UNABLE_TO_DETERMINE,
            "recognition_outcome": "insufficient_melodic_evidence",
            "primary_candidate": None,
            "alternative_candidates": [],
            "pakad_matches": [],
            "reason": f"Only {len(active_swaras)} active Swara class(es) detected (>= 4% occupancy); insufficient melodic structure for Raag identification.",
        }

    # Open-set check 2: Chromatic saturation (atonal/noisy/non-Raag pop modulation across >= 10 pitch classes)
    if len(active_swaras) >= 10:
        return {
            "status": ModuleStatus.UNABLE_TO_DETERMINE,
            "recognition_outcome": "non_raag_or_unknown",
            "primary_candidate": None,
            "alternative_candidates": [],
            "pakad_matches": [],
            "reason": f"Chromatic saturation ({len(active_swaras)}/12 pitch classes active >= 4%); audio appears chromatic, modulatory, or non-Raag.",
        }

    catalog = load_raag_catalog()
    raags = catalog.get("raags", [])
    if tradition_filter in {"Hindustani", "Carnatic"}:
        raags = [r for r in raags if r.get("tradition") == tradition_filter]

    pakad_matches, raag_phrase_scores = match_raag_phrases(
        events, tradition_filter=tradition_filter, min_score=0.58, max_results=12
    )

    ranked: list[RaagCandidateItem] = []
    for r in raags:
        rid = r["raag_id"]
        allowed = set(int(x) for x in r.get("swara_indices", []))
        if not allowed:
            continue

        # 1. Swara occupancy alignment: reward in-scale energy, penalize out-of-scale (varjit) energy heavily
        in_energy = float(sum(occ_vec[i] for i in allowed))
        out_energy = float(sum(occ_vec[i] for i in range(12) if i not in allowed))
        coverage = sum(1 for i in allowed if occ_vec[i] >= 0.025) / float(len(allowed))
        swara_score = max(0.0, min(1.0, (in_energy - 1.35 * out_energy) * 0.75 + 0.25 * coverage))

        # 2. Directional Aroha/Avaroha transition alignment
        trans_score = _directional_transition_alignment(r, events)

        # 3. Verified Pakad / characteristic phrase DTW alignment
        phrase_score = float(raag_phrase_scores.get(rid, 0.0))

        # 4. Vadi / Samvadi / Jeeva Swara nyas prominence
        imp_idx = _important_swara_indices(r)
        if imp_idx:
            nyas_score = min(1.0, float(sum(occ_vec[i] for i in imp_idx)) * 1.8)
        else:
            nyas_score = 0.5

        combined = round(
            0.35 * swara_score + 0.30 * trans_score + 0.25 * phrase_score + 0.10 * nyas_score,
            4,
        )

        # Build transparent evidence strings
        ev_notes = [
            f"In-scale Swara energy: {in_energy * 100:.1f}% (out-of-scale: {out_energy * 100:.1f}%)",
            f"Aroha/Avaroha transition alignment: {trans_score:.2f}",
        ]
        if phrase_score > 0:
            ev_notes.append(f"Best Pakad/phrase DTW similarity: {phrase_score:.2f}")

        ranked.append(
            RaagCandidateItem(
                raag_id=rid,
                name_en=r["name_en"],
                name_hi=r.get("name_hi", ""),
                name_gu=r.get("name_gu", ""),
                tradition=r["tradition"],
                classification=r.get("classification", ""),
                score=combined,
                swara_alignment_score=round(swara_score, 4),
                transition_alignment_score=round(trans_score, 4),
                phrase_match_score=round(phrase_score, 4),
                supporting_evidence=ev_notes,
                distinguishing_notes=r.get("distinguishing_characteristics", ""),
                traditional_context=r.get("traditional_context", ""),
            )
        )

    ranked.sort(key=lambda c: c.score, reverse=True)
    if not ranked:
        return {
            "status": ModuleStatus.UNABLE_TO_DETERMINE,
            "recognition_outcome": "unsupported_tradition",
            "primary_candidate": None,
            "alternative_candidates": [],
            "pakad_matches": [],
            "reason": "No reference Raag entries matched the selected tradition filter.",
        }

    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else None

    # Open-set rejection: require minimum composite score >= 0.52 (prevents forcing non-Raag tracks!)
    if top1.score < 0.52:
        return {
            "status": ModuleStatus.UNABLE_TO_DETERMINE,
            "recognition_outcome": "unknown_raag_or_non_raag",
            "primary_candidate": None,
            "alternative_candidates": ranked[:top_k],
            "pakad_matches": pakad_matches,
            "reason": (
                f"Top candidate '{top1.name_en}' scored {top1.score:.3f} (< 0.52 rejection threshold); "
                "melody may belong to an uncatalogued Raag, mixed composition, or non-Raag music."
            ),
        }

    # Check close ambiguity between top1 and top2 (e.g. same-scale Hindustani vs Carnatic or allied Raags)
    if top2 and (top1.score - top2.score) < 0.04:
        outcome = "multiple_plausible_candidates"
        status = ModuleStatus.PARTIAL
    else:
        outcome = "recognized_candidate_experimental"
        status = ModuleStatus.COMPLETED

    return {
        "status": status,
        "recognition_outcome": outcome,
        "primary_candidate": top1,
        "alternative_candidates": ranked[1:top_k],
        "pakad_matches": pakad_matches,
        "reason": None,
    }


def load_supervised_classifier(model_path: Optional[Path] = None) -> Optional[Any]:
    """Load an optional trained supervised Raag classifier artifact if present."""
    if model_path is None or not model_path.exists():
        return None
    import joblib

    return joblib.load(model_path)
