"""Phase 5 Reference-Based Melodic Phrase, Aroha/Avaroha & Pakad DTW Matcher."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Optional

import numpy as np

from core.config import get_config
from core.schemas import PakadMatchItem


@lru_cache(maxsize=1)
def load_raag_catalog() -> dict[str, Any]:
    """Load the expanded 40-Raag reference catalog (20 Hindustani, 20 Carnatic)."""
    cfg = get_config()
    path = cfg.data_dir / "raag_references" / "raag_catalog.json"
    if not path.exists():
        path = cfg.data_dir / "raag_references" / "seed_catalog.json"
    if not path.exists():
        return {"raags": [], "disclaimer": "", "catalog_status": "missing"}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _circular_swara_dist(a: int, b: int) -> float:
    """Normalized circular pitch-class distance in [0, 1] (max distance 6 semitones)."""
    diff = abs(int(a) - int(b)) % 12
    circ = min(diff, 12 - diff)
    return circ / 6.0


def subsequence_dtw_distance(pattern: list[int], sequence: list[int]) -> tuple[float, int, int]:
    """Find best matching contiguous subsequence of `sequence` aligning to `pattern`.

    Handles variable performance speed via DTW time warping.
    Returns (normalized_similarity in [0, 1], best_start_idx, best_end_idx).
    """
    m = len(pattern)
    n = len(sequence)
    if m < 2 or n < 2:
        return 0.0, 0, max(0, n - 1)

    # DP matrix of size (m+1, n+1); free start column (cost[0, j] = 0) for subsequence alignment
    dp = np.full((m + 1, n + 1), np.inf, dtype=np.float64)
    start_ptr = np.zeros((m + 1, n + 1), dtype=int)
    dp[0, :] = 0.0
    for j in range(n + 1):
        start_ptr[0, j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = _circular_swara_dist(pattern[i - 1], sequence[j - 1])
            # Standard DTW transitions: diag, up (warp pattern), left (warp sequence)
            choices = [
                (dp[i - 1, j - 1], start_ptr[i - 1, j - 1]),
                (dp[i - 1, j] + 0.15, start_ptr[i - 1, j]),
                (dp[i, j - 1] + 0.08, start_ptr[i, j - 1]),
            ]
            best_prev, best_st = min(choices, key=lambda x: x[0])
            dp[i, j] = cost + best_prev
            start_ptr[i, j] = best_st

    best_end = int(np.argmin(dp[m, 1:])) + 1
    best_cost = float(dp[m, best_end])
    best_start = int(start_ptr[m, best_end])

    # Normalize cost by path span
    span = max(m, best_end - best_start, 1)
    norm_cost = best_cost / float(span)
    similarity = float(max(0.0, min(1.0, 1.0 - norm_cost * 1.45)))

    # Guard against matching a tiny 1-note collapsed window
    matched_len = best_end - best_start
    if matched_len < max(2, int(0.45 * m)):
        similarity *= 0.65

    return round(similarity, 4), max(0, best_start), max(0, best_end - 1)


def match_raag_phrases(
    events: list[dict[str, Any]],
    tradition_filter: str = "auto",
    min_score: float = 0.62,
    max_results: int = 12,
) -> tuple[list[PakadMatchItem], dict[str, float]]:
    """Match extracted Swara events against curated Pakad, Aroha, and Avaroha patterns.

    Returns (top_phrase_matches, per_raag_best_phrase_score).
    """
    catalog = load_raag_catalog()
    raags = catalog.get("raags", [])
    if tradition_filter in {"Hindustani", "Carnatic"}:
        raags = [r for r in raags if r.get("tradition") == tradition_filter]

    seq = [int(ev["swara_idx"]) for ev in events]
    if len(seq) < 4:
        return [], {r["raag_id"]: 0.0 for r in raags}

    matches: list[PakadMatchItem] = []
    raag_best: dict[str, float] = {}

    for r in raags:
        rid = r["raag_id"]
        best_sc = 0.0

        candidates_patterns: list[tuple[list[int], str, str]] = []
        phrases = r.get("characteristic_phrases", [])
        phrases_txt = r.get("characteristic_phrases_text", [])
        for idx, pat in enumerate(phrases):
            txt = phrases_txt[idx] if idx < len(phrases_txt) else " ".join(str(x) for x in pat)
            candidates_patterns.append((pat, txt, "pakad"))

        if r.get("aroha"):
            candidates_patterns.append((r["aroha"], r.get("aroha_text", "Aroha"), "aroha"))
        if r.get("avaroha"):
            candidates_patterns.append((r["avaroha"], r.get("avaroha_text", "Avaroha"), "avaroha"))

        for pat, pat_txt, p_type in candidates_patterns:
            if len(pat) < 3 or len(seq) < len(pat):
                continue
            sim, s_idx, e_idx = subsequence_dtw_distance(pat, seq)
            if p_type == "pakad":
                best_sc = max(best_sc, sim)
            else:
                best_sc = max(best_sc, round(sim * 0.88, 4))

            if sim >= min_score and e_idx < len(events):
                st_t = float(events[s_idx]["start_sec"])
                ed_t = float(events[e_idx]["end_sec"])
                if ed_t > st_t:
                    matches.append(
                        PakadMatchItem(
                            raag_id=rid,
                            raag_name=r["name_en"],
                            tradition=r["tradition"],
                            matched_phrase_text=pat_txt,
                            phrase_type=p_type,
                            start_sec=round(st_t, 2),
                            end_sec=round(ed_t, 2),
                            match_score=sim,
                            supporting_evidence=(
                                f"Aligned {len(pat)}-swara {p_type} pattern to observed sequence "
                                f"({' '.join(events[k]['swara'] for k in range(s_idx, min(e_idx + 1, s_idx + 10)))})"
                            ),
                            limitations=[
                                "Reference-based DTW similarity score (not a calibrated probability); partial melodic echoes can match related Raags."
                            ],
                        )
                    )

        raag_best[rid] = round(best_sc, 4)

    matches.sort(key=lambda m: m.match_score, reverse=True)
    return matches[:max_results], raag_best
