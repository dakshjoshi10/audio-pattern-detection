"""Phase 7 Music & Wellness Research Intelligence Engine.

Connects measured DSP features, optional AI tags, conditional Raag candidates, and lyrical
context with curated peer-reviewed research references and internal evidence levels (A–D).
Strictly educational and non-medical: never diagnoses, treats, prescribes, or fabricates
health outcomes or copyright/external song recommendations.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any, Optional

from core.config import get_config
from core.schemas import (
    AnalysisReport,
    FutureModuleResult,
    LibraryTrackRecommendation,
    ModuleStatus,
    UserListeningPreferences,
    WellnessEvidenceItem,
    WellnessIntelligenceResult,
    WellnessRaagAssociation,
)
from engines.evidence_evaluation import (
    LEVEL_C,
    LEVEL_D,
    evaluate_claim_evidence,
)
from engines.pakad_matching import load_raag_catalog
from engines.recommendation_engine import generate_wellness_context_suitability


@lru_cache(maxsize=1)
def load_wellness_research_catalog() -> dict[str, Any]:
    """Load curated research citations, evidence taxonomy, and Raag research map."""
    path = get_config().data_dir / "wellness_research" / "research_catalog.json"
    if not path.exists():
        return {
            "medical_safety_statement": (
                "This platform provides educational music analysis and research-informed listening suggestions. "
                "It does not provide medical diagnosis, treatment or guaranteed health benefits."
            ),
            "evidence_taxonomy": [],
            "research_references": [],
            "traditional_sources": [],
            "raag_research_links": {},
        }
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def lookup_raag_wellness(
    raag_entry: dict[str, Any],
    research_catalog: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Retrieve curated Level B/D research and Level C traditional notes for a single Raag catalog entry.

    Never invents wellness claims for unstudied Raags; returns
    'Insufficient verified research evidence' when absent.
    """
    cat = research_catalog or load_wellness_research_catalog()
    rid = str(raag_entry.get("raag_id", ""))
    links = cat.get("raag_research_links", {})
    trad_ctx = str(raag_entry.get("traditional_context") or "").strip()
    tradition = str(raag_entry.get("tradition") or "Unknown")

    ref_lookup = {r["id"]: r for r in cat.get("research_references", [])}
    link_info = links.get(rid)

    if link_info:
        r_ids = list(link_info.get("research_ids", []))
        refs = [ref_lookup[x] for x in r_ids if x in ref_lookup]
        return {
            "raag_id": rid,
            "raag_name": raag_entry.get("name_en", rid),
            "tradition": tradition,
            "traditional_context": trad_ctx or "No traditional Prahar/context note recorded.",
            "traditional_evidence_level": LEVEL_C if trad_ctx else LEVEL_D,
            "scientific_status": str(link_info.get("evidence_category", "Level B — Preliminary research")),
            "research_ids": r_ids,
            "references": refs,
            "population": str(link_info.get("population_note", "")),
            "findings_and_limitations": f"{link_info.get('findings_note', '')} Limitations: {link_info.get('limitations', '')}".strip(),
            "verification_status": str(raag_entry.get("verification_status", "curated_baseline_pending_musicologist_review")),
        }

    return {
        "raag_id": rid,
        "raag_name": raag_entry.get("name_en", rid),
        "tradition": tradition,
        "traditional_context": trad_ctx or "No traditional Prahar/context note recorded.",
        "traditional_evidence_level": LEVEL_C if trad_ctx else LEVEL_D,
        "scientific_status": "Insufficient verified research evidence",
        "research_ids": [],
        "references": [],
        "population": "No verified clinical/experimental study linked in catalog",
        "findings_and_limitations": "Insufficient verified research evidence supports wellness or clinical effects for this specific Raag.",
        "verification_status": str(raag_entry.get("verification_status", "curated_baseline_pending_musicologist_review")),
    }


def _build_conditional_raag_associations(
    report: AnalysisReport,
    research_catalog: dict[str, Any],
) -> tuple[list[WellnessRaagAssociation], list[str]]:
    """Evaluate Raag candidates conservatively, propagating tonic/supervised uncertainty."""
    raag = report.raag_intelligence
    warnings_out: list[str] = []

    if raag.status in {ModuleStatus.DISABLED, ModuleStatus.NOT_CONFIGURED}:
        return [], ["Raag intelligence was not run; Raag-conditioned research mapping skipped."]

    if raag.status == ModuleStatus.UNABLE_TO_DETERMINE and not raag.segments:
        return [], [f"Specific Raag associations suppressed: {raag.unable_to_determine_reason or 'Insufficient melodic evidence.'}"]

    if raag.tonic.reliability_score is not None and raag.tonic.reliability_score < 0.35 and not raag.tonic.manual_override_used:
        return [], [
            f"Specific Raag associations suppressed due to low tonic (Sa) reliability ({raag.tonic.reliability_score:.2f} < 0.35)."
        ]

    cat_map = {r["raag_id"]: r for r in load_raag_catalog().get("raags", [])}
    out: list[WellnessRaagAssociation] = []

    candidates_to_inspect = []
    if raag.primary_candidate is not None:
        candidates_to_inspect.append(("primary", raag.primary_candidate.raag_id, raag.primary_candidate.score, None))
    elif raag.segments:
        # Experimental medley segments — conditional reference lookup without segment-level efficacy scoring
        seen_seg_ids: set[str] = set()
        for seg in raag.segments:
            if seg.primary_raag_id and seg.primary_raag_id not in seen_seg_ids:
                seen_seg_ids.add(seg.primary_raag_id)
                candidates_to_inspect.append(("segment_experimental", seg.primary_raag_id, seg.score, f"{seg.start_sec:.1f}–{seg.end_sec:.1f}s"))

    if not candidates_to_inspect:
        return [], ["No reliable Raag candidate met threshold criteria; Raag-specific research associations suppressed."]

    alt_names = [f"{a.name_en} ({a.tradition}: {a.score:.2f})" for a in raag.alternative_candidates[:3]]
    uncertainty_base = (
        f"Conditional on uncalibrated experimental reference match (0 trained supervised classes; "
        f"tonic reliability={raag.tonic.reliability_score:.2f}). "
        + (f"Plausible alternatives: {', '.join(alt_names)}." if alt_names else "")
    )

    for role, rid, sc, seg_span in candidates_to_inspect[:3]:
        entry = cat_map.get(rid)
        if not entry:
            continue
        info = lookup_raag_wellness(entry, research_catalog)
        unc_msg = uncertainty_base if role == "primary" else (
            f"Conditional on experimental medley segment ({seg_span}); segment boundaries are unvalidated."
        )
        out.append(
            WellnessRaagAssociation(
                raag_id=rid,
                raag_name=info["raag_name"],
                tradition=info["tradition"],
                is_conditional=True,
                candidate_score=sc,
                tonic_reliability=raag.tonic.reliability_score,
                traditional_context=info["traditional_context"],
                evidence_level=LEVEL_D if info["scientific_status"] == "Insufficient verified research evidence" else info["scientific_status"],
                status_label=info["scientific_status"],
                research_ids=info["research_ids"],
                findings_summary=info["findings_and_limitations"],
                limitations=[
                    "Conditional association only: experimental candidate is NOT a confirmed Raag identity.",
                    "Does not treat, cure, or prevent any disease.",
                ],
                uncertainty_note=unc_msg,
            )
        )

    return out, warnings_out


def analyze_wellness(
    report: AnalysisReport,
    preferences: Optional[UserListeningPreferences] = None,
    enabled: bool = True,
) -> WellnessIntelligenceResult:
    """Compute explainable Phase 7 wellness research intelligence from already-computed report fields."""
    cat = load_wellness_research_catalog()
    disclaimer = str(
        cat.get("medical_safety_statement")
        or "This platform provides educational music analysis and research-informed listening suggestions. It does not provide medical diagnosis, treatment or guaranteed health benefits."
    )
    base_limitations = [
        disclaimer,
        "Listening-context suitability scores are uncalibrated heuristics combining acoustic measurements and available tags; they never represent clinical effectiveness probabilities or guaranteed stress/sleep improvements.",
        "Peer-reviewed clinical or hospital 'music therapy' / 'music medicine' findings do not generalize directly to unsupervised everyday listening.",
        "Listeners vary widely by personal taste, cultural familiarity, task difficulty, and setting.",
    ]

    if not enabled:
        return WellnessIntelligenceResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            disclaimer=disclaimer,
            limitations=base_limitations,
        )

    t0 = time.perf_counter()

    # 1. Collect ONLY actually computed measurements; log missing modules cleanly
    missing_info: list[str] = []
    measured: dict[str, Any] = {
        "duration_sec": report.metadata.duration_sec,
        "bpm": report.rhythm.bpm,
        "rhythm_stability": report.rhythm.stability_label if report.rhythm.status == ModuleStatus.COMPLETED else None,
        "estimated_key": report.pitch.estimated_key if report.pitch.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL} else None,
        "rms_mean": report.signal.rms_mean,
        "spectral_centroid_hz": report.signal.spectral_centroid_mean_hz,
        "dynamic_range_db": report.quality.dynamic_range_db,
        "lufs_integrated": report.quality.lufs_integrated,
        "clipping_detected": report.quality.clipping_detected,
    }

    if report.mood.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        measured["acoustic_mood_top"] = report.mood.top_moods[:4]
    else:
        missing_info.append(f"Acoustic Mood AI ({report.mood.display_status})")

    if report.genre.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        measured["genres_top"] = report.genre.predicted_genres[:4]
    else:
        missing_info.append(f"Genre AI ({report.genre.display_status})")

    if report.instruments.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        measured["instruments_top"] = [i.label for i in report.instruments.predicted_instruments[:5]]
    else:
        missing_info.append(f"Instrument AI ({report.instruments.display_status})")

    if report.vocal_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        measured["vocal_activity_ratio"] = report.vocal_intelligence.vocal_activity_ratio
        measured["vocal_median_hz"] = report.vocal_intelligence.f0_median_hz
    else:
        missing_info.append(f"Vocal Intelligence ({report.vocal_intelligence.display_status})")

    if report.raag_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        measured["raag_primary_candidate"] = (
            f"{report.raag_intelligence.primary_candidate.name_en} ({report.raag_intelligence.primary_candidate.tradition}, experimental)"
            if report.raag_intelligence.primary_candidate
            else report.raag_intelligence.display_status
        )
    else:
        missing_info.append(f"Raag Intelligence ({report.raag_intelligence.display_status})")

    if report.lyrics_transcription.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        measured["detected_language"] = report.language_detection.primary_language_name
        measured["lyrical_sentiment"] = report.lyrical_sentiment.overall_label if report.lyrical_sentiment.status == ModuleStatus.COMPLETED else None
        measured["lyrical_themes"] = [t.theme for t in report.lyrical_themes.themes[:4]] if report.lyrical_themes.status == ModuleStatus.COMPLETED else []
    else:
        missing_info.append(f"Lyrics & Lyrical NLP ({report.lyrics_transcription.display_status})")

    if report.signal.rms_peak < 1e-5:
        return WellnessIntelligenceResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine (Silent audio)",
            disclaimer=disclaimer,
            measured_musical_characteristics=measured,
            missing_information=missing_info,
            limitations=base_limitations,
            unable_to_determine_reason="Audio signal is silent or near-zero amplitude; listening contexts cannot be evaluated.",
            inference_time_sec=round(time.perf_counter() - t0, 4),
        )

    # 2. Listening-context suitability heuristics
    contexts = generate_wellness_context_suitability(
        signal=report.signal,
        rhythm=report.rhythm,
        quality=report.quality,
        mood=report.mood,
        genre=report.genre,
        instruments=report.instruments,
        vocal=report.vocal_intelligence,
        raag=report.raag_intelligence,
        sentiment=report.lyrical_sentiment,
        themes=report.lyrical_themes,
        preferences=preferences,
    )

    # 3. Conditional Raag research lookup
    raag_assocs, raag_notes = _build_conditional_raag_associations(report, cat)
    missing_info.extend(raag_notes)

    # 4. Evidence-graded research retrieval linked to top contexts & conditional Raags
    top_ctx_names = [c.context for c in contexts[:3]]
    if preferences and preferences.preferred_context and preferences.preferred_context not in top_ctx_names:
        top_ctx_names.insert(0, preferences.preferred_context)

    relevant_ref_ids: list[str] = []
    for ctx_item in contexts[:3]:
        for rid in ctx_item.research_reference_ids:
            if rid not in relevant_ref_ids:
                relevant_ref_ids.append(rid)
    for ra in raag_assocs:
        for rid in ra.research_ids:
            if rid not in relevant_ref_ids:
                relevant_ref_ids.append(rid)

    ref_by_id = {r["id"]: r for r in cat.get("research_references", [])}
    evidence_items: list[WellnessEvidenceItem] = []
    target_eval_ctx = preferences.preferred_context if preferences else (top_ctx_names[0] if top_ctx_names else None)

    for rid in relevant_ref_ids:
        rec = ref_by_id.get(rid)
        if not rec:
            continue
        # Grade strictly against target everyday listening context (never blindly keep clinical Level A when context differs!)
        eval_res = evaluate_claim_evidence(rec, requested_context=target_eval_ctx, clinical_claim_requested=False)
        evidence_items.append(
            WellnessEvidenceItem(
                research_id=rec["id"],
                title=rec["title"],
                authors=rec["authors"],
                publication_year=rec.get("publication_year"),
                journal=rec.get("journal", ""),
                doi=rec.get("doi"),
                source_url=rec.get("source_url", ""),
                study_design=rec.get("study_design", ""),
                sample_size=rec.get("sample_size"),
                population=rec.get("population", ""),
                reported_findings=rec.get("reported_findings", ""),
                limitations=rec.get("limitations", ""),
                base_study_level=eval_res["base_study_level"],
                effective_evidence_level=eval_res["effective_level"],
                level_rationale=eval_res["rationale"],
                applicable_contexts=list(rec.get("applicable_contexts", [])),
            )
        )

    present_levels = sorted({ev.effective_evidence_level for ev in evidence_items} | {ra.evidence_level for ra in raag_assocs})
    status = ModuleStatus.PARTIAL if missing_info else ModuleStatus.COMPLETED
    top_ctx_lbl = f"Top Context Heuristic: {contexts[0].context} ({contexts[0].suitability_score:.2f})" if contexts else "Completed"

    return WellnessIntelligenceResult(
        status=status,
        display_status=top_ctx_lbl,
        disclaimer=disclaimer,
        measured_musical_characteristics=measured,
        listening_contexts=contexts,
        research_associations=evidence_items,
        raag_associations=raag_assocs,
        evidence_categories_present=present_levels,
        research_reference_ids=[ev.research_id for ev in evidence_items],
        missing_information=missing_info,
        limitations=base_limitations,
        inference_time_sec=round(time.perf_counter() - t0, 4),
    )


def recommend_from_library(
    reports: dict[str, AnalysisReport],
    target_context: str = "Relaxation",
    preferences: Optional[UserListeningPreferences] = None,
) -> list[LibraryTrackRecommendation]:
    """Rank ONLY songs actually present in the user's private session library."""
    if not reports:
        return []

    prefs = preferences or UserListeningPreferences(preferred_context=target_context)
    ranked: list[LibraryTrackRecommendation] = []

    for song_id, rep in reports.items():
        if rep.signal.rms_peak < 1e-5:
            continue

        # Reuse computed wellness contexts or evaluate cheaply in <1 ms
        ctxs = rep.wellness_intelligence.listening_contexts or generate_wellness_context_suitability(
            signal=rep.signal,
            rhythm=rep.rhythm,
            quality=rep.quality,
            mood=rep.mood,
            genre=rep.genre,
            instruments=rep.instruments,
            vocal=rep.vocal_intelligence,
            raag=rep.raag_intelligence,
            sentiment=rep.lyrical_sentiment,
            themes=rep.lyrical_themes,
            preferences=prefs,
        )
        matched_ctx = next((c for c in ctxs if c.context.lower() == target_context.lower()), None)
        base_score = matched_ctx.suitability_score if matched_ctx else 0.25
        ref_ids = list(matched_ctx.research_reference_ids) if matched_ctx else []

        bonus = 0.0
        pref_notes: list[str] = []

        # Language preference (strictly optional, computed from Phase 6 if run)
        if prefs.preferred_language not in {"any", "auto", ""}:
            det_lang = rep.language_detection.primary_language
            if det_lang == prefs.preferred_language:
                bonus += 0.12
                pref_notes.append(f"Language matches '{det_lang}'")
            elif det_lang is not None:
                bonus -= 0.06
                pref_notes.append(f"Detected language '{det_lang}' differs from '{prefs.preferred_language}'")

        # Instrumental vs Vocal preference (using computed genre or Phase 4 vocal ratio)
        if prefs.vocal_instrumental_pref != "any":
            has_voc_ratio = rep.vocal_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
            inst_score = rep.genre.scores.get("Instrumental", 0.0) if rep.genre.scores else 0.0
            is_inst = (rep.vocal_intelligence.vocal_activity_ratio < 0.15) if has_voc_ratio else (inst_score >= 0.25)
            if prefs.vocal_instrumental_pref == "instrumental":
                bonus += 0.10 if is_inst else -0.08
                pref_notes.append("Instrumental alignment" if is_inst else "Vocal presence noted")
            elif prefs.vocal_instrumental_pref == "vocal":
                bonus += 0.10 if not is_inst else -0.05
                pref_notes.append("Vocal alignment" if not is_inst else "Primarily instrumental")

        # Energy preference
        rms = rep.signal.rms_mean
        if prefs.preferred_energy == "low" and rms < 0.08:
            bonus += 0.08
            pref_notes.append(f"Low RMS energy ({rms:.3f})")
        elif prefs.preferred_energy == "moderate" and 0.05 <= rms <= 0.16:
            bonus += 0.08
            pref_notes.append(f"Moderate RMS energy ({rms:.3f})")
        elif prefs.preferred_energy == "high" and rms > 0.12:
            bonus += 0.08
            pref_notes.append(f"High RMS energy ({rms:.3f})")

        # Tempo range filter preference
        bpm = rep.rhythm.bpm
        if bpm is not None and (prefs.tempo_min_bpm is not None or prefs.tempo_max_bpm is not None):
            t_min = prefs.tempo_min_bpm if prefs.tempo_min_bpm is not None else 0.0
            t_max = prefs.tempo_max_bpm if prefs.tempo_max_bpm is not None else 999.0
            if t_min <= bpm <= t_max:
                bonus += 0.08
                pref_notes.append(f"Tempo {bpm:.1f} BPM within [{t_min:.0f}, {t_max:.0f}]")
            else:
                bonus -= 0.08
                pref_notes.append(f"Tempo {bpm:.1f} BPM outside [{t_min:.0f}, {t_max:.0f}]")

        # Musical tradition preference (strictly conditional on Phase 5)
        raag_note = ""
        if rep.raag_intelligence.primary_candidate is not None:
            pc = rep.raag_intelligence.primary_candidate
            raag_note = f"Conditional candidate: {pc.name_en} ({pc.tradition}, score={pc.score:.2f})"
            if prefs.preferred_tradition in {"Hindustani", "Carnatic"} and pc.tradition == prefs.preferred_tradition:
                bonus += 0.08
                pref_notes.append(f"Conditional {pc.tradition} match")

        # Genre preference
        if prefs.preferred_genre not in {"any", ""} and rep.genre.predicted_genres:
            if prefs.preferred_genre in rep.genre.predicted_genres:
                bonus += 0.08
                pref_notes.append(f"Genre match: {prefs.preferred_genre}")

        final_score = round(max(0.0, min(1.0, base_score + bonus)), 4)
        rationale = matched_ctx.rationale if matched_ctx else "General acoustic compatibility."
        if pref_notes:
            rationale = f"{rationale} Preferences: {'; '.join(pref_notes)}."

        ranked.append(
            LibraryTrackRecommendation(
                song_id=song_id,
                title=rep.metadata.title,
                target_context=target_context,
                suitability_score=final_score,
                preference_match_notes=pref_notes,
                explanation=rationale,
                raag_note=raag_note,
                research_reference_ids=ref_ids,
            )
        )

    ranked.sort(key=lambda r: r.suitability_score, reverse=True)
    return ranked


def run_wellness_lookup(*_args, **_kwargs) -> FutureModuleResult:
    """Legacy Phase 1-6 stub wrapper retained cleanly."""
    return FutureModuleResult(
        module_name="wellness_engine",
        status=ModuleStatus.NOT_CONFIGURED,
        display_status="Not yet available",
        limitations=["Use analyze_wellness() for Phase 7 educational research intelligence."],
    )
