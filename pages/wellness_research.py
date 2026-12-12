"""Phase 7 Music & Wellness Research Intelligence Screen."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from backend.services import AudioIntelligenceService
from core.i18n import t
from core.schemas import AnalysisReport, ModuleStatus, UserListeningPreferences
from engines.evidence_evaluation import get_evidence_taxonomy_definitions
from engines.pakad_matching import load_raag_catalog
from engines.recommendation_engine import WELLNESS_TARGET_CONTEXTS
from engines.wellness_engine import load_wellness_research_catalog, lookup_raag_wellness
from ui.charts import plot_horizontal_scores
from ui.components import render_callout, render_kpi_card, render_page_hero
from ui.theme import ACCENT_PURPLE, ACCENT_TEAL


def _get_session_prefs() -> UserListeningPreferences:
    raw = st.session_state.get("wellness_preferences")
    if isinstance(raw, UserListeningPreferences):
        return raw
    return UserListeningPreferences()


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, Path],
    active_song_id: Optional[str],
) -> None:
    render_page_hero(
        t("phase7.header", lang),
        t("phase7.sub", lang),
        badge_text="Phase 7 • Evidence Levels A–D • Educational Only",
    )

    cat = load_wellness_research_catalog()
    st.error(t("phase7.disclaimer", lang))

    rep = reports.get(active_song_id) if (reports and active_song_id) else None
    prefs = _get_session_prefs()

    # 1. Wellness Research Overview
    st.markdown(f'<div class="apd-section-title">{t("phase7.overview_title", lang)}</div>', unsafe_allow_html=True)
    if rep is None:
        st.info(t("app.no_track_selected", lang))
    else:
        well = rep.wellness_intelligence
        if well.status == ModuleStatus.NOT_CONFIGURED or (well.status == ModuleStatus.UNABLE_TO_DETERMINE and not well.listening_contexts):
            rep = service.run_wellness_on_existing(rep, preferences=prefs)
            st.session_state["reports"][active_song_id] = rep
            well = rep.wellness_intelligence

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Selected Song", rep.metadata.title, f"{rep.metadata.duration_sec:.1f}s • {rep.metadata.format.upper()}")
        with c2:
            bpm_lbl = f"{rep.rhythm.bpm:.1f} BPM" if rep.rhythm.bpm else "Free / Unpulsed"
            render_kpi_card("Acoustic Profile", bpm_lbl, f"RMS {rep.signal.rms_mean:.3f} • DR {rep.quality.dynamic_range_db:.1f} dB")
        with c3:
            raag_str = (
                f"{rep.raag_intelligence.primary_candidate.name_en} ({rep.raag_intelligence.primary_candidate.tradition})"
                if rep.raag_intelligence.primary_candidate
                else rep.raag_intelligence.display_status
            )
            render_kpi_card("Conditional Raag", raag_str, "Experimental reference match")
        with c4:
            lyr_lbl = (
                f"{rep.lyrical_sentiment.overall_label} ({rep.language_detection.primary_language_name})"
                if rep.lyrics_transcription.active_segments
                else "No transcribed lyrics"
            )
            render_kpi_card("Lyrical Context", lyr_lbl, well.display_status)

        if st.button(t("phase7.refresh_button", lang), key=f"refresh_well_{active_song_id}"):
            rep = service.run_wellness_on_existing(rep, preferences=prefs)
            st.session_state["reports"][active_song_id] = rep
            st.rerun()

        if well.missing_information:
            with st.expander("Missing or Unavailable Analysis Modules (Never Fabricated)", expanded=False):
                for m_note in well.missing_information:
                    st.write(f"- {m_note}")

        if well.raag_associations:
            st.markdown("**Conditional Raag-Linked Literature & Traditional Notes**")
            for ra in well.raag_associations:
                st.markdown(
                    f"""
                    <div class="apd-card">
                      <h4>{html.escape(ra.raag_name)} ({html.escape(ra.tradition)}) — <code>{html.escape(ra.status_label)}</code></h4>
                      <p><b>Evidence Tier:</b> {html.escape(ra.evidence_level)} &nbsp;|&nbsp; <b>Traditional Context (Level C):</b> {html.escape(ra.traditional_context)}</p>
                      <p>{html.escape(ra.findings_summary)}</p>
                      <p style="color:#F59E0B;font-size:0.86rem;"><b>Uncertainty Notice:</b> {html.escape(ra.uncertainty_note)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # 2. Listening-Context Suitability
        st.markdown("---")
        st.markdown(f'<div class="apd-section-title">{t("phase7.contexts_title", lang)}</div>', unsafe_allow_html=True)
        if well.listening_contexts:
            score_map = {c.context: c.suitability_score for c in well.listening_contexts}
            ch_col, tbl_col = st.columns([1.15, 1.0])
            with ch_col:
                st.plotly_chart(
                    plot_horizontal_scores(
                        score_map,
                        "Uncalibrated Heuristic Listening-Context Suitability",
                        x_label="Heuristic Suitability (0–1, Not Clinical Effectiveness)",
                        bar_color=ACCENT_TEAL,
                        top_n=12,
                        height=360,
                    ),
                    use_container_width=True,
                )
            with tbl_col:
                ctx_df = pd.DataFrame(
                    [
                        {
                            "Context": c.context,
                            "Heuristic Score": c.suitability_score,
                            "Supporting Signals": ", ".join(c.supporting_signals),
                            "Rationale": c.rationale,
                            "Refs": ", ".join(c.research_reference_ids) or "—",
                        }
                        for c in well.listening_contexts
                    ]
                )
                st.dataframe(ctx_df, use_container_width=True, hide_index=True, height=360)
        elif well.unable_to_determine_reason:
            st.warning(well.unable_to_determine_reason)

        if well.research_associations:
            with st.expander("Track-Relevant Context Research Appraisal (Claim-Specific Level A–D)", expanded=False):
                for ev in well.research_associations:
                    st.markdown(
                        f"**[{ev.research_id}] {ev.title}** ({ev.publication_year or 'N/A'}, *{ev.journal}*) — "
                        f"Effective Tier: `{ev.effective_evidence_level}` (Base Study: `{ev.base_study_level}`)\n\n"
                        f"- **Findings:** {ev.reported_findings}\n"
                        f"- **Grading Note:** {ev.level_rationale}\n"
                        f"- **Limitations:** {ev.limitations}\n"
                        f"- **Source:** {ev.source_url} {'| DOI: `' + ev.doi + '`' if ev.doi else ''}"
                    )
                    st.markdown("---")

    # 3. Research Evidence Explorer
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase7.explorer_title", lang)}</div>', unsafe_allow_html=True)
    refs = cat.get("research_references", [])
    ev_filter = st.multiselect(
        "Filter by Base Study Evidence Category",
        options=sorted({r.get("evidence_category", "") for r in refs}),
        default=[],
        key="well_ev_filter",
    )
    filtered_refs = [r for r in refs if (not ev_filter or r.get("evidence_category") in ev_filter)]
    if filtered_refs:
        ref_rows = [
            {
                "ID": r["id"],
                "Year": r.get("publication_year"),
                "Authors & Title": f"{r['authors']}: {r['title']}",
                "Journal": r.get("journal"),
                "Study Design": r.get("study_design"),
                "N": f"n={r['sample_size']}" if r.get("sample_size") is not None else "Review / Varied",
                "Evidence Category": r.get("evidence_category"),
                "DOI / URL": r.get("doi") or r.get("source_url"),
            }
            for r in filtered_refs
        ]
        st.dataframe(pd.DataFrame(ref_rows), use_container_width=True, hide_index=True)
        picked_rid = st.selectbox(
            "Inspect Full Citation Summary & Limitations",
            options=[r["id"] for r in filtered_refs],
            format_func=lambda rid: f"[{rid}] {next(x['title'] for x in filtered_refs if x['id'] == rid)[:85]}",
            key="well_inspect_rid",
        )
        sel_r = next(x for x in filtered_refs if x["id"] == picked_rid)
        st.markdown(
            f"**{sel_r['title']}**  \n"
            f"*{sel_r['authors']}* ({sel_r.get('publication_year')}) — *{sel_r.get('journal')}* | `{sel_r.get('evidence_category')}`  \n"
            f"**Population:** {sel_r.get('population')} | **Intervention:** {sel_r.get('intervention')}  \n"
            f"**Findings:** {sel_r.get('reported_findings')}  \n"
            f"**Limitations:** {sel_r.get('limitations')}  \n"
            f"**Source Link:** {sel_r.get('source_url')}"
        )

    # 4. Raag Research Library (40 Raags — No Invented Associations)
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase7.raag_lib_title", lang)}</div>', unsafe_allow_html=True)
    raag_cat = load_raag_catalog().get("raags", [])
    rc1, rc2 = st.columns([1.0, 1.5])
    with rc1:
        trad_filt = st.selectbox("Musical Tradition", options=["All", "Hindustani", "Carnatic"], key="well_raag_trad")
    with rc2:
        raag_q = st.text_input("Search Raag by name (English / Hindi / Gujarati)", key="well_raag_search")

    raag_rows = []
    for rg in raag_cat:
        if trad_filt != "All" and rg.get("tradition") != trad_filt:
            continue
        blob = f"{rg.get('name_en','')} {rg.get('name_hi','')} {rg.get('name_gu','')}".lower()
        if raag_q.strip() and raag_q.strip().lower() not in blob:
            continue
        w_info = lookup_raag_wellness(rg, cat)
        raag_rows.append(
            {
                "ID": w_info["raag_id"],
                "Raag": w_info["raag_name"],
                "Tradition": w_info["tradition"],
                "Traditional Context (Level C Cultural)": w_info["traditional_context"],
                "Published Research Status": w_info["scientific_status"],
                "Refs": ", ".join(w_info["research_ids"]) or "None",
                "Findings & Limitations": w_info["findings_and_limitations"],
                "Verification": w_info["verification_status"],
            }
        )
    st.dataframe(pd.DataFrame(raag_rows), use_container_width=True, hide_index=True, height=310)

    # 5. Personalized Listening Preferences (Session Only — No Medical/Psychiatric Data)
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase7.prefs_title", lang)}</div>', unsafe_allow_html=True)
    with st.form("phase7_prefs_form"):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            pref_ctx = st.selectbox(
                "Preferred Listening Context",
                options=list(WELLNESS_TARGET_CONTEXTS),
                index=list(WELLNESS_TARGET_CONTEXTS).index(prefs.preferred_context) if prefs.preferred_context in WELLNESS_TARGET_CONTEXTS else 0,
            )
            pref_lang = st.selectbox("Preferred Language", options=["any", "en", "hi", "gu"], index=["any", "en", "hi", "gu"].index(prefs.preferred_language) if prefs.preferred_language in {"any", "en", "hi", "gu"} else 0)
        with p2:
            pref_vi = st.selectbox("Vocal / Instrumental Preference", options=["any", "instrumental", "vocal"], index=["any", "instrumental", "vocal"].index(prefs.vocal_instrumental_pref))
            pref_en = st.selectbox("Preferred Energy Level", options=["any", "low", "moderate", "high"], index=["any", "low", "moderate", "high"].index(prefs.preferred_energy))
        with p3:
            pref_trad = st.selectbox("Preferred Tradition", options=["any", "Hindustani", "Carnatic"], index=["any", "Hindustani", "Carnatic"].index(prefs.preferred_tradition))
            pref_genre = st.selectbox("Preferred Genre", options=["any", "Classical", "Pop", "Electronic", "Jazz", "Blues", "Rock", "Hindustani", "Carnatic"], index=0)
        with p4:
            t_min = st.number_input("Min Tempo (BPM, 0=any)", min_value=0, max_value=240, value=int(prefs.tempo_min_bpm or 0))
            t_max = st.number_input("Max Tempo (BPM, 0=any)", min_value=0, max_value=240, value=int(prefs.tempo_max_bpm or 0))
            use_lyr = st.checkbox("Let lyrical themes/sentiment influence scoring", value=prefs.use_lyrics_influence)

        if st.form_submit_button("Save Session Preferences & Refresh Recommendations", type="primary"):
            new_prefs = UserListeningPreferences(
                preferred_context=pref_ctx,
                preferred_language=pref_lang,
                vocal_instrumental_pref=pref_vi,
                preferred_energy=pref_en,
                tempo_min_bpm=float(t_min) if t_min > 0 else None,
                tempo_max_bpm=float(t_max) if t_max > 0 else None,
                preferred_tradition=pref_trad,
                preferred_genre=pref_genre,
                use_lyrics_influence=use_lyr,
            )
            st.session_state["wellness_preferences"] = new_prefs
            if rep is not None and active_song_id:
                st.session_state["reports"][active_song_id] = service.run_wellness_on_existing(rep, preferences=new_prefs)
            st.rerun()

    # 6. Recommended Library Tracks & Temporary Collections
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase7.library_rec_title", lang)}</div>', unsafe_allow_html=True)
    if not reports:
        st.info("Your private session music library is empty. Upload songs in 'Upload Music' to rank tracks from your own collection.")
    else:
        col_ctx = st.selectbox(
            "Temporary Collection / Context Filter",
            options=["Relaxation", "Study", "Meditation", "Exercise", "Sleep preparation"] + [c for c in WELLNESS_TARGET_CONTEXTS if c not in {"Relaxation", "Study", "Meditation", "Exercise", "Sleep preparation"}],
            index=0,
            key="well_collection_ctx",
        )
        recs = service.recommend_library_tracks(reports, target_context=col_ctx, preferences=_get_session_prefs())
        if not recs:
            st.info("No non-silent analyzed tracks available in the current session library.")
        else:
            if "temp_collections" not in st.session_state:
                st.session_state["temp_collections"] = {}
            rec_df = pd.DataFrame(
                [
                    {
                        "Title": r.title,
                        "Heuristic Score": r.suitability_score,
                        "Preference Matches": ", ".join(r.preference_match_notes) or "Acoustic baseline",
                        "Raag Note": r.raag_note or "None / Suppressed",
                        "Refs": ", ".join(r.research_reference_ids) or "—",
                        "Explanation": r.explanation,
                    }
                    for r in recs
                ]
            )
            st.dataframe(rec_df, use_container_width=True, hide_index=True)

            top_rec = recs[0]
            top_audio_p = audio_paths.get(top_rec.song_id)
            if top_audio_p and Path(top_audio_p).exists():
                st.caption(f"Top Ranked Library Track Preview: {top_rec.title}")
                st.audio(Path(top_audio_p).read_bytes())

            if st.button(f"Save Top Track(s) to Temporary '{col_ctx}' Collection", key=f"save_coll_{col_ctx}"):
                st.session_state["temp_collections"][col_ctx] = [r.title for r in recs[:5] if r.suitability_score >= 0.35] or [top_rec.title]
                st.success(f"Updated temporary '{col_ctx}' collection (session-scoped only).")

            if st.session_state.get("temp_collections"):
                st.markdown("**Active Session Temporary Collections**")
                for cname, titles in st.session_state["temp_collections"].items():
                    st.write(f"- **{cname}:** {', '.join(titles)}")

    # 7. Methodology & Limitations
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase7.methodology_title", lang)}</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(get_evidence_taxonomy_definitions()), use_container_width=True, hide_index=True)
    render_callout(
        f"{t('phase7.disclaimer', lang)} "
        "All context suitability scores are uncalibrated deterministic heuristics (0.0–1.0). "
        "Traditional Hindustani/Carnatic Prahar notes (Level C) are cultural context, never medical evidence."
    )
