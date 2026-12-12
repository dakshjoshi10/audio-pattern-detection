"""Phase 5 Multiple-Raag Intelligence and Indian Classical Music Analysis screen."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from backend.services import AudioIntelligenceService
from core.i18n import t
from core.pipeline import AnalysisOptions
from core.schemas import AnalysisReport, ModuleStatus
from engines.raag_detection import load_seed_raag_catalog
from ui.charts import (
    plot_horizontal_scores,
    plot_raag_relative_cents,
    plot_raag_timeline,
    plot_swara_occupancy_and_cents,
    plot_swara_transition_matrix,
)
from ui.components import (
    render_audio_player_bar,
    render_callout,
    render_kpi_card,
    render_model_header_card,
    render_page_hero,
)
from ui.theme import ACCENT_PURPLE, ACCENT_TEAL


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, Path],
    active_song_id: str | None,
) -> None:
    render_page_hero(
        t("phase5.header", lang),
        t("phase5.sub", lang),
        badge_text="Phase 5 • Experimental Reference-Based Raag Intelligence",
    )

    rep = reports.get(active_song_id) if active_song_id else None
    orig_path = audio_paths.get(rep.metadata.song_id) if rep else None

    if rep:
        render_audio_player_bar(rep, orig_path)
        raag = rep.raag_intelligence

        # --- Section 7 (Top Expander): Manual Controls & Re-Analysis ---
        with st.expander(t("phase5.controls_title", lang), expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                trad_opt = st.selectbox(
                    "Musical Tradition",
                    options=["auto", "Hindustani", "Carnatic"],
                    index=["auto", "Hindustani", "Carnatic"].index(
                        raag.tradition_filter if raag.tradition_filter in {"auto", "Hindustani", "Carnatic"} else "auto"
                    ),
                    key="raag_ctrl_trad",
                )
            with c2:
                mel_opt = st.selectbox(
                    "Melody Source",
                    options=["auto", "isolated_vocal", "hpss_harmonic", "original_mix"],
                    index=0,
                    key="raag_ctrl_mel",
                )
            with c3:
                sa_mode = st.selectbox("Sa (Tonic) Mode", options=["Auto Estimate", "Manual Hz", "Manual Note"], key="raag_ctrl_samode")
                manual_hz: Optional[float] = None
                manual_note: Optional[str] = None
                if sa_mode == "Manual Hz":
                    manual_hz = st.number_input("Manual Sa (Hz)", min_value=65.0, max_value=500.0, value=float(raag.tonic.estimated_tonic_hz or 130.81), step=0.5)
                elif sa_mode == "Manual Note":
                    manual_note = st.text_input("Manual Sa Note (e.g., C#3, D3, G#3)", value="C#3")
            with c4:
                win_sec = st.slider("Segment Window (s)", min_value=10.0, max_value=45.0, value=20.0, step=5.0, key="raag_ctrl_win")
                hop_sec = st.slider("Segment Hop (s)", min_value=5.0, max_value=25.0, value=10.0, step=5.0, key="raag_ctrl_hop")

            if st.button(t("phase5.run_button", lang), type="primary", disabled=(orig_path is None or not orig_path.exists())):
                opts = AnalysisOptions(
                    enable_raag=True,
                    raag_tradition_filter=trad_opt,
                    raag_melody_source=mel_opt,
                    manual_tonic_hz=manual_hz,
                    manual_tonic_note=manual_note,
                    raag_window_sec=win_sec,
                    raag_hop_sec=hop_sec,
                )
                updated = service.run_raag_on_existing(rep, orig_path, options=opts)
                st.session_state["reports"][rep.metadata.song_id] = updated
                st.rerun()

        # --- Section 1: Raag Overview ---
        st.markdown(f'<div class="apd-section-title">{t("phase5.overview_title", lang)}</div>', unsafe_allow_html=True)
        render_model_header_card(
            "Reference-Based Raag Candidate & Tonic Analyzer",
            raag.status,
            raag.display_status,
            raag.model_name,
            raag.model_version,
            raag.score_type,
            f"Supervised Classifier: {raag.supervised_classifier_status} • Outcome: {raag.recognition_outcome}",
            inference_time_sec=raag.inference_time_sec,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            prim_name = raag.primary_candidate.name_en if raag.primary_candidate else "Unknown / None"
            render_kpi_card("Primary Candidate", prim_name, f"Outcome: {raag.recognition_outcome}")
        with k2:
            trad_txt = raag.primary_candidate.tradition if raag.primary_candidate else raag.tradition_filter
            render_kpi_card("Musical Tradition", trad_txt, raag.primary_candidate.classification if raag.primary_candidate else "Hindustani / Carnatic")
        with k3:
            sa_txt = f"{raag.tonic.estimated_tonic_hz:.2f} Hz ({raag.tonic.note_name})" if raag.tonic.estimated_tonic_hz else "Unable"
            render_kpi_card("Estimated Sa (Tonic)", sa_txt, raag.tonic.method)
        with k4:
            render_kpi_card("Tonic Reliability", f"{raag.tonic.reliability_score:.2f}", raag.tonic.reliability_label)
        with k5:
            render_kpi_card("Melody Source", raag.melody.source_used.replace("_", " "), f"Voiced: {raag.melody.voiced_duration_sec:.1f}s ({raag.melody.quality_label})")

        if raag.unable_to_determine_reason:
            st.warning(f"{t('status.unable_to_determine', lang)}: {raag.unable_to_determine_reason}")

        if raag.tonic.candidates:
            with st.expander("Tonic (Sa) Candidates & Supporting Measurements"):
                st.dataframe(pd.DataFrame([c.model_dump() for c in raag.tonic.candidates]), use_container_width=True, hide_index=True)

        st.markdown("---")

        # --- Section 2: Melodic & Swara Intelligence ---
        st.markdown(f'<div class="apd-section-title">{t("phase5.melodic_title", lang)}</div>', unsafe_allow_html=True)
        sw = raag.swara
        if sw.status == ModuleStatus.COMPLETED:
            st.plotly_chart(plot_raag_relative_cents(sw), use_container_width=True)

            c_sw1, c_sw2 = st.columns(2)
            fig_occ, fig_cent = plot_swara_occupancy_and_cents(sw)
            with c_sw1:
                st.plotly_chart(fig_occ, use_container_width=True)
            with c_sw2:
                st.plotly_chart(fig_cent, use_container_width=True)

            c_tm1, c_tm2 = st.columns([1.25, 1.0])
            with c_tm1:
                st.plotly_chart(plot_swara_transition_matrix(sw), use_container_width=True)
            with c_tm2:
                st.markdown("**Ascending / Descending & Ornamentation Indicators**")
                st.metric("Ascending vs. Descending Transitions", f"{sw.ascending_transitions} asc / {sw.descending_transitions} desc")
                st.json(sw.ornamentation_indicators)
                if sw.sustained_swara_patterns:
                    st.markdown("**Top Sustained Swara Patterns**")
                    st.dataframe(pd.DataFrame(sw.sustained_swara_patterns[:6]), use_container_width=True, hide_index=True)
        else:
            st.info(sw.unable_to_determine_reason or "Swara contour unavailable for this recording.")

        st.markdown("---")

        # --- Section 3: Raag Candidate Ranking ---
        st.markdown(f'<div class="apd-section-title">{t("phase5.ranking_title", lang)}</div>', unsafe_allow_html=True)
        all_cands = ([raag.primary_candidate] if raag.primary_candidate else []) + list(raag.alternative_candidates)
        if all_cands:
            score_dict = {f"{c.name_en} ({c.tradition})": c.score for c in all_cands}
            c_r1, c_r2 = st.columns([1.0, 1.25])
            with c_r1:
                st.plotly_chart(
                    plot_horizontal_scores(score_dict, "Top Raag Candidate Alignment (Uncalibrated)", x_label="Reference Score", bar_color=ACCENT_PURPLE, top_n=6, height=300),
                    use_container_width=True,
                )
            with c_r2:
                cand_rows = [
                    {
                        "Raag": c.name_en,
                        "Tradition": c.tradition,
                        "Classification": c.classification,
                        "Score": c.score,
                        "Swara": c.swara_alignment_score,
                        "Aroha/Avaroha": c.transition_alignment_score,
                        "Pakad DTW": c.phrase_match_score,
                    }
                    for c in all_cands
                ]
                st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)
                if raag.primary_candidate and raag.primary_candidate.distinguishing_notes:
                    render_callout(
                        f"{raag.primary_candidate.name_en}: {raag.primary_candidate.distinguishing_notes} "
                        f"| Traditional context (not clinical): {raag.primary_candidate.traditional_context}"
                    )
        else:
            st.info("No Raag candidates ranked for this track.")

        st.markdown("---")

        # --- Section 4: Characteristic Phrase & Pakad Analysis ---
        st.markdown(f'<div class="apd-section-title">{t("phase5.phrase_title", lang)}</div>', unsafe_allow_html=True)
        if raag.pakad_matches:
            st.dataframe(pd.DataFrame([p.model_dump() for p in raag.pakad_matches]), use_container_width=True, hide_index=True)
        else:
            st.info("No verified characteristic Pakad, Aroha, or Avaroha sequences exceeded the DTW matching threshold.")

        st.markdown("---")

        # --- Section 5: Multiple-Raag Timeline ---
        st.markdown(f'<div class="apd-section-title">{t("phase5.timeline_title", lang)}</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_raag_timeline(raag), use_container_width=True)
        if raag.segments:
            st.dataframe(pd.DataFrame([s.model_dump() for s in raag.segments]), use_container_width=True, hide_index=True)
        if raag.transitions:
            st.markdown("**Experimental Raag Transition Markers**")
            st.dataframe(pd.DataFrame([tr.model_dump() for tr in raag.transitions]), use_container_width=True, hide_index=True)

        with st.expander("Methodology & Limitations"):
            for lim in raag.limitations:
                st.markdown(f"- {lim}")
    else:
        st.info(t("app.no_track_selected", lang))

    st.markdown("---")

    # --- Section 6: Searchable Verified Raag Reference Library (40 Raags) ---
    st.markdown(f'<div class="apd-section-title">{t("phase5.catalog_title", lang)}</div>', unsafe_allow_html=True)
    catalog = load_seed_raag_catalog()
    if catalog.get("disclaimer"):
        render_callout(catalog["disclaimer"])

    f1, f2 = st.columns([1.0, 2.0])
    with f1:
        cat_trad = st.selectbox("Filter Tradition", options=["All", "Hindustani", "Carnatic"], key="raag_cat_trad_filter")
    with f2:
        cat_query = st.text_input("Search Raag by English, Hindi, Gujarati name, or Thaat/Melakarta", key="raag_cat_search").strip().lower()

    raags_list = catalog.get("raags", [])
    if cat_trad != "All":
        raags_list = [r for r in raags_list if r.get("tradition") == cat_trad]
    if cat_query:
        raags_list = [
            r
            for r in raags_list
            if cat_query in r.get("name_en", "").lower()
            or cat_query in r.get("name_hi", "").lower()
            or cat_query in r.get("name_gu", "").lower()
            or cat_query in r.get("classification", "").lower()
        ]

    if raags_list:
        cat_rows = [
            {
                "ID": r["raag_id"],
                "Name (EN)": r["name_en"],
                "Name (HI)": r.get("name_hi", ""),
                "Name (GU)": r.get("name_gu", ""),
                "Tradition": r["tradition"],
                "Classification": r.get("classification", ""),
                "Aroha": r.get("aroha_text", ""),
                "Avaroha": r.get("avaroha_text", ""),
                "Phrases": " | ".join(r.get("characteristic_phrases_text", [])),
                "Status": r.get("verification_status", ""),
            }
            for r in raags_list
        ]
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No Raag catalog entries matched your filter.")
