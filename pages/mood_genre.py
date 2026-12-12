"""Phase 3 Mood, Genre & Listening Context Recommendations screen."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.i18n import t
from core.schemas import AnalysisReport, ModuleStatus
from ui.charts import plot_horizontal_scores, plot_segment_mood_timeline
from ui.components import (
    render_audio_player_bar,
    render_callout,
    render_model_header_card,
    render_page_hero,
)
from ui.theme import ACCENT_AMBER, ACCENT_PURPLE, ACCENT_TEAL


def render(
    lang: str,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, object],
    active_song_id: str | None,
) -> None:
    render_page_hero(
        t("phase3.mood_header", lang),
        t("phase3.mood_sub", lang),
        badge_text="Phase 3 • Active AI & Heuristics",
    )

    rep = reports.get(active_song_id) if active_song_id else None
    if not rep:
        st.info(t("app.no_track_selected", lang))
        return

    render_audio_player_bar(rep, audio_paths.get(rep.metadata.song_id))

    mood = rep.mood
    genre = rep.genre
    rec = rep.recommendations

    # --- Section 1: Acoustic Mood ---
    st.markdown(f'<div class="apd-section-title">{t("phase3.mood_section", lang)}</div>', unsafe_allow_html=True)
    render_model_header_card(
        "Acoustic Mood & Emotion Classifier",
        mood.status,
        mood.display_status,
        mood.model_name,
        mood.model_version,
        mood.score_type,
        mood.score_meaning or "Acoustic mood is kept separate from lyrical sentiment and vocal emotion.",
        inference_time_sec=mood.inference_time_sec,
    )

    if mood.unable_to_determine_reason:
        st.warning(f"{t('status.unable_to_determine', lang)}: {mood.unable_to_determine_reason}")

    if mood.top_moods:
        st.markdown("**Top Predicted Acoustic Moods:** " + " • ".join(f"`{m}`" for m in mood.top_moods))

    if mood.scores:
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.plotly_chart(
                plot_horizontal_scores(
                    mood.scores,
                    "Mood Score Distribution",
                    x_label=mood.score_type,
                    bar_color=ACCENT_PURPLE,
                ),
                use_container_width=True,
            )
        with c_m2:
            st.plotly_chart(plot_segment_mood_timeline(mood), use_container_width=True)

    col_ms, col_mu = st.columns(2)
    with col_ms:
        st.caption(f"**{t('phase3.supported_labels', lang)}:** " + (", ".join(mood.supported_labels) or "None"))
    with col_mu:
        st.caption(f"**{t('phase3.unsupported_labels', lang)}:** " + (", ".join(mood.unsupported_labels) or "None"))

    with st.expander(f"Mood {t('phase3.model_info', lang)} (Original Model Labels & Inferred Associations)"):
        if mood.inferred_associations:
            st.markdown("**AudioSet Label Mapping Transparency (Direct vs. Approximate Inferred Associations):**")
            st.dataframe(pd.DataFrame(mood.inferred_associations), use_container_width=True, hide_index=True)
        if mood.raw_model_scores:
            st.markdown("**Original Raw Model Label Scores:**")
            st.json(mood.raw_model_scores)
        if mood.supporting_acoustic_features:
            st.markdown("**Supporting Acoustic Context:**")
            st.json(mood.supporting_acoustic_features)
        for lim in mood.limitations:
            st.markdown(f"- {lim}")

    st.markdown("---")

    # --- Section 2: Genre Ranking ---
    st.markdown(f'<div class="apd-section-title">{t("phase3.genre_section", lang)}</div>', unsafe_allow_html=True)
    render_model_header_card(
        "Multi-Label Genre Classifier",
        genre.status,
        genre.display_status,
        genre.model_name,
        genre.model_version,
        genre.score_type,
        genre.score_meaning or "AudioSet supervised genre sigmoid scores.",
        inference_time_sec=genre.inference_time_sec,
    )

    if genre.unable_to_determine_reason:
        st.warning(f"{t('status.unable_to_determine', lang)}: {genre.unable_to_determine_reason}")

    if genre.predicted_genres:
        st.markdown("**Predicted Genres:** " + " • ".join(f"`{g}`" for g in genre.predicted_genres))

    if genre.scores:
        c_g1, c_g2 = st.columns([1.3, 1.0])
        with c_g1:
            st.plotly_chart(
                plot_horizontal_scores(
                    genre.scores,
                    "Supported Genre Ranking",
                    x_label="AudioSet Sigmoid Score",
                    bar_color=ACCENT_TEAL,
                ),
                use_container_width=True,
            )
        with c_g2:
            if genre.segments:
                seg_rows = [
                    {
                        "Window": f"{s.start_sec:.1f}–{s.end_sec:.1f}s",
                        "Top Genre": s.top_label,
                        "Active Tags": ", ".join(s.labels) if s.labels else "—",
                    }
                    for s in genre.segments
                ]
                st.markdown("**Segment-Level Genre Timeline**")
                st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)
            if genre.raw_audioset_music_tags:
                st.markdown("**Raw AudioSet Context Tags (Informational)**")
                st.json(genre.raw_audioset_music_tags)

    col_gs, col_gu = st.columns(2)
    with col_gs:
        st.caption(f"**{t('phase3.supported_labels', lang)}:** " + (", ".join(genre.supported_labels) or "None"))
    with col_gu:
        st.caption(f"**{t('phase3.unsupported_labels', lang)}:** " + (", ".join(genre.unsupported_labels) or "None"))

    with st.expander(f"Genre {t('phase3.model_info', lang)}"):
        for lim in genre.limitations:
            st.markdown(f"- {lim}")

    st.markdown("---")

    # --- Section 3: Listening Recommendations ---
    st.markdown(f'<div class="apd-section-title">{t("phase3.rec_section", lang)}</div>', unsafe_allow_html=True)
    render_callout(rec.disclaimer)

    if rec.status != ModuleStatus.COMPLETED and rec.unable_to_determine_reason:
        st.warning(rec.unable_to_determine_reason)
    elif rec.recommendations:
        rec_scores = {r.context: r.suitability_score for r in rec.recommendations}
        st.plotly_chart(
            plot_horizontal_scores(
                rec_scores,
                "Context Suitability Ranking (Heuristic Score 0.0–1.0 — Not AI Probability)",
                x_label="Heuristic Suitability Score",
                bar_color=ACCENT_AMBER,
                top_n=12,
                height=380,
            ),
            use_container_width=True,
        )

        rec_cols = st.columns(3)
        for idx, item in enumerate(rec.recommendations[:6]):
            with rec_cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="apd-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong style="color:#F8FAFC;">{item.context}</strong>
                            <span class="apd-badge apd-badge-completed">{item.suitability_score:.2f}</span>
                        </div>
                        <div style="font-size:0.75rem;color:#14B8A6;margin-top:0.2rem;">{item.score_type}</div>
                        <p style="font-size:0.82rem;color:#CBD5E1;margin:0.45rem 0;">{item.rationale}</p>
                        <div style="font-size:0.75rem;color:#94A3B8;">Signals: {', '.join(item.supporting_signals)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
