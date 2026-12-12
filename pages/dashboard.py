"""Dashboard overview screen with Phase 1-3 KPIs and visualizations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.i18n import t
from core.schemas import AnalysisReport
from ui.charts import (
    plot_band_distribution,
    plot_fft_spectrum,
    plot_horizontal_scores,
    plot_waveform,
)
from ui.components import (
    render_audio_player_bar,
    render_callout,
    render_kpi_card,
    render_page_hero,
)
from ui.theme import ACCENT_PURPLE, ACCENT_TEAL


def render(
    lang: str,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, object],
    active_song_id: str | None,
) -> None:
    render_page_hero(
        t("dashboard.header", lang),
        t("dashboard.subheader", lang),
        badge_text=t("app.phase_badge", lang),
    )

    render_callout(t("app.medical_disclaimer", lang))

    active_report = reports.get(active_song_id) if active_song_id else None
    if not active_report and reports:
        first_id = next(iter(reports))
        active_report = reports[first_id]
        st.session_state["active_song_id"] = first_id

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card(t("dashboard.kpi_tracks", lang), str(len(reports)), "Isolated session")
    with c2:
        bpm_str = (
            f"{active_report.rhythm.bpm:.1f}"
            if active_report and active_report.rhythm.bpm is not None
            else (t("status.unable_to_determine", lang) if active_report else "—")
        )
        render_kpi_card(t("dashboard.kpi_bpm", lang), bpm_str, active_report.rhythm.stability_label if active_report else "Awaiting")
    with c3:
        key_str = active_report.pitch.estimated_key if active_report else "—"
        render_kpi_card(t("dashboard.kpi_key", lang), key_str, "Chroma fit" if active_report else "Awaiting")
    with c4:
        qi_str = f"{active_report.quality.technical_quality_index:.1f}/100" if active_report else "—"
        render_kpi_card(t("dashboard.kpi_quality", lang), qi_str, "Signal integrity")
    with c5:
        mood_str = (
            active_report.mood.top_moods[0]
            if active_report and active_report.mood.top_moods
            else (active_report.mood.display_status if active_report else "—")
        )
        render_kpi_card(t("dashboard.kpi_mood", lang), mood_str, active_report.mood.score_type if active_report else "Phase 3 AI")
    with c6:
        genre_str = (
            active_report.genre.predicted_genres[0]
            if active_report and active_report.genre.predicted_genres
            else (active_report.genre.display_status if active_report else "—")
        )
        render_kpi_card(t("dashboard.kpi_genre", lang), genre_str, active_report.genre.score_type if active_report else "Phase 3 AI")

    if not active_report:
        st.info(t("app.no_track_selected", lang))
        if st.button(t("dashboard.quick_upload_cta", lang), type="primary"):
            st.session_state["current_page"] = "upload"
            st.rerun()
        return

    render_audio_player_bar(active_report, audio_paths.get(active_report.metadata.song_id))

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_waveform(active_report.signal), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_fft_spectrum(active_report.signal), use_container_width=True)

    col_m, col_g = st.columns(2)
    with col_m:
        st.plotly_chart(
            plot_horizontal_scores(
                active_report.mood.scores,
                "Acoustic Mood Scores (Uncalibrated)",
                x_label="Score",
                bar_color=ACCENT_PURPLE,
                top_n=8,
                height=290,
            ),
            use_container_width=True,
        )
    with col_g:
        st.plotly_chart(
            plot_horizontal_scores(
                active_report.genre.scores,
                "Genre Scores (AudioSet Sigmoid)",
                x_label="Sigmoid Score",
                bar_color=ACCENT_TEAL,
                top_n=8,
                height=290,
            ),
            use_container_width=True,
        )

    col_b, col_s = st.columns([1.0, 1.3])
    with col_b:
        st.plotly_chart(plot_band_distribution(active_report.quality), use_container_width=True)
    with col_s:
        st.markdown(f'<div class="apd-section-title">{t("dashboard.recent_tracks", lang)}</div>', unsafe_allow_html=True)
        rows = []
        for rep in reports.values():
            rows.append(
                {
                    "Title": rep.metadata.title,
                    "Profile": rep.execution_profile,
                    "BPM": rep.rhythm.bpm if rep.rhythm.bpm is not None else "N/A",
                    "Top Mood": ", ".join(rep.mood.top_moods[:2]) if rep.mood.top_moods else rep.mood.display_status,
                    "Top Genre": ", ".join(rep.genre.predicted_genres[:2]) if rep.genre.predicted_genres else rep.genre.display_status,
                    "Tech Quality": rep.quality.technical_quality_index,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
