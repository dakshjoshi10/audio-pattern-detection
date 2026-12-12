"""Phase 3 Instrument Intelligence screen."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.i18n import t
from core.schemas import AnalysisReport
from ui.charts import plot_horizontal_scores, plot_instrument_activity_timeline
from ui.components import (
    render_audio_player_bar,
    render_callout,
    render_model_header_card,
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
        t("phase3.inst_header", lang),
        t("phase3.inst_sub", lang),
        badge_text="Phase 3 • AudioSet Instrument & Family Recognition",
    )

    rep = reports.get(active_song_id) if active_song_id else None
    if not rep:
        st.info(t("app.no_track_selected", lang))
        return

    render_audio_player_bar(rep, audio_paths.get(rep.metadata.song_id))
    inst = rep.instruments

    render_model_header_card(
        "Instrument & Family Recognition",
        inst.status,
        inst.display_status,
        inst.model_name,
        inst.model_version,
        inst.score_type,
        inst.score_meaning or "AudioSet instrument & family sigmoid outputs.",
        inference_time_sec=inst.inference_time_sec,
    )

    if inst.unable_to_determine_reason:
        st.warning(f"{t('status.unable_to_determine', lang)}: {inst.unable_to_determine_reason}")

    if inst.predicted_instruments:
        st.markdown('<div class="apd-section-title">Detected Instruments</div>', unsafe_allow_html=True)
        det_df = pd.DataFrame([it.model_dump() for it in inst.predicted_instruments])
        st.dataframe(det_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_horizontal_scores(
                inst.scores,
                "Supported Instrument Scores (Indian: Tabla, Sitar • Western: 9)",
                x_label="AudioSet Sigmoid Score",
                bar_color=ACCENT_TEAL,
                top_n=11,
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            plot_horizontal_scores(
                inst.instrument_families,
                "Parent Instrument Family Scores",
                x_label="AudioSet Sigmoid Score",
                bar_color=ACCENT_PURPLE,
                top_n=8,
            ),
            use_container_width=True,
        )

    if inst.segments:
        st.markdown(f'<div class="apd-section-title">{t("phase3.inst_timeline", lang)}</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_instrument_activity_timeline(inst), use_container_width=True)

        seg_rows = [
            {
                "Window": f"{s.start_sec:.1f}–{s.end_sec:.1f}s",
                "Top Instrument": s.top_label,
                "Active Instruments": ", ".join(s.labels) if s.labels else "—",
            }
            for s in inst.segments
        ]
        st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)

    render_callout(
        "Ontology Safeguard: Generic 'Drum' or 'Plucked string' predictions never substitute for Tabla, Dholak, or Sitar. "
        "Unsupported Indian instruments are explicitly separated below."
    )

    col_s, col_u = st.columns(2)
    with col_s:
        st.caption(f"**{t('phase3.supported_labels', lang)}:** " + (", ".join(inst.supported_labels) or "None"))
    with col_u:
        st.caption(f"**{t('phase3.unsupported_labels', lang)}:** " + (", ".join(inst.unsupported_labels) or "None"))

    with st.expander(f"Instrument {t('phase3.model_info', lang)}"):
        for lim in inst.limitations:
            st.markdown(f"- {lim}")
