"""Multi-song acoustic, Phase 3 AI, and embedding cosine similarity comparison screen."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.services import AudioIntelligenceService
from core.i18n import t
from core.schemas import AnalysisReport
from reports.exporters import build_summary_row
from ui.charts import plot_similarity_heatmap
from ui.components import render_callout, render_page_hero
from ui.theme import ACCENT_AMBER, ACCENT_PURPLE, ACCENT_TEAL, apply_plotly_theme


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
) -> None:
    render_page_hero(
        t("nav.comparison", lang),
        "Side-by-side comparison of acoustic features, Phase 3 AI tags, and normalized cosine similarity.",
        badge_text="Phase 1–3 Comparison & Embeddings",
    )

    render_callout(t("phase3.similarity_disclaimer", lang))

    if len(reports) < 2:
        st.info("Upload and analyze at least 2 tracks in this session to compare them side by side.")
        return

    song_ids = list(reports.keys())
    selected_ids = st.multiselect(
        "Select 2 or more tracks to compare",
        options=song_ids,
        default=song_ids[: min(3, len(song_ids))],
        format_func=lambda sid: f"{reports[sid].metadata.title} ({reports[sid].metadata.format.upper()})",
    )

    if len(selected_ids) < 2:
        st.warning("Select at least 2 tracks.")
        return

    selected_reports = [reports[sid] for sid in selected_ids]
    rows = [build_summary_row(r) for r in selected_reports]
    df = pd.DataFrame(rows)

    compare_cols = [
        "title", "format", "duration_sec", "bpm", "estimated_key",
        "top_moods", "top_genres", "top_instruments",
        "lufs_integrated", "technical_quality_index", "embedding_method",
    ]
    st.dataframe(df[compare_cols], use_container_width=True, hide_index=True)

    # Cosine Similarity Matrix (CLAP > AST > 34-dim Acoustic Baseline)
    st.markdown(f'<div class="apd-section-title">{t("phase3.similarity_section", lang)}</div>', unsafe_allow_html=True)
    sim_data = service.compute_similarity(selected_reports)
    st.caption(f"Active similarity method: **{sim_data['method_label']}**")

    c_sim1, c_sim2 = st.columns([1.15, 1.0])
    with c_sim1:
        st.plotly_chart(plot_similarity_heatmap(sim_data), use_container_width=True)
    with c_sim2:
        st.markdown("**Pairwise Cosine Similarity Ranking**")
        st.dataframe(pd.DataFrame(sim_data["pairs"]), use_container_width=True, hide_index=True)

    # Side-by-side spectral band comparison chart
    fig = go.Figure()
    titles = [r.metadata.title for r in selected_reports]
    fig.add_trace(go.Bar(name="Bass %", x=titles, y=[r.quality.band_energy_pct.get("bass", 0) for r in selected_reports], marker_color=ACCENT_PURPLE))
    fig.add_trace(go.Bar(name="Midrange %", x=titles, y=[r.quality.band_energy_pct.get("midrange", 0) for r in selected_reports], marker_color=ACCENT_TEAL))
    fig.add_trace(go.Bar(name="Treble %", x=titles, y=[r.quality.band_energy_pct.get("treble", 0) for r in selected_reports], marker_color=ACCENT_AMBER))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Energy Share (%)")
    st.plotly_chart(apply_plotly_theme(fig, "Frequency Band Balance Comparison", height=320), use_container_width=True)

    csv_data = service.export_multi_csv(selected_reports)
    st.download_button(
        "Download Comparison CSV",
        data=csv_data.encode("utf-8"),
        file_name="song_comparison.csv",
        mime="text/csv",
    )
