"""Theme injection and shared Plotly dark-navy layout helpers."""

from __future__ import annotations

from pathlib import Path
import plotly.graph_objects as go
import streamlit as st

ACCENT_PURPLE = "#7C5CFF"
ACCENT_TEAL = "#14B8A6"
ACCENT_AMBER = "#F59E0B"
ACCENT_ROSE = "#F43F5E"
TEXT_PRIMARY = "#E6ECF5"
TEXT_MUTED = "#94A3B8"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"


def inject_custom_theme() -> None:
    """Load custom CSS from assets/style.css into the Streamlit page."""
    css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    """Apply consistent dark navy/charcoal styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT_PRIMARY), x=0.01) if title else None,
        height=height,
        margin=dict(l=46, r=20, t=42 if title else 20, b=42),
        paper_bgcolor="rgba(18, 24, 43, 0.65)",
        plot_bgcolor="rgba(11, 16, 32, 0.85)",
        font=dict(color=TEXT_PRIMARY, size=12),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            title_font=dict(size=11, color=TEXT_MUTED),
            tickfont=dict(size=10, color=TEXT_MUTED),
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            title_font=dict(size=11, color=TEXT_MUTED),
            tickfont=dict(size=10, color=TEXT_MUTED),
        ),
        legend=dict(
            bgcolor="rgba(18, 24, 43, 0.7)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
            font=dict(size=11, color=TEXT_PRIMARY),
        ),
        hovermode="x unified",
    )
    return fig
