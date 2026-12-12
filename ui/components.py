"""Reusable UI cards, status badges, audio playback bar, and AI prediction panels."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import streamlit as st

from core.schemas import AnalysisReport, FutureModuleResult, ModuleStatus


def render_page_hero(title: str, subtitle: str, badge_text: str = "") -> None:
    badge_html = (
        f'<span class="apd-badge apd-badge-unconfigured" style="margin-bottom:0.45rem;">{html.escape(badge_text)}</span><br/>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="apd-hero">
            {badge_html}
            <h1 class="apd-hero-title">{html.escape(title)}</h1>
            <div class="apd-hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="apd-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="apd-card">
            <div class="apd-kpi-label">{html.escape(label)}</div>
            <div class="apd-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status: ModuleStatus | str, label: Optional[str] = None) -> str:
    val = status.value if isinstance(status, ModuleStatus) else str(status)
    text = label or val.replace("_", " ").title()
    css_class = "apd-badge-unconfigured"
    if val == "completed":
        css_class = "apd-badge-completed"
    elif val in {"partial", "unable_to_determine", "disabled"}:
        css_class = "apd-badge-partial"
    elif val in {"failed", "warning"}:
        css_class = "apd-badge-warning"
    return f'<span class="apd-badge {css_class}">{html.escape(text)}</span>'


def render_callout(text: str) -> None:
    st.markdown(
        f'<div class="apd-callout">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_audio_player_bar(report: AnalysisReport, audio_path: Optional[Path]) -> None:
    """Render compact active track info + browser audio player."""
    m = report.metadata
    with st.container():
        st.markdown(
            f"""
            <div class="apd-card" style="padding:0.85rem 1.1rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <strong style="color:#F8FAFC;font-size:1rem;">{html.escape(m.title)}</strong>
                        <span style="color:#94A3B8;font-size:0.84rem;margin-left:0.6rem;">
                            {html.escape(m.format.upper())} • {m.duration_sec:.2f}s • {m.sample_rate:,} Hz • {m.channels} ch
                        </span>
                    </div>
                    {render_status_badge(report.signal.status, "Signal Ready")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if audio_path and audio_path.exists():
            st.audio(audio_path.read_bytes(), format=m.mime_type)


def render_model_header_card(
    title: str,
    status: ModuleStatus | str,
    display_status: str,
    model_name: str,
    model_version: str,
    score_type: str,
    score_meaning: str,
    inference_time_sec: float = 0.0,
) -> None:
    """Render standardized AI model status, score semantics, and timing card."""
    badge = render_status_badge(status, display_status)
    time_txt = f" • <strong>Inference:</strong> {inference_time_sec:.2f}s" if inference_time_sec > 0 else ""
    st.markdown(
        f"""
        <div class="apd-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                <span style="font-size:1.05rem;font-weight:600;color:#F8FAFC;">{html.escape(title)}</span>
                {badge}
            </div>
            <div style="font-size:0.82rem;color:#94A3B8;margin-bottom:0.35rem;">
                <strong>Model:</strong> {html.escape(model_name)} &nbsp;|&nbsp;
                <strong>Version:</strong> {html.escape(model_version)} &nbsp;|&nbsp;
                <strong>Score Type:</strong> {html.escape(score_type)}{time_txt}
            </div>
            <div style="font-size:0.83rem;color:#CBD5E1;">{html.escape(score_meaning)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_future_module_card(
    title: str,
    result: FutureModuleResult,
    description: str,
    planned_capabilities: list[str],
    extra_notes: Optional[str] = None,
) -> None:
    """Render an honest, transparent status panel for Phase 4–8 AI modules."""
    badge = render_status_badge(result.status, result.display_status)
    st.markdown(
        f"""
        <div class="apd-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                <span style="font-size:1.05rem;font-weight:600;color:#F8FAFC;">{html.escape(title)}</span>
                {badge}
            </div>
            <p style="color:#CBD5E1;font-size:0.88rem;margin-bottom:0.6rem;">{html.escape(description)}</p>
            <div style="font-size:0.82rem;color:#94A3B8;">
                <strong>Model:</strong> {html.escape(result.model_name)} &nbsp;|&nbsp;
                <strong>Version:</strong> {html.escape(result.model_version)} &nbsp;|&nbsp;
                <strong>Score Type:</strong> {html.escape(result.score_type)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="apd-section-title">Planned Interface & Contract</div>', unsafe_allow_html=True)
        for item in planned_capabilities:
            st.markdown(f"- {item}")
    with col2:
        st.markdown('<div class="apd-section-title">Current Limitations & Safeguards</div>', unsafe_allow_html=True)
        if result.unable_to_determine_reason:
            st.info(result.unable_to_determine_reason)
        for lim in result.limitations:
            st.markdown(f"- {lim}")

    if extra_notes:
        render_callout(extra_notes)
