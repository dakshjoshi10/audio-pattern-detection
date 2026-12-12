"""Session music library with search, playback, active selection, and deletion controls."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from backend.services import AudioIntelligenceService
from core.i18n import t
from core.schemas import AnalysisReport
from ui.api_client import APIError, PlatformAPIClient
from ui.components import render_page_hero, render_status_badge


def _render_persistent_library(lang: str, api_client: PlatformAPIClient, reports: dict[str, AnalysisReport], active_song_id: str | None) -> None:
    col_q, col_fmt = st.columns([3, 1])
    with col_q:
        q = st.text_input("Search persistent library by title/filename", key="db_lib_q").strip()
    with col_fmt:
        fmt = st.selectbox("Format", options=["", "wav", "mp3", "flac", "m4a"], format_func=lambda x: x.upper() if x else "All Formats", key="db_lib_fmt")

    try:
        songs = api_client.list_songs(q=q, fmt=fmt)
    except APIError as exc:
        st.error(exc.message)
        return

    if not songs:
        st.info(t("library.empty", lang))
        return

    for s in songs:
        sid = s["song_id"]
        is_active = sid == active_song_id
        st.markdown(
            f"""
            <div class="apd-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <strong style="font-size:1.02rem;color:#F8FAFC;">{s['title']}</strong>
                        <span style="color:#94A3B8;font-size:0.84rem;margin-left:0.6rem;">
                            {s['format'].upper()} • {s['duration_sec']:.2f}s • {s['sample_rate']:,} Hz • {s['channels']} ch • {s['file_size_bytes'] / 1024:.1f} KB
                        </span>
                    </div>
                    <div>{render_status_badge("completed" if s["analysis_status"] == "completed" else "partial", s["analysis_status"])}</div>
                </div>
                <div style="font-size:0.80rem;color:#94A3B8;margin-top:0.35rem;">
                    ID: {sid} | SHA-256: {s['sha256'][:16]}... | Uploaded: {s['created_at'][:19]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("Load Analysis / Activate", key=f"db_load_{sid}", disabled=is_active, use_container_width=True):
                try:
                    res = api_client.get_song_analysis(sid)
                    rep = AnalysisReport.model_validate(res["report"])
                    reports[sid] = rep
                    st.session_state["active_song_id"] = sid
                    st.success("Loaded persisted analysis report into workspace.")
                    st.rerun()
                except APIError as exc:
                    st.warning(exc.message)
        with b2:
            if st.button("Play Original", key=f"db_play_{sid}", use_container_width=True):
                try:
                    raw = api_client.fetch_audio_bytes(sid, "original")
                    st.audio(raw, format=s["mime_type"])
                except APIError as exc:
                    st.error(exc.message)
        with b3:
            if st.button("Re-analyze (Celery)", key=f"db_re_{sid}", use_container_width=True):
                try:
                    job = api_client.submit_analysis(sid, {"execution_profile": st.session_state.get("execution_profile", "cloud_lightweight")})
                    st.success(f"Queued Celery job `{job['job_id']}`.")
                except APIError as exc:
                    st.error(exc.message)
        with b4:
            if st.button(t("library.delete_track", lang), key=f"db_del_{sid}", use_container_width=True):
                try:
                    api_client.delete_song(sid)
                    reports.pop(sid, None)
                    if st.session_state.get("active_song_id") == sid:
                        st.session_state["active_song_id"] = next(iter(reports.keys()), None)
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, object],
    active_song_id: str | None,
    api_client: Optional[PlatformAPIClient] = None,
) -> None:
    render_page_hero(
        t("library.header", lang),
        t("library.subheader", lang),
        badge_text="Persistent DB Library" if (api_client is not None and st.session_state.get("auth_user")) else f"{len(reports)} Tracks",
    )

    if api_client is not None and st.session_state.get("auth_user"):
        _render_persistent_library(lang, api_client, reports, active_song_id)
        return

    if not reports:
        st.info(t("library.empty", lang))
        return

    col_search, col_clear = st.columns([3, 1])
    with col_search:
        query = st.text_input("Filter tracks by title or format", placeholder="Search...").strip().lower()
    with col_clear:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button(t("library.clear_all", lang), type="secondary", use_container_width=True):
            service.storage.clear_session()
            st.session_state["reports"] = {}
            st.session_state["audio_paths"] = {}
            st.session_state["active_song_id"] = None
            st.success("All session tracks and temporary audio files have been deleted.")
            st.rerun()

    for song_id in list(reports.keys()):
        rep = reports[song_id]
        m = rep.metadata
        if query and query not in m.title.lower() and query not in m.format.lower():
            continue

        is_active = song_id == active_song_id
        with st.container():
            st.markdown(
                f"""
                <div class="apd-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <div>
                            <strong style="font-size:1.02rem;color:#F8FAFC;">{m.title}</strong>
                            <span style="color:#94A3B8;font-size:0.84rem;margin-left:0.6rem;">
                                {m.format.upper()} • {m.duration_sec:.2f}s • {m.sample_rate:,} Hz • {m.channels} ch • {m.file_size_bytes / 1024:.1f} KB
                            </span>
                        </div>
                        <div>
                            {render_status_badge("completed", "Active Track") if is_active else ""}
                        </div>
                    </div>
                    <div style="font-size:0.80rem;color:#94A3B8;margin-top:0.35rem;">
                        Codec: {m.codec or 'N/A'} | Decoder: {m.decoder_used} | SHA-256: {m.sha256[:16]}...
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p_col, b1_col, b2_col = st.columns([2.2, 1, 1])
            with p_col:
                ap = audio_paths.get(song_id)
                if ap and ap.exists():
                    st.audio(ap.read_bytes(), format=m.mime_type)
            with b1_col:
                if st.button(
                    t("library.select_active", lang),
                    key=f"activate_{song_id}",
                    disabled=is_active,
                    use_container_width=True,
                ):
                    st.session_state["active_song_id"] = song_id
                    st.rerun()
            with b2_col:
                if st.button(
                    t("library.delete_track", lang),
                    key=f"delete_{song_id}",
                    use_container_width=True,
                ):
                    service.delete_song_artifacts(m.stored_filename, song_id=song_id)
                    st.session_state["reports"].pop(song_id, None)
                    st.session_state["audio_paths"].pop(song_id, None)
                    if st.session_state.get("active_song_id") == song_id:
                        remaining = list(st.session_state["reports"].keys())
                        st.session_state["active_song_id"] = remaining[0] if remaining else None
                    st.rerun()
