"""Full-Platform Background Celery Jobs, Multi-Track Batch Upload, and Persistent Playlists screen."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.config import get_config
from core.i18n import t
from ui.api_client import APIError, PlatformAPIClient
from ui.components import render_page_hero


def render(lang: str, api_client: PlatformAPIClient) -> None:
    cfg = get_config()
    render_page_hero(
        t("phase8.jobs_header", lang),
        t("phase8.jobs_sub", lang),
        badge_text="Redis + Celery • Batch Processing • Playlists",
    )

    tab_jobs, tab_batch, tab_pl = st.tabs(["Background Jobs", "Batch Upload & Analysis", "Persistent Playlists"])

    with tab_jobs:
        if st.button("Refresh Job Queue", key="refresh_jobs_btn"):
            st.rerun()
        try:
            jobs = api_client.list_jobs()
        except APIError as exc:
            st.error(exc.message)
            jobs = []

        if not jobs:
            st.info("No background jobs submitted yet.")
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Job ID": j["job_id"][:8],
                            "Song ID": j["song_id"][:8],
                            "Status": j["status"],
                            "Stage": j["current_stage"],
                            "Progress %": j["progress_pct"],
                            "Profile": j["execution_profile"],
                            "Error": j["sanitized_error"] or "—",
                        }
                        for j in jobs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            for j in jobs[:10]:
                c1, c2, c3 = st.columns([3, 1, 1])
                with c1:
                    st.caption(f"Job `{j['job_id']}` • Status: **{j['status']}** ({j['progress_pct']}%)")
                with c2:
                    if j["status"] in {"queued", "running"} and st.button("Cancel", key=f"c_{j['job_id']}"):
                        try:
                            api_client.cancel_job(j["job_id"])
                            st.rerun()
                        except APIError as exc:
                            st.error(exc.message)
                with c3:
                    if j["status"] in {"failed", "cancelled"} and st.button("Retry", key=f"r_{j['job_id']}"):
                        try:
                            api_client.retry_job(j["job_id"])
                            st.rerun()
                        except APIError as exc:
                            st.error(exc.message)

    with tab_batch:
        st.caption(f"Batch limits: up to {cfg.max_batch_files} tracks per batch, {cfg.max_upload_size_mb} MB & {cfg.max_audio_duration_sec}s each.")
        batch_files = st.file_uploader(
            "Select multiple audio files for batch queuing",
            type=list(cfg.supported_formats),
            accept_multiple_files=True,
            key="batch_uploader",
        )
        batch_title = st.text_input("Batch Title", value="Research Batch Run", key="batch_title_in")
        batch_profile = st.selectbox("Profile", options=["cloud_lightweight", "local_advanced"], key="batch_prof_sel")
        rights = st.checkbox("I confirm rights & authorization to process all selected batch files.", key="batch_rights")
        if st.button("Submit Batch to Celery Queue", type="primary", disabled=not batch_files):
            if not rights:
                st.warning("Authorization confirmation is required.")
            else:
                try:
                    tuples = [(f.name, f.getvalue()) for f in batch_files]
                    res = api_client.submit_batch_files(tuples, rights_confirmed=True, title=batch_title, profile=batch_profile)
                    st.session_state["last_batch_id"] = res["batch_id"]
                    st.success(f"Batch `{res['batch_id']}` queued with {res['total_tracks']} job(s).")
                except APIError as exc:
                    st.error(exc.message)

        if st.session_state.get("last_batch_id"):
            bid = st.session_state["last_batch_id"]
            if st.button("Generate Consolidated Batch Excel (.xlsx)", key="batch_xlsx_btn"):
                try:
                    rep = api_client.generate_report({"format": "batch_xlsx", "batch_id": bid})
                    xlsx_bytes = api_client.download_report(rep["report_id"])
                    st.download_button(
                        "Download Batch Workbook (.xlsx)",
                        data=xlsx_bytes,
                        file_name=f"batch_{bid[:8]}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                except APIError as exc:
                    st.error(exc.message)

    with tab_pl:
        with st.form("new_pl_form"):
            pl_name = st.text_input("Playlist / Collection Name")
            pl_type = st.selectbox(
                "Collection Type",
                options=["manual", "Relaxation", "Study", "Meditation", "Exercise", "Sleep preparation"],
            )
            pl_desc = st.text_input("Description (Optional)")
            if st.form_submit_button("Create Persistent Playlist"):
                try:
                    api_client.create_playlist(pl_name, collection_type=pl_type, description=pl_desc)
                    st.success("Playlist created.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

        try:
            playlists = api_client.list_playlists()
            songs = api_client.list_songs()
        except APIError as exc:
            st.error(exc.message)
            playlists, songs = [], []

        for pl in playlists:
            with st.expander(f"{pl['name']} [{pl['collection_type']}] — {len(pl['tracks'])} tracks", expanded=True):
                if pl["description"]:
                    st.caption(pl["description"])
                for tr in pl["tracks"]:
                    tc1, tc2 = st.columns([4, 1])
                    with tc1:
                        st.markdown(f"- **{tr['title']}** (`{tr['song_id'][:8]}`)")
                    with tc2:
                        if st.button("Remove", key=f"rm_{pl['playlist_id']}_{tr['song_id']}"):
                            api_client.remove_track_from_playlist(pl["playlist_id"], tr["song_id"])
                            st.rerun()
                if songs:
                    pick_s = st.selectbox(
                        "Add Track to Playlist",
                        options=[s["song_id"] for s in songs],
                        format_func=lambda sid: next(x["title"] for x in songs if x["song_id"] == sid),
                        key=f"add_sel_{pl['playlist_id']}",
                    )
                    c_a, c_d = st.columns(2)
                    with c_a:
                        if st.button("Add Selected Track", key=f"add_btn_{pl['playlist_id']}"):
                            api_client.add_track_to_playlist(pl["playlist_id"], pick_s)
                            st.rerun()
                    with c_d:
                        if st.button("Delete Playlist", key=f"del_pl_{pl['playlist_id']}"):
                            api_client.delete_playlist(pl["playlist_id"])
                            st.rerun()
