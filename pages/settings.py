"""Platform settings, language configuration, execution profile, and privacy deletion controls."""

from __future__ import annotations

import streamlit as st

from backend.services import AudioIntelligenceService
from core.config import EXECUTION_PROFILES, get_config
from core.i18n import LANGUAGE_OPTIONS, t
from ui.components import render_callout, render_page_hero


def render(lang: str, service: AudioIntelligenceService) -> None:
    cfg = get_config()
    render_page_hero(
        t("settings.header", lang),
        t("settings.subheader", lang),
        badge_text="Privacy by Default • Phase 3 Profiles",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="apd-section-title">Interface Language</div>', unsafe_allow_html=True)
        selected = st.selectbox(
            t("app.language_label", lang),
            options=list(LANGUAGE_OPTIONS.keys()),
            index=list(LANGUAGE_OPTIONS.keys()).index(lang if lang in LANGUAGE_OPTIONS else "en"),
            format_func=lambda code: LANGUAGE_OPTIONS[code],
            key="settings_lang_selector",
        )
        if selected != lang:
            st.session_state["ui_language"] = selected
            st.rerun()

        st.caption(
            "Planned future interface languages: " + ", ".join(cfg.planned_ui_languages).upper()
        )

        st.markdown('<div class="apd-section-title">Default Phase 3 Execution Profile</div>', unsafe_allow_html=True)
        prof_keys = list(EXECUTION_PROFILES.keys())
        cur_prof = st.session_state.get("execution_profile", cfg.execution_profile)
        picked_prof = st.selectbox(
            "AI Inference Profile",
            options=prof_keys,
            index=prof_keys.index(cur_prof) if cur_prof in prof_keys else 0,
            format_func=lambda k: EXECUTION_PROFILES[k]["label"],
            key="settings_profile_select",
        )
        if picked_prof != cur_prof:
            st.session_state["execution_profile"] = picked_prof
        st.caption(EXECUTION_PROFILES[picked_prof]["description"])

    with col2:
        st.markdown('<div class="apd-section-title">Active Cloud / Local Limits</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            - **Max Upload Size:** `{cfg.max_upload_size_mb} MB`
            - **Max Track Duration:** `{cfg.max_audio_duration_sec} s`
            - **Analysis Sample Rate:** `{cfg.analysis_sample_rate:,} Hz`
            - **External APIs:** `{'Enabled' if cfg.allow_external_apis else 'Disabled (Local Pretrained Models + DSP)'}`
            - **Non-Commercial Models (NLLB-200 CC-BY-NC-4.0):** `{'Allowed' if cfg.allow_noncommercial_models else 'Disabled (Policy)'}`
            - **Session Temp TTL:** `{cfg.temp_session_ttl_sec} s`
            - **Cloud AI Model:** `{cfg.ast_model_id}`
            - **Advanced AI Model:** `{cfg.clap_model_id}`
            """
        )

    render_callout(
        "All uploaded audio files are stored inside an isolated per-session temporary directory using opaque server-generated filenames. "
        "Model weights are cached locally; user audio and predictions are NEVER shared or cached globally across sessions."
    )

    st.markdown('<div class="apd-section-title">Session Data & Deletion Controls</div>', unsafe_allow_html=True)
    st.caption(f"Isolated Session ID: `{service.storage.session_id}`")
    if st.button("Delete All Session Audio & Analysis History", type="secondary"):
        removed = service.storage.clear_session()
        st.session_state["reports"] = {}
        st.session_state["audio_paths"] = {}
        st.session_state["active_song_id"] = None
        st.success(f"Deleted {removed} temporary audio file(s) and cleared session analysis history.")
        st.rerun()
