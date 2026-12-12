"""Main Streamlit application entrypoint for Audio Pattern Detection (Standalone & Full-Platform Modes)."""

from __future__ import annotations

import uuid

import streamlit as st

from backend.services import AudioIntelligenceService
from core.config import get_config
from core.i18n import LANGUAGE_OPTIONS, t
from pages import (
    account_auth,
    admin_panel,
    audio_analysis,
    dashboard,
    instrument_intelligence,
    lyrics_language,
    mood_genre,
    music_library,
    platform_jobs,
    raag_intelligence,
    reports as reports_page,
    settings,
    song_comparison,
    upload_music,
    vocal_intelligence,
    wellness_research,
)
from ui.api_client import PlatformAPIClient
from ui.theme import inject_custom_theme

st.set_page_config(
    page_title="Audio Pattern Detection — AI Music Intelligence & Wellness",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    cfg = get_config()
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex
    if "ui_language" not in st.session_state:
        st.session_state["ui_language"] = cfg.default_ui_language
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "account_auth" if cfg.is_full_platform else "dashboard"
    if "execution_profile" not in st.session_state:
        st.session_state["execution_profile"] = cfg.execution_profile
    if "reports" not in st.session_state:
        st.session_state["reports"] = {}
    if "audio_paths" not in st.session_state:
        st.session_state["audio_paths"] = {}
    if "active_song_id" not in st.session_state:
        st.session_state["active_song_id"] = None
    for k in ("access_token", "refresh_token", "auth_user"):
        if k not in st.session_state:
            st.session_state[k] = None


NAV_ITEMS = [
    ("dashboard", "nav.dashboard", "◈"),
    ("upload", "nav.upload", "⇪"),
    ("library", "nav.library", "♫"),
    ("audio_analysis", "nav.audio_analysis", "∿"),
    ("mood_genre", "nav.mood_genre", "◐"),
    ("instruments", "nav.instruments", "♩"),
    ("vocals", "nav.vocals", "🎙"),
    ("raag", "nav.raag", "❖"),
    ("lyrics", "nav.lyrics", "文"),
    ("wellness", "nav.wellness", "✦"),
    ("comparison", "nav.comparison", "⇄"),
    ("reports", "nav.reports", "▤"),
    ("settings", "nav.settings", "⚙"),
]


def main() -> None:
    _init_session_state()
    inject_custom_theme()
    cfg = get_config()
    is_full = cfg.is_full_platform

    api_client: PlatformAPIClient | None = None
    if is_full:
        api_client = PlatformAPIClient(
            base_url=cfg.api_base_url,
            access_token=st.session_state.get("access_token"),
            refresh_token=st.session_state.get("refresh_token"),
        )
        # Keep refreshed tokens synced into session state cleanly
        if api_client.access_token != st.session_state.get("access_token"):
            st.session_state["access_token"] = api_client.access_token
        if api_client.refresh_token != st.session_state.get("refresh_token"):
            st.session_state["refresh_token"] = api_client.refresh_token

        ok_ready, ready_info = api_client.check_readiness()
        if not ok_ready:
            st.error(
                "Full-Platform Mode (`APP_MODE=full_platform`) requires the Flask REST API, PostgreSQL, and Redis. "
                f"Backend readiness check failed: `{ready_info}`. Refusing to fall back silently to standalone mode."
            )
            st.stop()

    service = AudioIntelligenceService(session_id=st.session_state["session_id"])
    service.storage.cleanup_expired_sessions()

    lang: str = st.session_state["ui_language"]
    reports = st.session_state["reports"]
    audio_paths = st.session_state["audio_paths"]
    active_song_id = st.session_state["active_song_id"]
    auth_user = st.session_state.get("auth_user")

    with st.sidebar:
        st.markdown(
            f"""
            <div class="apd-sidebar-brand">
                <h2>{t("app.title", lang)}</h2>
                <p>{t("app.subtitle", lang)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Mode: **{'Full Platform' if is_full else 'Standalone Demo'}**")

        selected_lang = st.selectbox(
            t("app.language_label", lang),
            options=list(LANGUAGE_OPTIONS.keys()),
            index=list(LANGUAGE_OPTIONS.keys()).index(lang if lang in LANGUAGE_OPTIONS else "en"),
            format_func=lambda code: LANGUAGE_OPTIONS[code],
            key="sidebar_lang_select",
        )
        if selected_lang != lang:
            st.session_state["ui_language"] = selected_lang
            st.rerun()

        if reports:
            song_ids = list(reports.keys())
            idx = song_ids.index(active_song_id) if active_song_id in song_ids else 0
            picked = st.selectbox(
                t("app.active_track", lang),
                options=song_ids,
                index=idx,
                format_func=lambda sid: reports[sid].metadata.title,
                key="sidebar_active_track",
            )
            if picked != active_song_id:
                st.session_state["active_song_id"] = picked
                active_song_id = picked

        st.markdown("---")

        nav_list = list(NAV_ITEMS)
        if is_full:
            nav_list = [("account_auth", "phase8.nav_account", "👤"), ("platform_jobs", "phase8.nav_jobs", "⚡")] + nav_list
            if auth_user and auth_user.get("role") == "admin":
                nav_list.append(("admin_panel", "phase8.nav_admin", "🛡"))

        current_page = st.session_state["current_page"]
        for page_key, locale_key, icon in nav_list:
            is_cur = current_page == page_key
            label = f"{icon}  {t(locale_key, lang)}"
            if st.button(
                label,
                key=f"nav_btn_{page_key}",
                type="primary" if is_cur else "secondary",
                use_container_width=True,
            ):
                st.session_state["current_page"] = page_key
                st.rerun()

        st.markdown("---")
        st.caption(f"{t('app.session_tracks', lang)}: {len(reports)}")
        st.caption(t("app.tagline", lang))

    page = st.session_state["current_page"]
    if is_full and not auth_user and page != "account_auth":
        st.warning("Sign in or create an account to access persistent libraries, background jobs, and reports.")
        account_auth.render(lang, api_client)
        return

    if page == "account_auth" and api_client is not None:
        account_auth.render(lang, api_client)
    elif page == "platform_jobs" and api_client is not None:
        platform_jobs.render(lang, api_client)
    elif page == "admin_panel" and api_client is not None:
        admin_panel.render(lang, api_client)
    elif page == "dashboard":
        dashboard.render(lang, reports, audio_paths, active_song_id)
    elif page == "upload":
        upload_music.render(lang, service, api_client=api_client)
    elif page == "library":
        music_library.render(lang, service, reports, audio_paths, active_song_id, api_client=api_client)
    elif page == "audio_analysis":
        audio_analysis.render(lang, reports, audio_paths, active_song_id)
    elif page == "mood_genre":
        mood_genre.render(lang, reports, audio_paths, active_song_id)
    elif page == "instruments":
        instrument_intelligence.render(lang, reports, audio_paths, active_song_id)
    elif page == "vocals":
        vocal_intelligence.render(lang, service, reports, audio_paths, active_song_id)
    elif page == "raag":
        raag_intelligence.render(lang, service, reports, audio_paths, active_song_id)
    elif page == "lyrics":
        lyrics_language.render(lang, service, reports, audio_paths, active_song_id)
    elif page == "wellness":
        wellness_research.render(lang, service, reports, audio_paths, active_song_id)
    elif page == "comparison":
        song_comparison.render(lang, service, reports)
    elif page == "reports":
        reports_page.render(lang, service, reports, active_song_id, api_client=api_client)
    elif page == "settings":
        settings.render(lang, service)


if __name__ == "__main__":
    main()
