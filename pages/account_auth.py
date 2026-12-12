"""Authentication, registration, profile settings, password change, and account deletion page."""

from __future__ import annotations

import streamlit as st

from core.i18n import LANGUAGE_OPTIONS, t
from ui.api_client import APIError, PlatformAPIClient
from ui.components import render_callout, render_page_hero


def render(lang: str, api_client: PlatformAPIClient) -> None:
    render_page_hero(
        t("phase8.auth_header", lang),
        t("phase8.auth_sub", lang),
        badge_text="Full-Platform Auth • Argon2id • JWT Rotation",
    )

    user = st.session_state.get("auth_user")
    if not user:
        tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])
        with tab_login:
            with st.form("login_form"):
                email = st.text_input("Email Address")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary")
                if submitted:
                    try:
                        data = api_client.login(email=email, password=password)
                        st.session_state["access_token"] = data["access_token"]
                        st.session_state["refresh_token"] = data["refresh_token"]
                        st.session_state["auth_user"] = data["user"]
                        st.success("Authenticated successfully.")
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)
        with tab_reg:
            with st.form("register_form"):
                reg_name = st.text_input("Full Name")
                reg_email = st.text_input("Email Address", key="reg_email")
                reg_pw = st.text_input("Password (minimum 8 characters)", type="password", key="reg_pw")
                reg_lang = st.selectbox("Preferred UI Language", options=list(LANGUAGE_OPTIONS.keys()), format_func=lambda k: LANGUAGE_OPTIONS[k])
                reg_sub = st.form_submit_button("Register Standard Account", type="primary")
                if reg_sub:
                    try:
                        api_client.register(email=reg_email, password=reg_pw, full_name=reg_name, lang=reg_lang)
                        st.success("Account registered. Please sign in with your credentials.")
                    except APIError as exc:
                        st.error(exc.message)

        render_callout(
            "Email verification and automated password-reset emails are explicitly not configured in this environment."
        )
        return

    st.success(f"Signed in as **{user['email']}** (`role: {user['role']}`)")
    used_mb = round(float(user.get("storage_used_bytes", 0)) / (1024 * 1024), 2)
    quota_mb = round(float(user.get("storage_quota_bytes", 0)) / (1024 * 1024), 1)
    st.caption(f"Private Storage Usage: {used_mb} MB / {quota_mb} MB")

    col1, col2 = st.columns(2)
    with col1:
        with st.form("profile_form"):
            new_name = st.text_input("Display Name", value=user.get("full_name", ""))
            pref_lang = st.selectbox(
                "Default Interface Language",
                options=list(LANGUAGE_OPTIONS.keys()),
                index=list(LANGUAGE_OPTIONS.keys()).index(user.get("preferred_ui_language", "en"))
                if user.get("preferred_ui_language") in LANGUAGE_OPTIONS
                else 0,
                format_func=lambda k: LANGUAGE_OPTIONS[k],
            )
            if st.form_submit_button("Save Profile"):
                try:
                    updated = api_client.update_me(new_name, pref_lang)
                    st.session_state["auth_user"] = updated
                    st.session_state["ui_language"] = pref_lang
                    st.success("Profile updated.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

        if st.button("Sign Out (Revoke Session)", type="secondary", use_container_width=True):
            api_client.logout()
            for k in ("access_token", "refresh_token", "auth_user", "reports", "audio_paths", "active_song_id"):
                if k in {"reports", "audio_paths"}:
                    st.session_state[k] = {}
                else:
                    st.session_state[k] = None
            st.rerun()

    with col2:
        with st.form("pw_form"):
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password (>=8 chars)", type="password")
            if st.form_submit_button("Change Password"):
                try:
                    api_client.change_password(cur_pw, new_pw)
                    st.session_state["access_token"] = None
                    st.session_state["refresh_token"] = None
                    st.session_state["auth_user"] = None
                    st.success("Password updated and prior sessions revoked. Please sign in again.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)

        with st.expander("Danger Zone: Delete Account & All Private Data"):
            del_pw = st.text_input("Confirm Password to Permanently Delete Account", type="password")
            if st.button("Permanently Delete My Account", type="secondary"):
                try:
                    api_client.delete_account(del_pw)
                    st.session_state["access_token"] = None
                    st.session_state["refresh_token"] = None
                    st.session_state["auth_user"] = None
                    st.session_state["reports"] = {}
                    st.success("Account and all private songs/reports permanently deleted.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.message)
