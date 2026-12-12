"""Administrator operational statistics, service health, user controls, and sanitized audit log page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.i18n import t
from ui.api_client import APIError, PlatformAPIClient
from ui.components import render_kpi_card, render_page_hero


def render(lang: str, api_client: PlatformAPIClient) -> None:
    render_page_hero(
        t("phase8.admin_header", lang),
        t("phase8.admin_sub", lang),
        badge_text="Admin RBAC Only • Zero Private Content Exposure",
    )

    user = st.session_state.get("auth_user") or {}
    if user.get("role") != "admin":
        st.error("403 Forbidden: Administrator role is required.")
        return

    try:
        stats = api_client.admin_stats()
        users = api_client.admin_users()
        logs = api_client.admin_audit_logs()
    except APIError as exc:
        st.error(exc.message)
        return

    m = stats["metrics"]
    infra = stats["infrastructure"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Registered Users", str(m["total_users"]), f"Active: {m['active_users']} | Suspended: {m['suspended_users']}")
    with c2:
        render_kpi_card("Uploaded Songs", str(m["total_songs"]), f"Storage: {m['total_storage_bytes'] / (1024 * 1024):.2f} MB")
    with c3:
        jc = m["jobs"]
        render_kpi_card("Jobs Summary", f"{jc['completed']} Done", f"Q:{jc['queued']} R:{jc['running']} F:{jc['failed']}")
    with c4:
        render_kpi_card(
            "Infrastructure Health",
            f"DB:{'OK' if infra['database_ok'] else 'DOWN'} • Redis:{'OK' if infra['redis_ok'] else 'DOWN'}",
            f"Celery Workers Online: {infra['celery_workers_online']}",
        )

    st.markdown('<div class="apd-section-title">Registered Accounts (Non-Sensitive View)</div>', unsafe_allow_html=True)
    for u in users:
        uc1, uc2, uc3 = st.columns([3, 1, 1])
        with uc1:
            st.markdown(f"**{u['email']}** (`{u['role']}`) — Active: `{u['is_active']}`")
        with uc2:
            if u["user_id"] != user.get("user_id"):
                label = "Suspend" if u["is_active"] else "Reactivate"
                if st.button(label, key=f"adm_tog_{u['user_id']}"):
                    api_client.admin_set_user_active(u["user_id"], not u["is_active"])
                    st.rerun()
        with uc3:
            st.caption(u["created_at"][:10])

    st.markdown('<div class="apd-section-title">Non-Sensitive Audit Events</div>', unsafe_allow_html=True)
    if logs:
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
