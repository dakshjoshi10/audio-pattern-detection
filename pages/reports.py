"""Upgraded Consolidated Report Generator & Export Screen (PDF, Excel, JSON, CSV, Subtitles & DB History)."""

from __future__ import annotations

import json
from typing import Optional

import pandas as pd
import streamlit as st

from backend.services import AudioIntelligenceService
from core.i18n import t
from core.schemas import AnalysisReport
from reports.excel_exporter import generate_batch_excel_report, generate_excel_report
from reports.exporters import build_summary_row
from reports.pdf_exporter import DEFAULT_SECTIONS, generate_pdf_report
from ui.api_client import APIError, PlatformAPIClient
from ui.components import render_page_hero


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
    active_song_id: str | None,
    api_client: Optional[PlatformAPIClient] = None,
) -> None:
    render_page_hero(
        t("reports.header", lang),
        t("reports.subheader", lang),
        badge_text="PDF (Indic HarfBuzz) • Excel (.xlsx) • JSON • CSV • Subtitles",
    )

    # Full-platform run selector if persistent backend active
    selected_run_id: Optional[str] = None
    if api_client is not None and st.session_state.get("auth_user"):
        try:
            songs_list = api_client.list_songs()
            if songs_list:
                song_ids_db = [s["song_id"] for s in songs_list]
                def_idx = song_ids_db.index(active_song_id) if active_song_id in song_ids_db else 0
                picked_sid = st.selectbox(
                    "Select Persistent Song for Report",
                    options=song_ids_db,
                    index=def_idx,
                    format_func=lambda sid: next(f"{x['title']} ({x['format'].upper()})" for x in songs_list if x["song_id"] == sid),
                    key="rep_db_song_sel",
                )
                runs = api_client.list_analysis_runs(picked_sid)
                if runs:
                    selected_run_id = st.selectbox(
                        "Select Analysis Run",
                        options=[r["run_id"] for r in runs],
                        format_func=lambda rid: next(
                            f"{x['created_at'][:19]} • {x['execution_profile']} ({len(x['completed_modules'])} modules)"
                            for x in runs
                            if x["run_id"] == rid
                        ),
                        key="rep_db_run_sel",
                    )
                    if picked_sid not in reports or reports[picked_sid].job_id != next(x["job_id"] for x in runs if x["run_id"] == selected_run_id):
                        loaded = api_client.get_song_analysis(picked_sid, run_id=selected_run_id)
                        reports[picked_sid] = AnalysisReport.model_validate(loaded["report"])
                        active_song_id = picked_sid
                        st.session_state["active_song_id"] = picked_sid
        except APIError as exc:
            st.warning(f"Backend report sync warning: {exc.message}")

    if not reports:
        st.info(t("app.no_track_selected", lang))
        return

    song_ids = list(reports.keys())
    default_idx = song_ids.index(active_song_id) if active_song_id in song_ids else 0
    selected_id = st.selectbox(
        "Active Analyzed Track",
        options=song_ids,
        index=default_idx,
        format_func=lambda sid: f"{reports[sid].metadata.title} ({reports[sid].metadata.format.upper()}, {reports[sid].metadata.duration_sec:.1f}s)",
        key="rep_track_select",
    )
    rep = reports[selected_id]

    with st.expander("Report Configuration (Sections, Language & Privacy)", expanded=True):
        c_lang, c_lyr, c_res = st.columns(3)
        with c_lang:
            rep_lang = st.selectbox("Report Language", options=["en", "hi", "gu"], index=["en", "hi", "gu"].index(lang if lang in {"en", "hi", "gu"} else "en"))
        with c_lyr:
            inc_lyrics = st.checkbox("Include Lyrics & Translations", value=True)
        with c_res:
            inc_research = st.checkbox("Include Verified Wellness Citations", value=True)
        inc_sections = st.multiselect(
            "Report Sections",
            options=list(DEFAULT_SECTIONS),
            default=list(DEFAULT_SECTIONS),
        )
        include_arrays = st.checkbox("Include full waveform/spectrogram arrays in JSON", value=False)

    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in rep.metadata.title) or rep.metadata.song_id

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if api_client is not None and st.session_state.get("auth_user") and selected_run_id:
            if st.button(t("phase8.download_pdf", lang), type="primary", use_container_width=True):
                try:
                    api_client.generate_report(
                        {
                            "song_id": rep.metadata.song_id,
                            "run_id": selected_run_id,
                            "format": "pdf",
                            "ui_language": rep_lang,
                            "include_sections": inc_sections,
                            "include_lyrics": inc_lyrics,
                            "include_research": inc_research,
                        }
                    )
                    st.success("PDF generated and archived to Persistent Reports.")
                except APIError as exc:
                    st.error(exc.message)
        else:
            try:
                pdf_bytes = generate_pdf_report(
                    rep, ui_language=rep_lang, include_sections=inc_sections, include_lyrics=inc_lyrics, include_research=inc_research
                )
                st.download_button(
                    t("phase8.download_pdf", lang),
                    data=pdf_bytes,
                    file_name=f"{safe_stem}_report_{rep_lang}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )
            except Exception as exc:
                st.warning(f"PDF export unavailable in this runtime ({exc}); Excel, JSON, and CSV exports remain available.")

    with c2:
        if api_client is not None and st.session_state.get("auth_user") and selected_run_id:
            if st.button(t("phase8.download_xlsx", lang), use_container_width=True):
                try:
                    api_client.generate_report(
                        {
                            "song_id": rep.metadata.song_id,
                            "run_id": selected_run_id,
                            "format": "xlsx",
                            "include_sections": inc_sections,
                            "include_lyrics": inc_lyrics,
                            "include_research": inc_research,
                        }
                    )
                    st.success("Excel (.xlsx) archived to Persistent Reports.")
                except APIError as exc:
                    st.error(exc.message)
        else:
            try:
                xlsx_bytes = generate_excel_report(
                    rep, include_sections=inc_sections, include_lyrics=inc_lyrics, include_research=inc_research
                )
                st.download_button(
                    t("phase8.download_xlsx", lang),
                    data=xlsx_bytes,
                    file_name=f"{safe_stem}_workbook.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            except Exception as exc:
                st.warning(f"Excel export unavailable ({exc}).")

    with c3:
        st.download_button(
            t("reports.download_json", lang),
            data=service.export_json(rep, include_arrays=include_arrays).encode("utf-8"),
            file_name=f"{safe_stem}_analysis.json",
            mime="application/json",
            use_container_width=True,
        )
    with c4:
        st.download_button(
            t("reports.download_csv", lang),
            data=service.export_csv(rep).encode("utf-8"),
            file_name=f"{safe_stem}_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if rep.lyrics_transcription.active_segments:
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.download_button("Lyrics TXT", data=service.export_lyrics_txt(rep, timestamped=True).encode("utf-8"), file_name=f"{safe_stem}_lyrics.txt")
        with s2:
            st.download_button("Subtitles SRT", data=service.export_lyrics_srt(rep).encode("utf-8"), file_name=f"{safe_stem}.srt")
        with s3:
            st.download_button("Subtitles VTT", data=service.export_lyrics_vtt(rep).encode("utf-8"), file_name=f"{safe_stem}.vtt")
        with s4:
            st.download_button("Synchronized LRC", data=service.export_lyrics_lrc(rep).encode("utf-8"), file_name=f"{safe_stem}.lrc")

    if api_client is None:
        st.markdown("---")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if len(reports) > 1:
                try:
                    batch_bytes = generate_batch_excel_report(list(reports.values()))
                    st.download_button(
                        f"Download Consolidated Batch Excel ({len(reports)} tracks)",
                        data=batch_bytes,
                        file_name="apd_batch_summary.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.warning(f"Batch Excel unavailable ({exc}).")
        with b_col2:
            archive_payload = json.dumps(
                {"archive_version": "1.0", "reports": [r.model_dump(mode="json") for r in reports.values()]},
                ensure_ascii=False,
            )
            st.download_button(
                "Export Session Analysis Archive (.json)",
                data=archive_payload.encode("utf-8"),
                file_name="apd_session_archive.json",
                mime="application/json",
                use_container_width=True,
            )

        with st.expander("Import Validated Session Analysis Archive (.json)"):
            up_arch = st.file_uploader("Upload exported archive JSON", type=["json"], key="arch_import_up")
            if up_arch is not None and st.button("Validate & Import Archive", key="arch_import_btn"):
                try:
                    raw_arch = json.loads(up_arch.getvalue().decode("utf-8"))
                    items = raw_arch.get("reports", []) if isinstance(raw_arch, dict) else []
                    imported = 0
                    for item in items[:25]:
                        validated = AnalysisReport.model_validate(item)
                        st.session_state["reports"][validated.metadata.song_id] = validated
                        st.session_state["active_song_id"] = validated.metadata.song_id
                        imported += 1
                    st.success(f"Validated and imported {imported} analysis report(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid analysis archive rejected: {exc}")

    if api_client is not None and st.session_state.get("auth_user"):
        st.markdown("---")
        st.markdown('<div class="apd-section-title">Persistent Report History</div>', unsafe_allow_html=True)
        try:
            hist = api_client.list_reports()
        except APIError as exc:
            st.error(exc.message)
            hist = []
        if not hist:
            st.info("No archived reports yet. Generate PDF or Excel above to persist to PostgreSQL.")
        for h in hist[:20]:
            hc1, hc2, hc3 = st.columns([3, 1, 1])
            with hc1:
                st.markdown(f"**{h['format'].upper()}** (`{h['ui_language']}`) • {h['file_size_bytes'] / 1024:.1f} KB • `{h['created_at'][:19]}`")
            with hc2:
                try:
                    b_data = api_client.download_report(h["report_id"])
                    ext = "xlsx" if h["format"] == "batch_xlsx" else h["format"]
                    st.download_button(
                        "Download",
                        data=b_data,
                        file_name=f"apd_report_{h['report_id'][:8]}.{ext}",
                        key=f"dl_rep_{h['report_id']}",
                    )
                except APIError:
                    st.caption("Unavailable")
            with hc3:
                if st.button("Delete", key=f"del_rep_{h['report_id']}"):
                    api_client.delete_report(h["report_id"])
                    st.rerun()

    summary_row = build_summary_row(rep)
    st.markdown('<div class="apd-section-title">Exported Summary Preview (Matches Dashboard Values)</div>', unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame([{"Metric": k, "Value": str(v)} for k, v in summary_row.items()]),
        use_container_width=True,
        hide_index=True,
    )
