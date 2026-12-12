"""Phase 6 Lyrics, Language Detection, Manual Editor, Translation & Lyrical Intelligence Page."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from backend.services import AudioIntelligenceService
from core.config import get_config
from core.i18n import t
from core.pipeline import AnalysisOptions
from core.schemas import AnalysisReport, ModuleStatus, TranscriptSegment
from engines.lyrics_extraction import (
    WHISPER_MODEL_MAP,
    apply_user_transcript_edits,
    create_manual_transcript,
    restore_machine_transcript,
)
from ui.charts import plot_language_timeline, plot_lyrical_sentiment
from ui.components import render_callout, render_kpi_card, render_page_hero


def _explain_acoustic_vs_lyrical(rep: AnalysisReport) -> str:
    """Summarize separate modalities and explain divergences without averaging unrelated scores."""
    mood_txt = ", ".join(rep.mood.top_moods[:3]) if rep.mood.top_moods else rep.mood.display_status
    sent_txt = rep.lyrical_sentiment.overall_label
    low_mood = mood_txt.lower()

    if sent_txt in {"Negative"} and any(k in low_mood for k in ("happy", "energetic", "celebration", "excite")):
        return (
            "Acoustic–Lyrical Contrast Observed: The musical arrangement exhibits energetic or upbeat acoustic cues "
            f"({mood_txt}), whereas the textual lyrics carry predominantly Negative sentiment. "
            "Energetic tempo/timbre frequently accompanies bittersweet, breakup, or rebellious lyrics."
        )
    if sent_txt in {"Positive"} and any(k in low_mood for k in ("sad", "calm", "peaceful", "mysterious")):
        return (
            "Acoustic–Lyrical Contrast Observed: The musical texture sounds calm, subdued, or melancholic "
            f"({mood_txt}), while the lyrics express Positive, peaceful, or hopeful sentiment."
        )
    return (
        "Acoustic mood (audio timbre/rhythm), vocal acoustics (F0/vibrato), Raag candidates, and lyrical sentiment "
        "(text polarity) are measured independently by separate models and are intentionally never merged into a single blended emotion score."
    )


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, Path],
    active_song_id: Optional[str],
) -> None:
    render_page_hero(
        t("phase6.header", lang),
        t("phase6.sub", lang),
        badge_text="Phase 6 • Faster-Whisper • NLLB-200 • XLM-R",
    )

    render_callout(t("phase6.lang_independence", lang))

    if not reports or not active_song_id or active_song_id not in reports:
        st.info(t("app.no_track_selected", lang))
        return

    rep = reports[active_song_id]
    audio_path = audio_paths.get(active_song_id)
    lyr = rep.lyrics_transcription
    lid = rep.language_detection
    trn = rep.lyrics_translation
    snt = rep.lyrical_sentiment
    thm = rep.lyrical_themes

    # 1. Language Overview KPIs
    st.markdown(f'<div class="apd-section-title">{t("phase6.overview_title", lang)}</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Primary Language", lid.primary_language_name, lid.primary_language or "—")
    with k2:
        sec_str = ", ".join(s.upper() for s in lid.secondary_languages) if lid.secondary_languages else "None"
        render_kpi_card("Secondary Languages", sec_str, "Mixed: Yes" if lid.mixed_language_detected else "Mixed: No")
    with k3:
        render_kpi_card("Transcription Status", lyr.display_status, f"Source: {lyr.source_used}")
    with k4:
        render_kpi_card("Translation", trn.display_status, f"Target: {trn.target_language.upper()}" + (" (STALE)" if trn.is_stale or (lyr.stale_downstream and trn.status == ModuleStatus.COMPLETED) else ""))
    with k5:
        render_kpi_card("Lyrical Sentiment", snt.overall_label, "Text polarity only" + (" (STALE)" if snt.is_stale or (lyr.stale_downstream and snt.status == ModuleStatus.COMPLETED) else ""))

    # 2. Transcription Studio
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase6.studio_title", lang)}</div>', unsafe_allow_html=True)
    lang_mode = lyr.quality_indicators.get("language_selection_mode", "automatic_detected" if lyr.requested_language == "auto" else "manual_forced")
    st.caption(
        f"Language Mode: `{lang_mode}` | Note: Transcription models (Whisper EN/HI + specialized gujarati-ct2), "
        "translation pairs (NLLB-200), and text LID (`langid`) have independent language coverages."
    )
    if lyr.model_version == "gujarati-ct2" or lyr.requested_language == "gu" or lyr.detected_language == "gu":
        st.warning(
            "Gujarati ASR Notice (Experimental / Limited-Quality): OpenSLR Gujarati spoken CER ranged ~7.9%–97.4%, "
            "and Gujarati singing is unvalidated. Please review and refine transcripts in the Manual Lyrics Editor below."
        )

    pa1, pa2 = st.columns(2)
    with pa1:
        st.caption("Original Recording")
        if audio_path and Path(audio_path).exists():
            st.audio(Path(audio_path).read_bytes())
    with pa2:
        st.caption("Isolated Vocal Stem (Phase 4 HDemucs, if separated)")
        vox_stem_info = rep.source_separation.stems.get("vocals")
        vox_stem_path = service.storage.get_stem_path(vox_stem_info.stored_filename) if vox_stem_info else None
        if vox_stem_path and vox_stem_path.exists():
            st.audio(vox_stem_path.read_bytes())
        else:
            st.info("Isolated vocal stem not yet generated for this track.")

    with st.form("phase6_transcribe_form"):
        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            src_choice = st.selectbox(
                "Audio Input Source",
                options=["auto", "isolated_vocal", "original_mix"],
                format_func=lambda x: {
                    "auto": "Auto (Prefer Isolated Vocal if ready)",
                    "isolated_vocal": "Isolated Vocal Stem",
                    "original_mix": "Original Full Mix",
                }[x],
            )
        with tc2:
            lang_choice = st.selectbox(
                "Song Language (Independent of UI)",
                options=["auto", "en", "hi", "gu", "pa", "mr", "bn", "ta", "te", "ur", "es", "fr"],
                format_func=lambda x: {
                    "auto": "Auto Detect Language",
                    "en": "English (en)",
                    "hi": "Hindi (hi • Devanagari)",
                    "gu": "Gujarati (gu)",
                    "pa": "Punjabi (pa)",
                    "mr": "Marathi (mr)",
                    "bn": "Bengali (bn)",
                    "ta": "Tamil (ta)",
                    "te": "Telugu (te)",
                    "ur": "Urdu (ur)",
                    "es": "Spanish (es)",
                    "fr": "French (fr)",
                }.get(x, x),
            )
        with tc3:
            model_choice = st.selectbox(
                "Transcription Model (CTranslate2 int8)",
                options=list(WHISPER_MODEL_MAP.keys()),
                index=2,
                format_func=lambda x: {
                    "tiny": "tiny (~72 MiB • Fastest EN)",
                    "base": "base (~139 MiB • Lightweight)",
                    "small": "small (~461 MiB • Multilingual EN/HI)",
                    "gujarati-ct2": "gujarati-ct2 (~241 MiB • Native Gujarati Script)",
                }[x],
            )
        with tc4:
            auto_sep_chk = st.checkbox(
                "Separate Vocals First if Missing",
                value=False,
                help="Runs Phase 4 HDemucs (~319 MiB) ONLY if a vocal stem does not already exist.",
            )
            run_trans_chk = st.checkbox("Auto-translate after ASR", value=False)
            trans_tgt_on_run = st.selectbox("Target Language", options=["en", "hi", "gu"], index=0)

        submitted_tr = st.form_submit_button(t("phase6.run_transcribe", lang), type="primary")
        if submitted_tr:
            if not audio_path or not Path(audio_path).exists():
                st.error("Audio file unavailable in this session.")
            else:
                with st.spinner("Running local Faster-Whisper transcription & language detection (this may take 10–40s on CPU)..."):
                    opts = AnalysisOptions(
                        execution_profile=rep.execution_profile,
                        enable_lyrics=True,
                        whisper_model=model_choice,
                        lyrics_source_mode=src_choice,
                        lyrics_language=lang_choice,
                        auto_separate_if_missing=auto_sep_chk,
                        enable_translation=run_trans_chk,
                        translation_target_language=trans_tgt_on_run,
                        enable_lyrical_sentiment=True,
                        enable_lyrical_themes=True,
                    )
                    updated_rep = service.run_lyrics_on_existing(rep, Path(audio_path), options=opts)
                    st.session_state["reports"][active_song_id] = updated_rep
                    st.rerun()

    if lyr.unable_to_determine_reason:
        st.warning(f"Transcription Status ({lyr.display_status}): {lyr.unable_to_determine_reason}")

    if lyr.active_segments:
        with st.expander("Timestamped Lyrics & Segment Quality Telemetry", expanded=True):
            seg_rows = [
                {
                    "ID": s.segment_id,
                    "Start (s)": s.start_sec,
                    "End (s)": s.end_sec,
                    "Lang": s.language,
                    "Lyrics": s.text,
                    "logprob (raw)": s.avg_logprob,
                    "no_speech": s.no_speech_prob,
                    "Chorus Repeat": s.is_repeated_chorus,
                    "Uncertain": s.is_uncertain,
                    "Edited": s.is_user_edited,
                }
                for s in lyr.active_segments
            ]
            st.dataframe(pd.DataFrame(seg_rows), use_container_width=True, hide_index=True)
            st.caption(
                f"Model: {lyr.model_name} ({lyr.model_version}) • Source: {lyr.source_used} • "
                f"Rejected Hallucinations: {lyr.rejected_hallucination_count} • "
                f"Inference: {lyr.inference_time_sec:.2f}s"
            )
            if lyr.rejected_hallucination_count > 0:
                hal_rows = [
                    {"ID": s.segment_id, "Window": f"{s.start_sec}-{s.end_sec}s", "Text": s.text[:70], "Reason": s.hallucination_reason}
                    for s in lyr.machine_segments
                    if s.hallucination_flag
                ]
                st.caption("Filtered Hallucination Candidates (excluded from active transcript):")
                st.dataframe(pd.DataFrame(hal_rows), use_container_width=True, hide_index=True)

    # 3. Manual Lyrics Editor & Provenance
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase6.editor_title", lang)}</div>', unsafe_allow_html=True)

    if lyr.stale_downstream:
        st.warning("Active lyrics were modified after the last translation or sentiment run. Re-run Translation or Lyrical NLP below to refresh downstream outputs.")

    if lyr.active_segments:
        edit_df = pd.DataFrame(
            [
                {
                    "segment_id": s.segment_id,
                    "start_sec": float(s.start_sec),
                    "end_sec": float(s.end_sec),
                    "language": s.language,
                    "text": s.text,
                    "is_uncertain": bool(s.is_uncertain),
                }
                for s in lyr.active_segments
            ]
        )
        edited_df = st.data_editor(
            edit_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"lyrics_editor_{active_song_id}",
            column_config={
                "segment_id": st.column_config.NumberColumn("ID", disabled=True),
                "start_sec": st.column_config.NumberColumn("Start (s)", min_value=0.0, max_value=float(rep.metadata.duration_sec), step=0.1),
                "end_sec": st.column_config.NumberColumn("End (s)", min_value=0.0, max_value=float(rep.metadata.duration_sec), step=0.1),
                "language": st.column_config.TextColumn("Lang ISO"),
                "text": st.column_config.TextColumn("Lyric Line (UTF-8)"),
                "is_uncertain": st.column_config.CheckboxColumn("Uncertain?"),
            },
        )
        b_save, b_restore = st.columns(2)
        with b_save:
            if st.button(t("phase6.save_edits", lang), key=f"save_edits_{active_song_id}"):
                new_segs = []
                for idx, row in enumerate(edited_df.to_dict(orient="records"), start=1):
                    txt_val = str(row.get("text") or "").strip()
                    if not txt_val:
                        continue
                    new_segs.append(
                        TranscriptSegment(
                            segment_id=idx,
                            start_sec=float(row.get("start_sec") or 0.0),
                            end_sec=float(row.get("end_sec") or 0.0),
                            language=str(row.get("language") or "unknown").strip(),
                            text=txt_val,
                            is_uncertain=bool(row.get("is_uncertain", False)),
                            is_user_edited=True,
                        )
                    )
                updated_lyr = apply_user_transcript_edits(lyr, new_segs)
                updated_trn = trn.model_copy(update={"is_stale": True}) if trn.status == ModuleStatus.COMPLETED else trn
                updated_snt = snt.model_copy(update={"is_stale": True}) if snt.status == ModuleStatus.COMPLETED else snt
                updated_thm = thm.model_copy(update={"is_stale": True}) if thm.status == ModuleStatus.COMPLETED else thm
                st.session_state["reports"][active_song_id] = rep.model_copy(
                    update={
                        "lyrics_transcription": updated_lyr,
                        "lyrics_translation": updated_trn,
                        "lyrical_sentiment": updated_snt,
                        "lyrical_themes": updated_thm,
                    }
                )
                st.success("Saved user-corrected lyrics (original machine transcript preserved separately).")
                st.rerun()
        with b_restore:
            if lyr.has_user_edits and lyr.machine_segments and st.button(t("phase6.restore_machine", lang), key=f"restore_mach_{active_song_id}"):
                restored_lyr = restore_machine_transcript(lyr)
                st.session_state["reports"][active_song_id] = rep.model_copy(update={"lyrics_transcription": restored_lyr})
                st.rerun()

        if lyr.has_user_edits and lyr.machine_full_text:
            with st.expander("Original Machine Transcription (Preserved Read-Only)"):
                st.code(lyr.machine_full_text, language="text")

    with st.expander("Enter / Replace with Manual Lyrics Directly (No Audio Transcription Required)"):
        man_lang = st.selectbox("Manual Lyrics Language", options=["en", "hi", "gu", "other"], key="man_lyr_lang")
        man_txt = st.text_area("Paste or type lyrics line by line (Devanagari / Gujarati / English supported)", height=130, key="man_lyr_box")
        if st.button("Load Manual Lyrics into Session", key="load_man_lyr_btn"):
            if man_txt.strip():
                man_lyr = create_manual_transcript(man_txt, duration_sec=rep.metadata.duration_sec, language=man_lang)
                new_rep = rep.model_copy(update={"lyrics_transcription": man_lyr})
                new_rep = service.run_lyrical_nlp_on_existing(new_rep, run_sentiment=True, run_themes=True)
                st.session_state["reports"][active_song_id] = new_rep
                st.rerun()

    # 4. Translation Studio (Independent Target Language)
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase6.translation_title", lang)}</div>', unsafe_allow_html=True)

    tr_c1, tr_c2, tr_c3 = st.columns([1.2, 1.2, 1.0])
    with tr_c1:
        tr_tgt = st.selectbox(
            "Translation Target Language (Independent)",
            options=["en", "hi", "gu"],
            index=["en", "hi", "gu"].index(trn.target_language) if trn.target_language in {"en", "hi", "gu"} else 0,
            format_func=lambda x: {"en": "English (en)", "hi": "Hindi (hi • देवनागरी)", "gu": "Gujarati (gu • ગુજરાતી)"}[x],
            key=f"tr_tgt_{active_song_id}",
        )
    with tr_c2:
        tr_src_ovr = st.selectbox(
            "Source Language Override",
            options=["auto", "en", "hi", "gu"],
            key=f"tr_src_{active_song_id}",
        )
    with tr_c3:
        st.write("")
        if st.button(t("phase6.run_translate", lang), type="primary", disabled=not bool(lyr.active_segments), key=f"btn_tr_{active_song_id}"):
            with st.spinner("Running direct local CTranslate2 NLLB-200 translation..."):
                new_rep = service.run_translation_on_existing(
                    rep,
                    target_language=tr_tgt,
                    source_language_override=tr_src_ovr,
                    unload_after=(rep.execution_profile == "cloud_lightweight"),
                )
                st.session_state["reports"][active_song_id] = new_rep
                st.rerun()

    if trn.unable_to_determine_reason:
        st.info(trn.unable_to_determine_reason)
    if trn.segments:
        comp_rows = [
            {
                "Time": f"{s.start_sec:.1f}–{s.end_sec:.1f}s",
                "Source Lang": s.source_language,
                f"Original ({s.source_language})": s.source_text,
                f"Translated ({s.target_language})": s.translated_text,
                "Pivot Used": "No (Direct)" if not s.used_pivot else "Yes (via EN)",
            }
            for s in trn.segments
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
        st.caption(f"Model: {trn.model_name} • Latency: {trn.inference_time_sec:.2f}s • {trn.limitations[0]}")

    # 5. Lyrical Sentiment, Themes & Acoustic vs Lyrical Comparison
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase6.sentiment_title", lang)}</div>', unsafe_allow_html=True)

    if st.button(t("phase6.run_nlp", lang), disabled=not bool(lyr.active_segments), key=f"btn_nlp_{active_song_id}"):
        with st.spinner("Running Language ID, XLM-RoBERTa sentiment, and heuristic theme analysis..."):
            new_rep = service.run_lyrical_nlp_on_existing(
                rep,
                run_sentiment=True,
                run_themes=True,
                unload_after=(rep.execution_profile == "cloud_lightweight"),
            )
            st.session_state["reports"][active_song_id] = new_rep
            st.rerun()

    sc1, sc2 = st.columns([1.2, 1.0])
    with sc1:
        st.plotly_chart(plot_lyrical_sentiment(snt), use_container_width=True)
        if snt.polarity_scores:
            st.caption(f"Overall Polarity: **{snt.overall_label}** • Scores ({snt.score_type}): {snt.polarity_scores} • Model: {snt.model_name}")
    with sc2:
        if thm.themes:
            st.markdown("**Matched Lyrical Themes (Uncalibrated Heuristic Lexicon)**")
            thm_df = pd.DataFrame(
                [
                    {
                        "Theme": item.theme,
                        "Heuristic Score": item.heuristic_score,
                        "Keywords": ", ".join(item.matched_keywords),
                        "Segments": ", ".join(str(x) for x in item.segment_ids),
                    }
                    for item in thm.themes
                ]
            )
            st.dataframe(thm_df, use_container_width=True, hide_index=True)
        else:
            st.info(thm.unable_to_determine_reason or "Run Lyrical NLP on active lyrics to inspect matched themes.")

    # Consolidated Multi-Modal Summary Card (escaped safe HTML!)
    raag_lbl = rep.raag_intelligence.primary_candidate.name_en if rep.raag_intelligence.primary_candidate else rep.raag_intelligence.display_status
    mood_lbl = ", ".join(rep.mood.top_moods[:3]) if rep.mood.top_moods else rep.mood.display_status
    thm_lbl = ", ".join(x.theme for x in thm.themes[:4]) if thm.themes else "None matched"
    explanation = html.escape(_explain_acoustic_vs_lyrical(rep))
    st.markdown(
        f"""
        <div class="apd-card">
          <h4>Consolidated Multi-Modal Interpretation (Kept Strictly Separate)</h4>
          <p>
            <b>Phase 3 Acoustic Mood:</b> {html.escape(mood_lbl)} &nbsp;|&nbsp;
            <b>Phase 4 Vocal Median F0:</b> {html.escape(str(rep.vocal_intelligence.f0_median_hz or "—"))} Hz &nbsp;|&nbsp;
            <b>Phase 5 Raag Candidate:</b> {html.escape(raag_lbl)}<br/>
            <b>Phase 6 Detected Languages:</b> {html.escape(lid.display_status)} &nbsp;|&nbsp;
            <b>Phase 6 Lyrical Sentiment:</b> {html.escape(snt.overall_label)} &nbsp;|&nbsp;
            <b>Phase 6 Themes (Heuristic):</b> {html.escape(thm_lbl)}
          </p>
          <p style="color:#94A3B8;font-size:0.9rem;">{explanation}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 6. Language Timeline
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase6.timeline_title", lang)}</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_language_timeline(lid), use_container_width=True)
    if lid.code_switching_candidates:
        st.caption("Heuristic Code-Switching / Multi-Language Candidates (word-level boundaries unvalidated):")
        st.dataframe(pd.DataFrame(lid.code_switching_candidates), use_container_width=True, hide_index=True)

    # 7. Subtitles & Text Exports
    st.markdown("---")
    st.markdown(f'<div class="apd-section-title">{t("phase6.exports_title", lang)}</div>', unsafe_allow_html=True)
    if lyr.active_segments:
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in rep.metadata.title) or rep.metadata.song_id
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            st.download_button("Plain Text (.txt)", service.export_lyrics_txt(rep, timestamped=False).encode("utf-8"), file_name=f"{safe_stem}_lyrics.txt", mime="text/plain", use_container_width=True)
        with e2:
            st.download_button("Timestamped (.txt)", service.export_lyrics_txt(rep, timestamped=True).encode("utf-8"), file_name=f"{safe_stem}_timestamped.txt", mime="text/plain", use_container_width=True)
        with e3:
            st.download_button("SubRip (.srt)", service.export_lyrics_srt(rep).encode("utf-8"), file_name=f"{safe_stem}.srt", mime="text/plain", use_container_width=True)
        with e4:
            st.download_button("WebVTT (.vtt)", service.export_lyrics_vtt(rep).encode("utf-8"), file_name=f"{safe_stem}.vtt", mime="text/vtt", use_container_width=True)
        with e5:
            st.download_button("Synced Lyrics (.lrc)", service.export_lyrics_lrc(rep).encode("utf-8"), file_name=f"{safe_stem}.lrc", mime="text/plain", use_container_width=True)
        j_col, c_col = st.columns(2)
        with j_col:
            st.download_button("JSON Report (.json)", service.export_json(rep, include_arrays=False).encode("utf-8"), file_name=f"{safe_stem}_lyrics_analysis.json", mime="application/json", use_container_width=True)
        with c_col:
            st.download_button("CSV Summary (.csv)", service.export_csv(rep).encode("utf-8"), file_name=f"{safe_stem}_lyrics_summary.csv", mime="text/csv", use_container_width=True)
    else:
        st.info("Transcribe or enter lyrics above to enable `.txt`, `.srt`, `.vtt`, and `.lrc` exports.")
