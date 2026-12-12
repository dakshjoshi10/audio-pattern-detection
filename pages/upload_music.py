"""Audio upload, validation, playback, AI options, and pipeline execution screen."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from backend.services import AudioIntelligenceService
from core.audio_loader import AudioDecodingError, AudioValidationError
from core.config import EXECUTION_PROFILES, get_config
from core.i18n import t
from core.pipeline import AnalysisOptions
from ui.api_client import APIError, PlatformAPIClient
from ui.components import render_callout, render_page_hero


def render(lang: str, service: AudioIntelligenceService, api_client: Optional[PlatformAPIClient] = None) -> None:
    cfg = get_config()
    render_page_hero(
        t("upload.header", lang),
        t("upload.subheader", lang),
        badge_text="MP3 • WAV • FLAC • M4A • Phase 1–4",
    )

    render_callout(
        f"{t('upload.limits_title', lang)}: "
        + t(
            "upload.limits_body",
            lang,
            max_mb=cfg.max_upload_size_mb,
            max_sec=cfg.max_audio_duration_sec,
        )
    )

    uploaded_files = st.file_uploader(
        t("upload.drop_label", lang),
        type=list(cfg.supported_formats),
        accept_multiple_files=True,
    )

    custom_title = st.text_input(
        t("upload.title_input", lang),
        placeholder="Leave blank to use original filename",
        disabled=bool(uploaded_files and len(uploaded_files) > 1),
    )

    with st.expander(t("upload.ai_options_title", lang), expanded=True):
        default_prof = st.session_state.get("execution_profile", cfg.execution_profile)
        prof_keys = list(EXECUTION_PROFILES.keys())
        selected_profile = st.selectbox(
            "Execution Profile",
            options=prof_keys,
            index=prof_keys.index(default_prof) if default_prof in prof_keys else 0,
            format_func=lambda k: EXECUTION_PROFILES[k]["label"],
            key="upload_profile_select",
        )
        st.caption(EXECUTION_PROFILES[selected_profile]["description"])
        st.session_state["execution_profile"] = selected_profile

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            en_mood = st.checkbox("Mood AI", value=st.session_state.get("en_mood", True))
        with c2:
            en_genre = st.checkbox("Genre AI", value=st.session_state.get("en_genre", True))
        with c3:
            en_inst = st.checkbox("Instruments AI", value=st.session_state.get("en_inst", True))
        with c4:
            en_emb = st.checkbox("Embeddings", value=st.session_state.get("en_emb", True))
        with c5:
            en_rec = st.checkbox("Context Recs", value=st.session_state.get("en_rec", True))

        v1, v2, v3, v4, v5 = st.columns(5)
        default_sep = bool(EXECUTION_PROFILES[selected_profile].get("use_source_separation", False))
        default_lyr = bool(EXECUTION_PROFILES[selected_profile].get("use_lyrics_transcription", False))
        with v1:
            en_sep = st.checkbox(
                "Source Separation (HDemucs 4-Stem)",
                value=default_sep,
                help="Opt-in neural stem separation (~319 MiB model, ~2.1 GB peak RAM). Disabled by default in Lightweight Cloud Profile.",
            )
        with v2:
            en_voc = st.checkbox("Vocal Intelligence (pYIN & Vibrato)", value=st.session_state.get("en_voc", True))
        with v3:
            en_auto = st.checkbox("Pitch-Correction Evidence (Exp.)", value=st.session_state.get("en_auto", True))
        with v4:
            en_raag = st.checkbox("Raag Intelligence (Exp.)", value=st.session_state.get("en_raag", True))
        with v5:
            en_lyrics = st.checkbox(
                "Lyrics & Language AI",
                value=default_lyr,
                help="Local Faster-Whisper transcription & language detection (disabled by default in Lightweight Cloud Profile; can also run on-demand later).",
            )

        st.session_state["en_mood"] = en_mood
        st.session_state["en_genre"] = en_genre
        st.session_state["en_inst"] = en_inst
        st.session_state["en_emb"] = en_emb
        st.session_state["en_rec"] = en_rec
        st.session_state["en_voc"] = en_voc
        st.session_state["en_auto"] = en_auto
        st.session_state["en_raag"] = en_raag
        st.session_state["en_lyrics"] = en_lyrics

    rights_ok = st.checkbox(t("upload.rights_checkbox", lang), value=False)

    if uploaded_files and len(uploaded_files) == 1:
        st.markdown(f'<div class="apd-section-title">{t("upload.playback_header", lang)}</div>', unsafe_allow_html=True)
        st.audio(uploaded_files[0].getvalue())

    if st.button(t("upload.analyze_button", lang), type="primary", disabled=not uploaded_files):
        if not rights_ok:
            st.warning(t("upload.rights_required_warning", lang))
            return

        opts = AnalysisOptions(
            execution_profile=selected_profile,
            enable_mood=en_mood,
            enable_genre=en_genre,
            enable_instruments=en_inst,
            enable_embeddings=en_emb,
            enable_recommendations=en_rec,
            enable_source_separation=en_sep,
            enable_vocal_analysis=en_voc,
            enable_autotune_evidence=en_auto,
            enable_raag=en_raag,
            enable_lyrics=en_lyrics,
        )

        progress = st.progress(0, text="Initializing validation, DSP, and AI pipeline...")
        total = len(uploaded_files)

        if api_client is not None and st.session_state.get("auth_user"):
            for idx, up in enumerate(uploaded_files):
                title_to_use = custom_title.strip() if (total == 1 and custom_title.strip()) else ""
                try:
                    song = api_client.upload_song(
                        file_bytes=up.getvalue(),
                        filename=up.name,
                        title=title_to_use,
                        rights_confirmed=rights_ok,
                    )
                    job = api_client.submit_analysis(
                        song["song_id"],
                        {
                            "execution_profile": selected_profile,
                            "enable_mood": en_mood,
                            "enable_genre": en_genre,
                            "enable_instruments": en_inst,
                            "enable_embeddings": en_emb,
                            "enable_recommendations": en_rec,
                            "enable_source_separation": en_sep,
                            "enable_vocal_analysis": en_voc,
                            "enable_autotune": en_auto,
                            "enable_raag": en_raag,
                            "enable_lyrics": en_lyrics,
                        },
                    )
                    progress.progress(int(((idx + 1) / total) * 100), text=f"Queued '{song['title']}' in Celery")
                    dup_note = " (existing SHA-256 matched in your library)" if song.get("duplicate_in_library") else ""
                    st.success(f"Uploaded **{song['title']}**{dup_note} and queued Celery job `{job['job_id']}`.")
                except APIError as exc:
                    st.error(f"Upload/Queue failed for '{up.name}': {exc.message}")
            if st.button("Open Background Job Queue", key="go_jobs_after_upload"):
                st.session_state["current_page"] = "platform_jobs"
                st.rerun()
            return

        if len(uploaded_files) > cfg.max_batch_files:
            st.error(f"Batch limit exceeded: upload at most {cfg.max_batch_files} tracks per batch.")
            return

        existing_hashes = {r.metadata.sha256: r.metadata.title for r in st.session_state.get("reports", {}).values()}

        for idx, up in enumerate(uploaded_files):
            file_bytes = up.getvalue()
            import hashlib

            file_sha = hashlib.sha256(file_bytes).hexdigest()
            if file_sha in existing_hashes:
                st.info(f"Duplicate track detected in current session (`{existing_hashes[file_sha]}`); re-running requested options.")
            title_to_use = custom_title.strip() if (total == 1 and custom_title.strip()) else None
            progress.progress(
                int(((idx + 0.15) / total) * 100),
                text=f"Analyzing '{up.name}' ({EXECUTION_PROFILES[selected_profile]['label']})...",
            )

            def _cb(frac: float, msg: str) -> None:
                base = idx / total
                span = 1.0 / total
                progress.progress(min(99, int((base + frac * span) * 100)), text=f"[{up.name}] {msg}")

            try:
                report, stored_path = service.analyze_upload(
                    file_bytes=file_bytes,
                    filename=up.name,
                    title=title_to_use,
                    rights_confirmed=rights_ok,
                    options=opts,
                    progress_cb=_cb,
                )
            except AudioValidationError as exc:
                st.error(f"Validation failed for '{up.name}': {exc}")
                continue
            except AudioDecodingError as exc:
                st.error(f"Decoding failed for '{up.name}': {exc}")
                continue
            except Exception as exc:
                st.error(f"Unexpected analysis error for '{up.name}': {exc}")
                continue

            st.session_state["reports"][report.metadata.song_id] = report
            st.session_state["audio_paths"][report.metadata.song_id] = stored_path
            st.session_state["active_song_id"] = report.metadata.song_id

            st.success(
                t(
                    "upload.success_msg",
                    lang,
                    title=report.metadata.title,
                    duration=f"{report.metadata.duration_sec:.2f}",
                    sr=f"{report.metadata.sample_rate:,}",
                )
            )
            progress.progress(int(((idx + 1) / total) * 100), text=f"Completed '{up.name}'")

        if st.session_state.get("active_song_id"):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                if st.button("Open Full Audio Analysis", key="go_analysis_after_upload"):
                    st.session_state["current_page"] = "audio_analysis"
                    st.rerun()
            with col_b:
                if st.button("Open Mood & Genre AI", key="go_mood_after_upload"):
                    st.session_state["current_page"] = "mood_genre"
                    st.rerun()
            with col_c:
                if st.button("Open Vocal Intelligence", key="go_vocal_after_upload"):
                    st.session_state["current_page"] = "vocals"
                    st.rerun()
