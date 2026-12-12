"""Phase 4 Vocal Intelligence, Source Separation Studio & Pitch-Correction Evidence screen."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from backend.services import AudioIntelligenceService
from core.i18n import t
from core.pipeline import AnalysisOptions
from core.schemas import AnalysisReport, ModuleStatus
from ui.charts import (
    plot_stem_waveform,
    plot_vocal_energy_and_voicing,
    plot_vocal_pitch_and_notes,
)
from ui.components import (
    render_audio_player_bar,
    render_callout,
    render_kpi_card,
    render_model_header_card,
    render_page_hero,
    render_status_badge,
)
from ui.theme import ACCENT_AMBER, ACCENT_PURPLE, ACCENT_TEAL


def render(
    lang: str,
    service: AudioIntelligenceService,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, Path],
    active_song_id: str | None,
) -> None:
    render_page_hero(
        t("phase4.header", lang),
        t("phase4.sub", lang),
        badge_text="Phase 4 • HDemucs Separation & Vocal Intelligence",
    )

    rep = reports.get(active_song_id) if active_song_id else None
    if not rep:
        st.info(t("app.no_track_selected", lang))
        return

    orig_path = audio_paths.get(rep.metadata.song_id)
    render_audio_player_bar(rep, orig_path)

    # On-demand Phase 4 runner (avoids re-running Phase 1-3!)
    with st.expander(t("phase4.run_on_existing", lang), expanded=(rep.source_separation.status != ModuleStatus.COMPLETED)):
        c_opt1, c_opt2, c_opt3 = st.columns(3)
        with c_opt1:
            run_sep = st.checkbox("Enable Neural Source Separation (HDemucs)", value=True, key="voc_page_run_sep")
        with c_opt2:
            sep_dev = st.selectbox("Compute Device", options=["cpu", "auto"], index=0, key="voc_page_dev")
        with c_opt3:
            unload_after = st.checkbox("Unload Separation Model After Run (Save RAM)", value=True, key="voc_page_unload")

        if st.button(t("phase4.run_on_existing", lang), type="primary", disabled=(orig_path is None or not orig_path.exists())):
            prog = st.progress(0, text="Preparing source separation & vocal analysis...")

            def _cb(frac: float, msg: str) -> None:
                prog.progress(min(99, max(5, int(frac * 100))), text=msg)

            opts = AnalysisOptions(
                execution_profile=rep.execution_profile,
                enable_source_separation=run_sep,
                enable_vocal_analysis=True,
                enable_autotune_evidence=True,
                separation_device=sep_dev,
                unload_separation_after=unload_after,
            )
            updated = service.run_vocal_on_existing(
                report=rep,
                audio_path=orig_path,
                options=opts,
                progress_cb=_cb,
            )
            st.session_state["reports"][rep.metadata.song_id] = updated
            prog.progress(100, text="Completed Phase 4 Vocal Intelligence.")
            st.rerun()

    sep = rep.source_separation
    voc = rep.vocal_intelligence
    auto = rep.autotune

    # --- Section 1: Vocal Overview ---
    st.markdown(f'<div class="apd-section-title">{t("phase4.overview_title", lang)}</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Vocal Activity", f"{voc.vocal_activity_ratio * 100:.1f}%", voc.input_source.replace("_", " "))
    with c2:
        render_kpi_card("Median Pitch", f"{voc.f0_median_hz:.1f} Hz" if voc.f0_median_hz else "N/A", voc.pitch_method)
    with c3:
        rng_val = voc.estimated_note_range if voc.estimated_note_range != "Unable to determine" else "N/A"
        rng_sub = f"{voc.vocal_range_semitones:.1f} st ({voc.vocal_range_octaves:.2f} oct)" if voc.vocal_range_semitones else ""
        render_kpi_card("Vocal Range", rng_val, rng_sub)
    with c4:
        render_kpi_card("Voiced Duration", f"{voc.voiced_duration_sec:.2f} s", f"Unvoiced: {voc.unvoiced_duration_sec:.2f} s")
    with c5:
        v_a = f"V/A: {voc.vocal_to_accompaniment_db:+.1f} dB" if voc.vocal_to_accompaniment_db is not None else "No isolated accomp"
        render_kpi_card("Vocal Energy", f"{voc.vocal_rms_dbfs:.1f} dBFS", v_a)
    with c6:
        render_kpi_card("Analysis Status", voc.display_status, f"{voc.inference_time_sec:.2f}s")

    render_callout(
        f"{voc.backing_vocal_harmony_status} Pitch range never classifies singer voice type, identity, gender, age, or health."
    )

    if voc.unable_to_determine_reason:
        st.warning(f"{t('status.unable_to_determine', lang)}: {voc.unable_to_determine_reason}")

    st.markdown("---")

    # --- Section 2: Source Separation Studio ---
    st.markdown(f'<div class="apd-section-title">{t("phase4.studio_title", lang)}</div>', unsafe_allow_html=True)
    render_model_header_card(
        "Neural 4-Stem Music Source Separation",
        sep.status,
        sep.display_status,
        sep.model_name,
        sep.model_version,
        "44.1 kHz Stereo Waveforms",
        f"License: {sep.model_license} • Device: {sep.device_used}"
        + (f" • Peak RSS: {sep.peak_rss_mb:.1f} MB" if sep.peak_rss_mb else ""),
        inference_time_sec=sep.inference_time_sec,
    )
    st.warning(t("phase4.artifact_warning", lang))

    if sep.status == ModuleStatus.COMPLETED and sep.stems:
        stem_order = [
            ("vocals", "Vocals Stem", ACCENT_PURPLE),
            ("drums", "Drums Stem", ACCENT_AMBER),
            ("bass", "Bass Stem", ACCENT_TEAL),
            ("other", "Other Instruments Stem", "#60A5FA"),
            ("instrumental", "Combined Instrumental (Drums + Bass + Other)", "#94A3B8"),
        ]
        # Original audio + 5 stems in clean 2-column grid
        cols = st.columns(2)
        with cols[0]:
            st.markdown("**Original Full Mix**")
            if orig_path and orig_path.exists():
                st.audio(orig_path.read_bytes(), format=rep.metadata.mime_type)
            st.caption(f"Original: {rep.metadata.sample_rate:,} Hz • {rep.metadata.duration_sec:.2f}s")

        col_idx = 1
        safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in rep.metadata.title) or rep.metadata.song_id
        for key, label, color in stem_order:
            stem_info = sep.stems.get(key)
            if not stem_info:
                continue
            stem_path = service.storage.get_stem_path(stem_info.stored_filename)
            with cols[col_idx % 2]:
                st.markdown(f"**{label}** (`{stem_info.rms_dbfs:.1f} dBFS`)")
                if stem_path and stem_path.exists():
                    wav_bytes = stem_path.read_bytes()
                    st.audio(wav_bytes, format="audio/wav")
                    st.download_button(
                        f"Download {stem_info.stem_name.title()} WAV",
                        data=wav_bytes,
                        file_name=f"{safe_title}_{stem_info.stem_name}.wav",
                        mime="audio/wav",
                        key=f"dl_stem_{rep.metadata.song_id}_{key}",
                    )
                st.plotly_chart(plot_stem_waveform(stem_info, color=color), use_container_width=True)
            col_idx += 1
    elif sep.unable_to_determine_reason:
        st.info(sep.unable_to_determine_reason)

    st.markdown("---")

    # --- Section 3: Pitch & Vibrato Intelligence ---
    st.markdown(f'<div class="apd-section-title">{t("phase4.pitch_title", lang)}</div>', unsafe_allow_html=True)
    if voc.f0_times_sec:
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            st.plotly_chart(plot_vocal_pitch_and_notes(voc), use_container_width=True)
        with c_p2:
            st.plotly_chart(plot_vocal_energy_and_voicing(voc), use_container_width=True)

        m_cols = st.columns(4)
        with m_cols[0]:
            render_kpi_card("Pitch Stability (Diff Std)", f"{voc.pitch_stability_cents_std:.1f} cents" if voc.pitch_stability_cents_std is not None else "N/A")
        with m_cols[1]:
            render_kpi_card("Pitch Transition Rate", f"{voc.pitch_transition_rate_hz:.2f} /s" if voc.pitch_transition_rate_hz is not None else "N/A")
        with m_cols[2]:
            vib_txt = f"{voc.vibrato_rate_hz:.2f} Hz / {voc.vibrato_extent_cents:.0f}c" if (voc.vibrato_rate_hz and voc.vibrato_extent_cents) else "Not measured"
            render_kpi_card("Vibrato (Rate / Extent)", vib_txt, "3.5–8.5 Hz band")
        with m_cols[3]:
            render_kpi_card("Vocal Clarity (Exp.)", f"{voc.vocal_clarity_index:.3f}" if voc.vocal_clarity_index is not None else "N/A", "Mean voicing prob")

        if voc.segments:
            st.markdown("**Segment-Level Vocal Analysis (5s Windows)**")
            st.dataframe(pd.DataFrame([s.model_dump() for s in voc.segments]), use_container_width=True, hide_index=True)

        with st.expander("Measured Features vs. Experimental Interpretations & Limitations"):
            st.markdown("**Measured Features:**")
            st.json(voc.measured_features_summary)
            st.markdown("**Experimental Interpretations:**")
            for exp in voc.experimental_interpretations:
                st.markdown(f"- {exp}")
            st.markdown("**Limitations:**")
            for lim in voc.limitations:
                st.markdown(f"- {lim}")

    st.markdown("---")

    # --- Section 4: Pitch-Correction Evidence ---
    st.markdown(f'<div class="apd-section-title">{t("phase4.autotune_title", lang)}</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="apd-card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <strong style="font-size:1.05rem;color:#F8FAFC;">Evidence Category: {auto.evidence_category}</strong>
                    <div style="font-size:0.80rem;color:#94A3B8;margin-top:0.2rem;">
                        Method: {auto.method_version} &nbsp;|&nbsp; Score Type: {auto.score_type}
                        {f" &nbsp;|&nbsp; Experimental Score: {auto.experimental_heuristic_score:.3f}" if auto.experimental_heuristic_score is not None else ""}
                    </div>
                </div>
                {render_status_badge(auto.status, auto.display_status)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if auto.unable_to_determine_reason:
        st.info(f"{t('status.unable_to_determine', lang)}: {auto.unable_to_determine_reason}")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        if auto.supporting_measurements:
            st.markdown("**Multi-Indicator Measurements**")
            st.dataframe(
                pd.DataFrame([{"Indicator": k, "Value": str(v)} for k, v in auto.supporting_measurements.items()]),
                use_container_width=True,
                hide_index=True,
            )
        if auto.data_quality_indicators:
            st.markdown("**Data Quality Indicators**")
            st.json(auto.data_quality_indicators)
    with col_a2:
        if auto.segments:
            st.markdown("**Timestamped Segment Indicators**")
            st.dataframe(pd.DataFrame(auto.segments), use_container_width=True, hide_index=True)

    with st.expander("Alternative Explanations, Reasons for Uncertainty & Limitations", expanded=True):
        st.markdown("**Alternative Explanations:**")
        for alt in auto.alternative_explanations:
            st.markdown(f"- {alt}")
        if auto.reasons_for_uncertainty:
            st.markdown("**Reasons for Uncertainty:**")
            for rsn in auto.reasons_for_uncertainty:
                st.markdown(f"- {rsn}")
        st.markdown("**Limitations (No Plugin Attribution / Non-Forensic):**")
        for lim in auto.limitations:
            st.markdown(f"- {lim}")
