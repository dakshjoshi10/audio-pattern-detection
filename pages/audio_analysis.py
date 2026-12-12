"""Detailed signal, rhythm, pitch, and quality analysis screen."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.i18n import t
from core.schemas import AnalysisReport
from ui.charts import (
    plot_band_distribution,
    plot_chroma,
    plot_fft_spectrum,
    plot_mfcc_heatmap,
    plot_pitch_contour,
    plot_rhythm_onsets,
    plot_spectral_timelines,
    plot_spectrogram,
    plot_stereo_balance,
    plot_waveform,
)
from ui.components import render_audio_player_bar, render_kpi_card, render_page_hero


def render(
    lang: str,
    reports: dict[str, AnalysisReport],
    audio_paths: dict[str, object],
    active_song_id: str | None,
) -> None:
    render_page_hero(
        t("analysis.header", lang),
        "Deterministic Phase 1 & 2 DSP measurements derived directly from decoded audio.",
        badge_text="Librosa • SciPy • PyLoudNorm • Plotly",
    )

    rep = reports.get(active_song_id) if active_song_id else None
    if not rep:
        st.info(t("app.no_track_selected", lang))
        return

    render_audio_player_bar(rep, audio_paths.get(rep.metadata.song_id))

    tabs = st.tabs(
        [
            t("analysis.tab_overview", lang),
            t("analysis.tab_waveform", lang),
            t("analysis.tab_spectral", lang),
            t("analysis.tab_timbre", lang),
            t("analysis.tab_rhythm", lang),
            t("analysis.tab_pitch", lang),
            t("analysis.tab_quality", lang),
        ]
    )

    m = rep.metadata
    s = rep.signal
    r = rep.rhythm
    p = rep.pitch
    q = rep.quality

    # Tab 1: Overview & Metadata
    with tabs[0]:
        meta_rows = [
            ("Song ID", m.song_id),
            ("Title", m.title),
            ("Original Filename", m.original_filename),
            ("Format / Codec", f"{m.format.upper()} / {m.codec or 'N/A'}"),
            ("Decoder", m.decoder_used),
            ("Duration", f"{m.duration_sec:.4f} s"),
            ("Sample Rate", f"{m.sample_rate:,} Hz"),
            ("Channels", str(m.channels)),
            ("Bit Depth", f"{m.bit_depth}-bit" if m.bit_depth else "Compressed / Not applicable"),
            ("File Size", f"{m.file_size_bytes:,} bytes ({m.file_size_bytes / (1024 * 1024):.3f} MB)"),
            ("SHA-256", m.sha256),
            ("Uploaded At (UTC)", m.uploaded_at),
        ]
        st.dataframe(pd.DataFrame(meta_rows, columns=["Property", "Value"]), use_container_width=True, hide_index=True)

    # Tab 2: Waveform & Energy
    with tabs[1]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("RMS Mean", f"{s.rms_mean:.5f}")
        with c2:
            render_kpi_card("RMS Peak", f"{s.rms_peak:.5f}")
        with c3:
            render_kpi_card("Spectral Centroid", f"{s.spectral_centroid_mean_hz:.1f} Hz", f"±{s.spectral_centroid_std_hz:.1f} Hz")
        with c4:
            render_kpi_card("Zero-Crossing Rate", f"{s.zcr_mean:.5f}", f"±{s.zcr_std:.5f}")

        st.plotly_chart(plot_waveform(s), use_container_width=True)
        st.plotly_chart(plot_spectral_timelines(s), use_container_width=True)

    # Tab 3: Spectrogram & FFT
    with tabs[2]:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Dominant Region", s.dominant_region_summary)
        with c2:
            render_kpi_card("Spectral Bandwidth", f"{s.spectral_bandwidth_mean_hz:.1f} Hz", f"±{s.spectral_bandwidth_std_hz:.1f} Hz")
        with c3:
            render_kpi_card("Spectral Rolloff (85%)", f"{s.spectral_rolloff_mean_hz:.1f} Hz", f"±{s.spectral_rolloff_std_hz:.1f} Hz")

        st.plotly_chart(plot_spectrogram(s), use_container_width=True)
        st.plotly_chart(plot_fft_spectrum(s), use_container_width=True)

        if s.dominant_frequencies:
            st.markdown('<div class="apd-section-title">Top Dominant Frequency Peaks (FFT)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(s.dominant_frequencies), use_container_width=True, hide_index=True)

    # Tab 4: MFCC & Chroma
    with tabs[3]:
        st.plotly_chart(plot_mfcc_heatmap(s), use_container_width=True)
        mfcc_df = pd.DataFrame(
            {
                "Coefficient": [f"MFCC {i + 1}" for i in range(len(s.mfcc_mean))],
                "Mean": s.mfcc_mean,
                "Std Dev": s.mfcc_std,
            }
        )
        st.dataframe(mfcc_df, use_container_width=True, hide_index=True)

        fig_heat, fig_bar = plot_chroma(s)
        c_left, c_right = st.columns([1.4, 1.0])
        with c_left:
            st.plotly_chart(fig_heat, use_container_width=True)
        with c_right:
            st.plotly_chart(fig_bar, use_container_width=True)

    # Tab 5: Tempo & Rhythm
    with tabs[4]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Estimated BPM", f"{r.bpm:.2f}" if r.bpm is not None else "Unable to determine")
        with c2:
            render_kpi_card("Tempo Stability", r.stability_label.replace("_", " ").title(), "Ambiguous" if r.is_ambiguous else "Consistent")
        with c3:
            render_kpi_card("Detected Beats", str(r.beat_count))
        with c4:
            render_kpi_card("Detected Onsets", str(len(r.onset_times_sec)), f"Mean strength: {r.onset_strength_mean:.3f}")

        st.plotly_chart(plot_rhythm_onsets(r), use_container_width=True)
        if r.tempo_candidates:
            st.markdown('<div class="apd-section-title">Tempogram Candidate Tempos</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(r.tempo_candidates), use_container_width=True, hide_index=True)
        for lim in r.limitations:
            st.caption(f"Note: {lim}")

    # Tab 6: Pitch & Harmony
    with tabs[5]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Estimated Key", p.estimated_key, "Ambiguous" if p.key_ambiguity else "Clear chroma fit")
        with c2:
            render_kpi_card("Median F0 (pYIN)", f"{p.f0_median_hz:.1f} Hz" if p.f0_median_hz else "N/A")
        with c3:
            rng_txt = f"{p.f0_min_hz:.1f} – {p.f0_max_hz:.1f} Hz" if p.f0_min_hz and p.f0_max_hz else "N/A"
            semi_txt = f"{p.pitch_range_semitones:.1f} semitones" if p.pitch_range_semitones is not None else ""
            render_kpi_card("Pitch Range (5–95%)", rng_txt, semi_txt)
        with c4:
            render_kpi_card("Voiced Frame Ratio", f"{p.voiced_ratio * 100:.1f}%", p.f0_method)

        st.plotly_chart(plot_pitch_contour(p), use_container_width=True)
        if p.key_candidates:
            st.markdown('<div class="apd-section-title">Top Key Candidates (Krumhansl-Schmuckler)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(p.key_candidates), use_container_width=True, hide_index=True)
        for lim in p.limitations:
            st.caption(f"Note: {lim}")

    # Tab 7: Audio Quality
    with tabs[6]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Peak / RMS (dBFS)", f"{q.peak_dbfs:.2f} / {q.rms_dbfs:.2f}", f"Crest: {q.crest_factor_db:.2f} dB")
        with c2:
            lufs_txt = f"{q.lufs_integrated:.2f} LUFS" if q.lufs_supported and q.lufs_integrated is not None else "Unsupported"
            render_kpi_card("Integrated Loudness", lufs_txt, q.lufs_standard)
        with c3:
            clip_txt = f"Yes ({q.clipped_percentage:.3f}%)" if q.clipping_detected else "No clipping"
            render_kpi_card("Clipping Detection", clip_txt, f"{q.clipped_sample_count:,} frames >= {q.clipping_threshold}")
        with c4:
            sil_txt = f"{q.silence_ratio * 100:.1f}% silent" if q.silence_detected else "Minimal silence"
            render_kpi_card("Dynamic Range / Silence", f"{q.dynamic_range_db:.2f} dB", sil_txt)

        col_q1, col_q2 = st.columns(2)
        with col_q1:
            st.plotly_chart(plot_band_distribution(q), use_container_width=True)
        with col_q2:
            st.plotly_chart(plot_stereo_balance(q), use_container_width=True)

        st.markdown(
            f"""
            <div class="apd-card">
                <div class="apd-kpi-label">Technical Quality Index (Signal Integrity Only)</div>
                <div class="apd-kpi-value">{q.technical_quality_index:.1f} / 100</div>
                <p style="color:#CBD5E1;font-size:0.86rem;margin-top:0.45rem;">{q.technical_quality_explanation}</p>
                <p style="color:#94A3B8;font-size:0.80rem;margin:0;"><strong>Definition:</strong> {q.score_formula_description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if q.silent_segments:
            st.markdown('<div class="apd-section-title">Detected Silent Segments (<= -50 dBFS, >= 0.25s)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([seg.model_dump() for seg in q.silent_segments]), use_container_width=True, hide_index=True)

        for lim in q.limitations:
            st.caption(f"Note: {lim}")
