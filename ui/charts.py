"""Interactive Plotly visualizations for Phase 1-3 signal, quality, AI, and similarity."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from core.schemas import (
    InstrumentAnalysisResult,
    LanguageDetectionResult,
    LyricalSentimentResult,
    MoodAnalysisResult,
    PitchAnalysisResult,
    QualityAnalysisResult,
    RaagIntelligenceResult,
    RhythmAnalysisResult,
    SignalAnalysisResult,
    StemInfo,
    SwaraAnalysisResult,
    VocalIntelligenceResult,
)
from ui.theme import (
    ACCENT_AMBER,
    ACCENT_PURPLE,
    ACCENT_ROSE,
    ACCENT_TEAL,
    apply_plotly_theme,
)


def plot_waveform(signal: SignalAnalysisResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=signal.waveform_times_sec,
            y=signal.waveform_amplitude,
            mode="lines",
            name="Waveform",
            line=dict(color=ACCENT_TEAL, width=1.1),
        )
    )
    if signal.waveform_rms_envelope:
        fig.add_trace(
            go.Scatter(
                x=signal.waveform_envelope_times_sec,
                y=signal.waveform_rms_envelope,
                mode="lines",
                name="RMS Envelope",
                line=dict(color=ACCENT_PURPLE, width=1.8),
            )
        )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Normalized Amplitude", range=[-1.08, 1.08])
    return apply_plotly_theme(fig, "Waveform & RMS Amplitude Envelope", height=340)


def plot_spectrogram(signal: SignalAnalysisResult) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            x=signal.spectrogram_times_sec,
            y=signal.spectrogram_freqs_hz,
            z=signal.spectrogram_db,
            colorscale=[
                [0.0, "#0B1020"],
                [0.35, "#312E81"],
                [0.65, "#7C5CFF"],
                [0.85, "#14B8A6"],
                [1.0, "#FDE68A"],
            ],
            colorbar=dict(title="dB", thickness=12),
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Frequency (Hz)")
    fig.update_layout(hovermode="closest")
    return apply_plotly_theme(fig, "STFT Spectrogram (dB)", height=360)


def plot_fft_spectrum(signal: SignalAnalysisResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=signal.fft_freqs_hz,
            y=signal.fft_magnitude_db,
            mode="lines",
            name="Spectrum (dB)",
            fill="tozeroy",
            fillcolor="rgba(124, 92, 255, 0.18)",
            line=dict(color=ACCENT_PURPLE, width=1.6),
        )
    )
    if signal.dominant_frequencies:
        peak_x = [p["frequency_hz"] for p in signal.dominant_frequencies[:5]]
        peak_y = [p["relative_db"] for p in signal.dominant_frequencies[:5]]
        peak_txt = [f"{p['frequency_hz']:.1f} Hz" for p in signal.dominant_frequencies[:5]]
        fig.add_trace(
            go.Scatter(
                x=peak_x,
                y=peak_y,
                mode="markers+text",
                text=peak_txt,
                textposition="top center",
                name="Dominant Peaks",
                marker=dict(color=ACCENT_TEAL, size=8),
            )
        )
    fig.update_xaxes(title_text="Frequency (Hz)", type="log")
    fig.update_yaxes(title_text="Relative Magnitude (dB)")
    return apply_plotly_theme(fig, "Frequency Spectrum (FFT / Welch PSD)", height=350)


def plot_spectral_timelines(signal: SignalAnalysisResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=signal.rms_times_sec,
            y=signal.spectral_centroid_timeline_hz,
            mode="lines",
            name="Spectral Centroid (Hz)",
            line=dict(color=ACCENT_TEAL, width=1.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=signal.rms_times_sec,
            y=[z * 10000.0 for z in signal.zcr_timeline],
            mode="lines",
            name="ZCR (×10,000)",
            line=dict(color=ACCENT_AMBER, width=1.4, dash="dot"),
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Hz / Scaled ZCR")
    return apply_plotly_theme(fig, "Spectral Centroid & Zero-Crossing Rate Timeline", height=310)


def plot_mfcc_heatmap(signal: SignalAnalysisResult) -> go.Figure:
    y_labels = [f"MFCC {i + 1}" for i in range(len(signal.mfcc_matrix))]
    fig = go.Figure(
        data=go.Heatmap(
            x=signal.mfcc_times_sec,
            y=y_labels,
            z=signal.mfcc_matrix,
            colorscale="Tealrose",
            colorbar=dict(title="Coeff", thickness=12),
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="MFCC Coefficient")
    fig.update_layout(hovermode="closest")
    return apply_plotly_theme(fig, "MFCC Timbral Feature Map", height=330)


def plot_chroma(signal: SignalAnalysisResult) -> tuple[go.Figure, go.Figure]:
    fig_heat = go.Figure(
        data=go.Heatmap(
            x=signal.chroma_times_sec,
            y=signal.chroma_labels,
            z=signal.chroma_matrix,
            colorscale="Purp",
            colorbar=dict(title="Energy", thickness=12),
        )
    )
    fig_heat.update_xaxes(title_text="Time (s)")
    fig_heat.update_yaxes(title_text="Pitch Class")
    fig_heat.update_layout(hovermode="closest")
    apply_plotly_theme(fig_heat, "Chromagram (Pitch-Class Energy Over Time)", height=320)

    fig_bar = go.Figure(
        data=go.Bar(
            x=signal.chroma_labels,
            y=signal.chroma_mean,
            marker_color=ACCENT_TEAL,
        )
    )
    fig_bar.update_xaxes(title_text="Pitch Class")
    fig_bar.update_yaxes(title_text="Mean Normalized Energy")
    apply_plotly_theme(fig_bar, "Average Pitch-Class Profile", height=290)
    return fig_heat, fig_bar


def plot_rhythm_onsets(rhythm: RhythmAnalysisResult) -> go.Figure:
    fig = go.Figure()
    if rhythm.onset_strength_envelope:
        fig.add_trace(
            go.Scatter(
                x=rhythm.onset_envelope_times_sec,
                y=rhythm.onset_strength_envelope,
                mode="lines",
                name="Onset Strength",
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.16)",
                line=dict(color=ACCENT_TEAL, width=1.6),
            )
        )
        max_y = max(rhythm.onset_strength_envelope) if rhythm.onset_strength_envelope else 1.0
        if rhythm.beat_times_sec:
            bx, by = [], []
            for bt in rhythm.beat_times_sec[:120]:
                bx.extend([bt, bt, None])
                by.extend([0.0, max_y, None])
            fig.add_trace(
                go.Scatter(
                    x=bx,
                    y=by,
                    mode="lines",
                    name="Detected Beats",
                    line=dict(color=ACCENT_PURPLE, width=1.0, dash="dash"),
                )
            )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Onset Strength")
    return apply_plotly_theme(fig, "Onset Strength Envelope & Beat Markers", height=330)


def plot_pitch_contour(pitch: PitchAnalysisResult) -> go.Figure:
    fig = go.Figure()
    y_clean = [v if v is not None else np.nan for v in pitch.f0_hz]
    fig.add_trace(
        go.Scatter(
            x=pitch.f0_times_sec,
            y=y_clean,
            mode="lines+markers",
            name="F0 Pitch (Hz)",
            line=dict(color=ACCENT_PURPLE, width=1.8),
            marker=dict(size=3, color=ACCENT_TEAL),
            connectgaps=False,
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Fundamental Frequency F0 (Hz)")
    return apply_plotly_theme(fig, "Fundamental Frequency (F0) Contour via pYIN", height=330)


def plot_band_distribution(quality: QualityAnalysisResult) -> go.Figure:
    labels = ["Bass (20–250 Hz)", "Midrange (250–4000 Hz)", "Treble (>4000 Hz)"]
    values = [
        quality.band_energy_pct.get("bass", 0.0),
        quality.band_energy_pct.get("midrange", 0.0),
        quality.band_energy_pct.get("treble", 0.0),
    ]
    fig = go.Figure(
        data=go.Bar(
            x=labels,
            y=values,
            text=[f"{v:.1f}%" for v in values],
            textposition="auto",
            marker_color=[ACCENT_PURPLE, ACCENT_TEAL, ACCENT_AMBER],
        )
    )
    fig.update_xaxes(title_text="Frequency Band")
    fig.update_yaxes(title_text="Share of Total Spectral Power (%)", range=[0, 105])
    return apply_plotly_theme(fig, "Bass / Midrange / Treble Energy Distribution", height=300)


def plot_stereo_balance(quality: QualityAnalysisResult) -> go.Figure:
    if not quality.is_stereo or quality.left_rms_dbfs is None or quality.right_rms_dbfs is None:
        fig = go.Figure()
        fig.add_annotation(
            text="Mono signal — Stereo Left/Right comparison not applicable",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#94A3B8", size=13),
        )
        return apply_plotly_theme(fig, "Stereo Channel Balance", height=300)

    fig = go.Figure(
        data=go.Bar(
            x=["Left Channel", "Right Channel"],
            y=[quality.left_rms_dbfs, quality.right_rms_dbfs],
            text=[f"{quality.left_rms_dbfs:.2f} dBFS", f"{quality.right_rms_dbfs:.2f} dBFS"],
            textposition="auto",
            marker_color=[ACCENT_TEAL, ACCENT_ROSE if abs(quality.channel_balance_db or 0) > 4 else ACCENT_PURPLE],
        )
    )
    fig.update_yaxes(title_text="RMS Level (dBFS)")
    return apply_plotly_theme(fig, f"Stereo Channel RMS Balance ({quality.channel_balance_label})", height=300)


# --- Phase 3 Charts ---


def plot_horizontal_scores(
    scores: dict[str, float],
    title: str,
    x_label: str = "Model Score",
    bar_color: str = ACCENT_PURPLE,
    top_n: int = 12,
    height: int = 340,
) -> go.Figure:
    """Horizontal bar chart sorted descending for mood, genre, instrument, or recommendation scores."""
    if not scores:
        fig = go.Figure()
        fig.add_annotation(
            text="No scores available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#94A3B8", size=13),
        )
        return apply_plotly_theme(fig, title, height=height)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    ordered_rev = list(reversed(ordered))
    labels = [k for k, _ in ordered_rev]
    vals = [v for _, v in ordered_rev]

    fig = go.Figure(
        data=go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            text=[f"{v:.3f}" for v in vals],
            textposition="auto",
            marker_color=bar_color,
        )
    )
    fig.update_xaxes(title_text=x_label, range=[0, max(1.05, max(vals) * 1.15) if vals else 1.0])
    fig.update_layout(margin=dict(l=130, r=20, t=42, b=42))
    return apply_plotly_theme(fig, title, height=height)


def plot_segment_mood_timeline(mood: MoodAnalysisResult) -> go.Figure:
    """Line chart showing top mood scores across audio time segments."""
    fig = go.Figure()
    if not mood.segments:
        return apply_plotly_theme(fig, "Segment-Level Mood Timeline", height=300)

    top_keys = mood.top_moods[:4] if mood.top_moods else list(mood.scores.keys())[:4]
    palette = [ACCENT_PURPLE, ACCENT_TEAL, ACCENT_AMBER, ACCENT_ROSE]
    x_labels = [f"{seg.start_sec:.1f}–{seg.end_sec:.1f}s" for seg in mood.segments]

    for idx, key in enumerate(top_keys):
        y_vals = [seg.scores.get(key, 0.0) for seg in mood.segments]
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=y_vals,
                mode="lines+markers",
                name=key,
                line=dict(color=palette[idx % len(palette)], width=2.0),
            )
        )
    fig.update_xaxes(title_text="Segment Window")
    fig.update_yaxes(title_text="Score")
    return apply_plotly_theme(fig, "Segment-Level Acoustic Mood Timeline", height=320)


def plot_instrument_activity_timeline(instruments: InstrumentAnalysisResult) -> go.Figure:
    """Heatmap of top instrument scores across segment time windows."""
    fig = go.Figure()
    if not instruments.segments:
        return apply_plotly_theme(fig, "Instrument Activity Timeline", height=320)

    # Pick top 8 instruments by overall track score so the heatmap stays crisp
    top_insts = [k for k, _ in sorted(instruments.scores.items(), key=lambda kv: kv[1], reverse=True)[:8]]
    x_labels = [f"{seg.start_sec:.1f}–{seg.end_sec:.1f}s" for seg in instruments.segments]
    z_mat = [[seg.scores.get(inst, 0.0) for seg in instruments.segments] for inst in top_insts]

    fig = go.Figure(
        data=go.Heatmap(
            x=x_labels,
            y=top_insts,
            z=z_mat,
            colorscale=[
                [0.0, "#0B1020"],
                [0.4, "#312E81"],
                [0.75, "#7C5CFF"],
                [1.0, "#14B8A6"],
            ],
            colorbar=dict(title="Score", thickness=12),
        )
    )
    fig.update_xaxes(title_text="Time Segment")
    fig.update_yaxes(title_text="Instrument")
    fig.update_layout(hovermode="closest", margin=dict(l=110, r=20, t=42, b=42))
    return apply_plotly_theme(fig, "Instrument Activity Timeline Across Segments", height=330)


def plot_similarity_heatmap(sim_data: dict[str, Any]) -> go.Figure:
    """Cosine similarity matrix heatmap across selected session tracks."""
    titles = sim_data.get("titles", [])
    matrix = sim_data.get("matrix", [])
    fig = go.Figure(
        data=go.Heatmap(
            x=titles,
            y=titles,
            z=matrix,
            zmin=0.0,
            zmax=1.0,
            colorscale=[
                [0.0, "#0B1020"],
                [0.5, "#312E81"],
                [0.8, "#7C5CFF"],
                [1.0, "#14B8A6"],
            ],
            text=[[f"{val:.3f}" for val in row] for row in matrix],
            texttemplate="%{text}",
            colorbar=dict(title="Cosine", thickness=12),
        )
    )
    fig.update_layout(hovermode="closest")
    return apply_plotly_theme(fig, sim_data.get("method_label", "Track Cosine Similarity"), height=340)


# --- Phase 4 Charts ---


def plot_stem_waveform(stem: StemInfo, color: str = ACCENT_TEAL) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stem.waveform_times_sec,
            y=stem.waveform_amplitude,
            mode="lines",
            name=stem.stem_name.title(),
            line=dict(color=color, width=1.1),
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Amplitude", range=[-1.05, 1.05])
    return apply_plotly_theme(
        fig,
        f"{stem.stem_name.title()} Stem Waveform (RMS {stem.rms_dbfs:.1f} dBFS)",
        height=240,
    )


def plot_vocal_pitch_and_notes(vocal: VocalIntelligenceResult) -> go.Figure:
    fig = go.Figure()
    y_clean = [v if v is not None else np.nan for v in vocal.f0_hz]
    fig.add_trace(
        go.Scatter(
            x=vocal.f0_times_sec,
            y=y_clean,
            mode="lines+markers",
            name="Vocal F0 (Hz)",
            line=dict(color=ACCENT_PURPLE, width=1.9),
            marker=dict(size=3, color=ACCENT_TEAL),
            connectgaps=False,
        )
    )
    # Musical note reference lines (C3, A3, C4, A4, C5) within observed range
    note_refs = [("C3", 130.81), ("A3", 220.0), ("C4", 261.63), ("A4", 440.0), ("C5", 523.25)]
    if vocal.f0_min_robust_hz and vocal.f0_max_robust_hz:
        for n_lbl, n_hz in note_refs:
            if vocal.f0_min_robust_hz * 0.75 <= n_hz <= vocal.f0_max_robust_hz * 1.25:
                fig.add_hline(
                    y=n_hz,
                    line_dash="dot",
                    line_color="rgba(148, 163, 184, 0.35)",
                    annotation_text=f"{n_lbl} ({n_hz:.0f} Hz)",
                    annotation_font_color="#94A3B8",
                )
    if vocal.f0_median_hz:
        fig.add_hline(
            y=vocal.f0_median_hz,
            line_dash="dash",
            line_color=ACCENT_AMBER,
            annotation_text=f"Median {vocal.f0_median_hz:.1f} Hz",
            annotation_font_color=ACCENT_AMBER,
        )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Fundamental Frequency F0 (Hz)")
    return apply_plotly_theme(fig, "Vocal Pitch Contour (pYIN F0) & Musical Note References", height=340)


def plot_vocal_energy_and_voicing(vocal: VocalIntelligenceResult) -> go.Figure:
    fig = go.Figure()
    if vocal.vocal_rms_times_sec:
        fig.add_trace(
            go.Scatter(
                x=vocal.vocal_rms_times_sec,
                y=vocal.vocal_rms_db,
                mode="lines",
                name="Vocal RMS (dBFS)",
                line=dict(color=ACCENT_TEAL, width=1.6),
            )
        )
    if vocal.f0_times_sec and vocal.voiced_probabilities:
        # Scale voicing prob [0,1] onto secondary visual trace [-60, 0] dB or separate y2 axis
        fig.add_trace(
            go.Scatter(
                x=vocal.f0_times_sec,
                y=vocal.voiced_probabilities,
                mode="lines",
                name="Voicing Reliability",
                line=dict(color=ACCENT_PURPLE, width=1.4),
                yaxis="y2",
            )
        )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_layout(
        yaxis=dict(title="RMS (dBFS)", range=[-80, 0]),
        yaxis2=dict(
            title="Voicing Prob",
            overlaying="y",
            side="right",
            range=[0, 1.05],
            showgrid=False,
            tickfont=dict(color=ACCENT_PURPLE, size=10),
        ),
    )
    return apply_plotly_theme(fig, "Vocal Energy (dBFS) & Voicing Reliability Timeline", height=310)


# --- Phase 5 Charts (Raag & Swara Intelligence) ---


def plot_raag_relative_cents(swara: SwaraAnalysisResult) -> go.Figure:
    """Plot continuous Sa-relative cent contour with Swara reference grid."""
    fig = go.Figure()
    y_clean = [v if v is not None else np.nan for v in swara.relative_cents]
    fig.add_trace(
        go.Scatter(
            x=swara.relative_cents_times_sec,
            y=y_clean,
            mode="lines+markers",
            name="Sa-Relative Pitch (cents)",
            line=dict(color=ACCENT_TEAL, width=1.8),
            marker=dict(size=3, color=ACCENT_PURPLE),
            text=swara.swara_labels_timeline,
            hovertemplate="t=%{x:.2f}s<br>cents=%{y:.1f}<br>Swara=%{text}<extra></extra>",
            connectgaps=False,
        )
    )
    swara_refs = [(0, "S"), (200, "R"), (400, "G"), (500, "m"), (700, "P"), (900, "D"), (1100, "N"), (1200, "S'")]
    for c_val, lbl in swara_refs:
        fig.add_hline(
            y=c_val,
            line_dash="dot",
            line_color="rgba(148, 163, 184, 0.28)",
            annotation_text=f"{lbl} ({c_val}c)",
            annotation_font_color="#94A3B8",
        )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Sa-Relative Cents (1200 * log2(f0/Sa))")
    return apply_plotly_theme(fig, "Tonic-Relative Continuous Pitch & Swara Contour", height=350)


def plot_swara_occupancy_and_cents(swara: SwaraAnalysisResult) -> tuple[go.Figure, go.Figure]:
    """Return Swara occupancy bar chart and 20-cent continuous intonation histogram."""
    labels = list(swara.swara_occupancy_pct.keys())
    vals = list(swara.swara_occupancy_pct.values())
    fig_occ = go.Figure(
        data=go.Bar(
            x=labels,
            y=vals,
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
            marker_color=ACCENT_PURPLE,
        )
    )
    fig_occ.update_xaxes(title_text="Swara (Relative to Sa)")
    fig_occ.update_yaxes(title_text="Occupancy (%)")
    apply_plotly_theme(fig_occ, "12-Swara Occupancy Distribution", height=300)

    fig_cent = go.Figure(
        data=go.Bar(
            x=swara.cent_histogram_bins,
            y=swara.cent_histogram_weights,
            marker_color=ACCENT_TEAL,
        )
    )
    fig_cent.update_xaxes(title_text="Pitch Class (Cents Mod 1200)", range=[0, 1200])
    fig_cent.update_yaxes(title_text="Normalized Density")
    apply_plotly_theme(fig_cent, "Continuous Microtonal Cent Histogram (20c Bins)", height=300)
    return fig_occ, fig_cent


def plot_swara_transition_matrix(swara: SwaraAnalysisResult) -> go.Figure:
    """Plot 12x12 Swara transition probability heatmap."""
    fig = go.Figure(
        data=go.Heatmap(
            x=swara.transition_matrix_labels,
            y=swara.transition_matrix_labels,
            z=swara.transition_matrix,
            colorscale=[
                [0.0, "#0B1020"],
                [0.3, "#312E81"],
                [0.7, "#7C5CFF"],
                [1.0, "#14B8A6"],
            ],
            colorbar=dict(title="P(next|cur)", thickness=12),
        )
    )
    fig.update_xaxes(title_text="To Swara")
    fig.update_yaxes(title_text="From Swara")
    fig.update_layout(hovermode="closest")
    return apply_plotly_theme(fig, "Swara Transition Matrix (From → To)", height=340)


def plot_raag_timeline(raag_res: RaagIntelligenceResult) -> go.Figure:
    """Plot interactive Multiple-Raag segment timeline with transition markers."""
    fig = go.Figure()
    if not raag_res.segments:
        fig.add_annotation(
            text="No segment timeline available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#94A3B8", size=13),
        )
        return apply_plotly_theme(fig, "Multiple-Raag Segment Timeline (Experimental)", height=260)

    for seg in raag_res.segments:
        is_unk = seg.primary_raag_id is None
        color = "#475569" if is_unk else (ACCENT_AMBER if "multiple" in seg.status else ACCENT_TEAL)
        fig.add_trace(
            go.Bar(
                x=[seg.duration_sec],
                y=[seg.primary_candidate],
                base=[seg.start_sec],
                orientation="h",
                marker_color=color,
                name=seg.primary_candidate,
                showlegend=False,
                text=f"{seg.start_sec:.1f}–{seg.end_sec:.1f}s ({seg.score:.2f})" if seg.score is not None else f"{seg.start_sec:.1f}–{seg.end_sec:.1f}s",
                textposition="inside",
                hovertemplate=(
                    f"<b>{seg.primary_candidate}</b><br>"
                    f"Tradition: {seg.tradition}<br>"
                    f"Window: {seg.start_sec:.1f}–{seg.end_sec:.1f}s<br>"
                    f"Status: {seg.status}<extra></extra>"
                ),
            )
        )

    for tr in raag_res.transitions:
        fig.add_vline(
            x=tr.timestamp_sec,
            line_dash="dash",
            line_color=ACCENT_PURPLE,
            annotation_text=f"Transition ~{tr.timestamp_sec:.1f}s",
            annotation_font_color=ACCENT_PURPLE,
        )

    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Segment Label")
    fig.update_layout(barmode="stack", margin=dict(l=160, r=20, t=42, b=42))
    return apply_plotly_theme(fig, "Multiple-Raag Temporal Timeline (Experimental)", height=290)


# --- Phase 6 Charts (Language Timeline & Lyrical Sentiment) ---


def plot_language_timeline(lang_res: LanguageDetectionResult) -> go.Figure:
    """Plot timestamped segment-level language timeline highlighting mixed/unknown segments."""
    fig = go.Figure()
    if not lang_res.segments:
        fig.add_annotation(
            text="No segment language timeline available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#94A3B8", size=13),
        )
        return apply_plotly_theme(fig, "Segment-Level Language Activity Timeline", height=240)

    lang_colors = {
        "en": ACCENT_TEAL,
        "hi": ACCENT_PURPLE,
        "gu": ACCENT_AMBER,
        "unknown": "#475569",
    }
    for seg in lang_res.segments:
        dur = max(0.25, float(seg.end_sec) - float(seg.start_sec))
        y_lbl = f"{seg.language_name} ({seg.language})" + (" [Mixed?]" if seg.is_mixed_candidate else "")
        clr = ACCENT_ROSE if seg.is_mixed_candidate else lang_colors.get(seg.language, "#38BDF8")
        fig.add_trace(
            go.Bar(
                x=[dur],
                y=[y_lbl],
                base=[seg.start_sec],
                orientation="h",
                marker_color=clr,
                showlegend=False,
                text=f"{seg.start_sec:.1f}–{seg.end_sec:.1f}s",
                textposition="inside",
                hovertemplate=(
                    f"<b>Seg {seg.segment_id}: {y_lbl}</b><br>"
                    f"Script: {seg.script_observed}<br>"
                    f"Evidence: {seg.evidence_source}<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Detected Language")
    fig.update_layout(barmode="stack", margin=dict(l=160, r=20, t=42, b=42))
    return apply_plotly_theme(fig, "Segment-Level Language Activity Timeline", height=260)


def plot_lyrical_sentiment(sent_res: LyricalSentimentResult) -> go.Figure:
    """Plot polarity breakdown and segment-level sentiment probabilities across active lyrics."""
    fig = go.Figure()
    if not sent_res.segments:
        fig.add_annotation(
            text="No segment lyrical sentiment scores available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#94A3B8", size=13),
        )
        return apply_plotly_theme(fig, "Segment-Level Lyrical Sentiment Polarity", height=240)

    x_labels = [f"Seg {s.segment_id} ({s.start_sec:.1f}s)" for s in sent_res.segments]
    fig.add_trace(
        go.Bar(
            name="Positive",
            x=x_labels,
            y=[s.scores.get("positive", 0.0) for s in sent_res.segments],
            marker_color=ACCENT_TEAL,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Neutral",
            x=x_labels,
            y=[s.scores.get("neutral", 0.0) for s in sent_res.segments],
            marker_color="#64748B",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Negative",
            x=x_labels,
            y=[s.scores.get("negative", 0.0) for s in sent_res.segments],
            marker_color=ACCENT_ROSE,
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Lyric Segment")
    fig.update_yaxes(title_text="Softmax Score", range=[0.0, 1.05])
    return apply_plotly_theme(fig, "Segment-Level Lyrical Sentiment (Text Polarity Only)", height=280)


