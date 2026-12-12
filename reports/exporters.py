"""Report generation and data export utilities (JSON and CSV for Phase 1–4)."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from core.schemas import AnalysisReport


def _sanitize_csv_cell(val: Any) -> Any:
    """Prevent spreadsheet CSV formula injection on string cells starting with formula prefixes."""
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


def _format_ts_srt(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hrs = ms_total // 3_600_000
    mins = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_ts_vtt(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    hrs = ms_total // 3_600_000
    mins = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"


def _format_ts_lrc(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    mins = cs_total // 6000
    secs = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"[{mins:02d}:{secs:02d}.{cs:02d}]"


def export_lyrics_plain_txt(report: AnalysisReport) -> str:
    """Export active UTF-8 lyrics as plain text."""
    return report.lyrics_transcription.active_full_text or ""


def export_lyrics_timestamped_txt(report: AnalysisReport) -> str:
    """Export active UTF-8 lyrics with [MM:SS - MM:SS] segment timestamps."""
    lines = []
    for seg in report.lyrics_transcription.active_segments:
        st_m, st_s = divmod(int(seg.start_sec), 60)
        ed_m, ed_s = divmod(int(seg.end_sec), 60)
        lines.append(f"[{st_m:02d}:{st_s:02d} - {ed_m:02d}:{ed_s:02d}] ({seg.language}) {seg.text}")
    return "\n".join(lines)


def export_lyrics_srt(report: AnalysisReport) -> str:
    """Export active UTF-8 lyrics as valid SubRip (.srt) subtitles."""
    blocks = []
    for idx, seg in enumerate(report.lyrics_transcription.active_segments, start=1):
        blocks.append(f"{idx}\n{_format_ts_srt(seg.start_sec)} --> {_format_ts_srt(seg.end_sec)}\n{seg.text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_lyrics_vtt(report: AnalysisReport) -> str:
    """Export active UTF-8 lyrics as valid WebVTT (.vtt) subtitles."""
    blocks = ["WEBVTT", ""]
    for idx, seg in enumerate(report.lyrics_transcription.active_segments, start=1):
        blocks.append(f"{idx}\n{_format_ts_vtt(seg.start_sec)} --> {_format_ts_vtt(seg.end_sec)}\n{seg.text}\n")
    return "\n".join(blocks)


def export_lyrics_lrc(report: AnalysisReport) -> str:
    """Export active UTF-8 lyrics as synchronized .lrc format."""
    title = report.metadata.title or report.metadata.original_filename
    lines = [f"[ti:{title}]", f"[by:{report.lyrics_transcription.model_name}]"]
    for seg in report.lyrics_transcription.active_segments:
        lines.append(f"{_format_ts_lrc(seg.start_sec)}{seg.text}")
    return "\n".join(lines) + ("\n" if lines else "")


def export_report_json(report: AnalysisReport, include_arrays: bool = False) -> str:
    """Serialize an AnalysisReport to formatted JSON without exposing local OS paths.

    When include_arrays is False, omits heavy raw chart/embedding/F0 arrays while preserving
    all computed summary metrics, Phase 3-4 predictions, segments, stem metadata, and limitations.
    """
    payload = report.model_dump(mode="json")
    if not include_arrays and "signal" in payload:
        for heavy_key in (
            "waveform_times_sec",
            "waveform_amplitude",
            "waveform_rms_envelope",
            "waveform_envelope_times_sec",
            "spectrogram_times_sec",
            "spectrogram_freqs_hz",
            "spectrogram_db",
            "fft_freqs_hz",
            "fft_magnitude_db",
            "rms_timeline",
            "rms_times_sec",
            "spectral_centroid_timeline_hz",
            "zcr_timeline",
            "mfcc_matrix",
            "mfcc_times_sec",
            "chroma_matrix",
            "chroma_times_sec",
        ):
            payload["signal"].pop(heavy_key, None)
    if not include_arrays and "rhythm" in payload:
        for heavy_key in ("onset_envelope_times_sec", "onset_strength_envelope"):
            payload["rhythm"].pop(heavy_key, None)
    if not include_arrays and "pitch" in payload:
        for heavy_key in ("f0_times_sec", "f0_hz", "voiced_probabilities"):
            payload["pitch"].pop(heavy_key, None)
    if not include_arrays and "embeddings" in payload:
        for heavy_key in ("neural_embedding", "acoustic_baseline_vector"):
            payload["embeddings"].pop(heavy_key, None)
    if not include_arrays and "vocal_intelligence" in payload:
        for heavy_key in ("f0_times_sec", "f0_hz", "voiced_probabilities", "vocal_rms_times_sec", "vocal_rms_db"):
            payload["vocal_intelligence"].pop(heavy_key, None)
    if not include_arrays and "raag_intelligence" in payload:
        ri = payload["raag_intelligence"]
        if "melody" in ri:
            for heavy_key in ("times_sec", "f0_hz", "voiced_probabilities"):
                ri["melody"].pop(heavy_key, None)
        if "swara" in ri:
            for heavy_key in ("relative_cents_times_sec", "relative_cents", "swara_labels_timeline", "cent_histogram_bins", "cent_histogram_weights"):
                ri["swara"].pop(heavy_key, None)
    if not include_arrays and "source_separation" in payload and "stems" in payload["source_separation"]:
        for stem_obj in payload["source_separation"]["stems"].values():
            stem_obj.pop("waveform_times_sec", None)
            stem_obj.pop("waveform_amplitude", None)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_summary_row(report: AnalysisReport) -> dict[str, Any]:
    """Flatten key scalar metrics and Phase 3-4 summaries into a tabular dictionary."""
    m = report.metadata
    s = report.signal
    r = report.rhythm
    p = report.pitch
    q = report.quality
    sep = report.source_separation
    voc = report.vocal_intelligence
    auto = report.autotune

    dom_hz = s.dominant_frequencies[0]["frequency_hz"] if s.dominant_frequencies else None
    top_moods = ", ".join(report.mood.top_moods) if report.mood.top_moods else report.mood.display_status
    top_genres = ", ".join(report.genre.predicted_genres) if report.genre.predicted_genres else report.genre.display_status
    top_insts = (
        ", ".join(it.label for it in report.instruments.predicted_instruments[:5])
        if report.instruments.predicted_instruments
        else report.instruments.display_status
    )
    top_ctx = (
        ", ".join(f"{rec.context} ({rec.suitability_score:.2f})" for rec in report.recommendations.recommendations[:3])
        if report.recommendations.recommendations
        else report.recommendations.display_status
    )

    return {
        "song_id": m.song_id,
        "job_id": report.job_id,
        "title": m.title,
        "original_filename": m.original_filename,
        "execution_profile": report.execution_profile,
        "format": m.format,
        "duration_sec": m.duration_sec,
        "sample_rate_hz": m.sample_rate,
        "channels": m.channels,
        "bit_depth": m.bit_depth,
        "codec": m.codec,
        "file_size_bytes": m.file_size_bytes,
        "uploaded_at": m.uploaded_at,
        "bpm": r.bpm,
        "rhythm_stability": r.stability_label,
        "beat_count": r.beat_count,
        "onset_count": len(r.onset_times_sec),
        "estimated_key": p.estimated_key,
        "key_ambiguity": p.key_ambiguity,
        "key_correlation": p.key_correlation_score,
        "f0_min_hz": p.f0_min_hz,
        "f0_median_hz": p.f0_median_hz,
        "f0_max_hz": p.f0_max_hz,
        "voiced_ratio": p.voiced_ratio,
        "dominant_freq_hz": dom_hz,
        "dominant_region": s.dominant_region_summary,
        "rms_mean": s.rms_mean,
        "spectral_centroid_mean_hz": s.spectral_centroid_mean_hz,
        "spectral_bandwidth_mean_hz": s.spectral_bandwidth_mean_hz,
        "spectral_rolloff_mean_hz": s.spectral_rolloff_mean_hz,
        "zcr_mean": s.zcr_mean,
        "peak_dbfs": q.peak_dbfs,
        "rms_dbfs": q.rms_dbfs,
        "crest_factor_db": q.crest_factor_db,
        "dynamic_range_db": q.dynamic_range_db,
        "lufs_integrated": q.lufs_integrated,
        "clipping_detected": q.clipping_detected,
        "clipped_percentage": q.clipped_percentage,
        "silence_detected": q.silence_detected,
        "silence_ratio": q.silence_ratio,
        "channel_balance_db": q.channel_balance_db,
        "bass_energy_pct": q.band_energy_pct.get("bass"),
        "midrange_energy_pct": q.band_energy_pct.get("midrange"),
        "treble_energy_pct": q.band_energy_pct.get("treble"),
        "technical_quality_index": q.technical_quality_index,
        "mood_status": report.mood.display_status,
        "top_moods": top_moods,
        "mood_model": report.mood.model_name,
        "genre_status": report.genre.display_status,
        "top_genres": top_genres,
        "genre_model": report.genre.model_name,
        "instrument_status": report.instruments.display_status,
        "top_instruments": top_insts,
        "top_contexts": top_ctx,
        "embedding_method": report.embeddings.method,
        "separation_status": sep.display_status,
        "separation_model": sep.model_name if sep.stems else "N/A",
        "vocal_status": voc.display_status,
        "vocal_input_source": voc.input_source,
        "vocal_activity_ratio": voc.vocal_activity_ratio,
        "vocal_f0_median_hz": voc.f0_median_hz,
        "vocal_note_range": voc.estimated_note_range,
        "vocal_range_semitones": voc.vocal_range_semitones,
        "vocal_rms_dbfs": voc.vocal_rms_dbfs,
        "vocal_to_accompaniment_db": voc.vocal_to_accompaniment_db,
        "vocal_vibrato_rate_hz": voc.vibrato_rate_hz,
        "vocal_vibrato_extent_cents": voc.vibrato_extent_cents,
        "autotune_evidence_category": auto.evidence_category,
        "autotune_experimental_score": auto.experimental_heuristic_score,
        "raag_status": report.raag_intelligence.display_status,
        "raag_outcome": report.raag_intelligence.recognition_outcome,
        "raag_primary_candidate": (
            report.raag_intelligence.primary_candidate.name_en
            if report.raag_intelligence.primary_candidate
            else "Unknown / No reliable match"
        ),
        "raag_tradition": (
            report.raag_intelligence.primary_candidate.tradition
            if report.raag_intelligence.primary_candidate
            else report.raag_intelligence.tradition_filter
        ),
        "raag_score": (
            report.raag_intelligence.primary_candidate.score
            if report.raag_intelligence.primary_candidate
            else None
        ),
        "raag_tonic_hz": report.raag_intelligence.tonic.estimated_tonic_hz,
        "raag_tonic_note": report.raag_intelligence.tonic.note_name,
        "raag_tonic_reliability": report.raag_intelligence.tonic.reliability_score,
        "raag_pakad_matches": len(report.raag_intelligence.pakad_matches),
        "raag_segments_count": len(report.raag_intelligence.segments),
        "raag_transitions_count": len(report.raag_intelligence.transitions),
        "lyrics_status": report.lyrics_transcription.display_status,
        "lyrics_source_used": report.lyrics_transcription.source_used,
        "lyrics_primary_language": report.language_detection.primary_language,
        "lyrics_mixed_language": report.language_detection.mixed_language_detected,
        "lyrics_segment_count": len(report.lyrics_transcription.active_segments),
        "lyrics_has_user_edits": report.lyrics_transcription.has_user_edits,
        "translation_status": report.lyrics_translation.display_status,
        "translation_target_language": report.lyrics_translation.target_language,
        "lyrical_sentiment_overall": report.lyrical_sentiment.overall_label,
        "lyrical_themes_top": ", ".join(t.theme for t in report.lyrical_themes.themes[:3]) if report.lyrical_themes.themes else report.lyrical_themes.display_status,
        "wellness_status": report.wellness_intelligence.display_status,
        "wellness_top_context": (
            f"{report.wellness_intelligence.listening_contexts[0].context} ({report.wellness_intelligence.listening_contexts[0].suitability_score:.2f})"
            if report.wellness_intelligence.listening_contexts
            else report.wellness_intelligence.display_status
        ),
        "wellness_score_methodology": "uncalibrated_heuristic_listening_context_suitability_score",
        "wellness_evidence_levels": ", ".join(report.wellness_intelligence.evidence_categories_present) if report.wellness_intelligence.evidence_categories_present else "None",
        "wellness_research_ids": ", ".join(report.wellness_intelligence.research_reference_ids) if report.wellness_intelligence.research_reference_ids else "None",
        "wellness_raag_uncertainty": (
            report.wellness_intelligence.raag_associations[0].uncertainty_note
            if report.wellness_intelligence.raag_associations
            else "No conditional Raag wellness association attached"
        ),
        "wellness_disclaimer": report.wellness_intelligence.disclaimer,
    }


def export_report_csv(report: AnalysisReport) -> str:
    """Export key-value summary of an AnalysisReport plus MFCC/chroma, Phase 3-6 scores safely to CSV."""
    row = build_summary_row(report)
    records = [{"metric": _sanitize_csv_cell(k), "value": _sanitize_csv_cell(v)} for k, v in row.items()]
    for label, sc in report.mood.scores.items():
        records.append({"metric": f"mood_score_{label}", "value": sc})
    for label, sc in report.genre.scores.items():
        records.append({"metric": f"genre_score_{label}", "value": sc})
    for label, sc in report.instruments.scores.items():
        records.append({"metric": f"instrument_score_{label}", "value": sc})
    for rec in report.recommendations.recommendations:
        records.append({"metric": f"context_heuristic_{rec.context}", "value": rec.suitability_score})
    for sname, stem in report.source_separation.stems.items():
        records.append({"metric": f"stem_{sname}_rms_dbfs", "value": stem.rms_dbfs})
    for k, v in report.autotune.supporting_measurements.items():
        records.append({"metric": f"autotune_metric_{k}", "value": _sanitize_csv_cell(v)})
    for swara, pct in report.raag_intelligence.swara.swara_occupancy_pct.items():
        records.append({"metric": f"raag_swara_pct_{swara}", "value": pct})
    for k, v in report.lyrical_sentiment.polarity_scores.items():
        records.append({"metric": f"lyrical_sentiment_{k}", "value": v})
    for th in report.lyrical_themes.themes:
        records.append({"metric": f"lyrical_theme_{th.theme}", "value": th.heuristic_score})
    for wc in report.wellness_intelligence.listening_contexts:
        records.append({"metric": f"wellness_context_{wc.context}", "value": wc.suitability_score})
    for ev in report.wellness_intelligence.research_associations:
        records.append({"metric": f"wellness_ref_{ev.research_id}", "value": _sanitize_csv_cell(f"{ev.effective_evidence_level} | {ev.title[:80]} | {ev.source_url}")})
    for ra in report.wellness_intelligence.raag_associations:
        records.append({"metric": f"wellness_raag_{ra.raag_id}", "value": _sanitize_csv_cell(f"{ra.status_label} | {ra.uncertainty_note}")})
    for i, lim in enumerate(report.wellness_intelligence.limitations, start=1):
        records.append({"metric": f"wellness_limitation_{i}", "value": _sanitize_csv_cell(lim)})
    if report.lyrics_transcription.active_full_text:
        records.append({"metric": "lyrics_active_text", "value": _sanitize_csv_cell(report.lyrics_transcription.active_full_text)})
    if report.lyrics_translation.translated_full_text:
        records.append({"metric": "lyrics_translated_text", "value": _sanitize_csv_cell(report.lyrics_translation.translated_full_text)})
    for idx, val in enumerate(report.signal.mfcc_mean):
        records.append({"metric": f"mfcc_{idx + 1}_mean", "value": val})
    for label, val in zip(report.signal.chroma_labels, report.signal.chroma_mean):
        records.append({"metric": f"chroma_{label}_mean", "value": val})
    df = pd.DataFrame(records)
    return df.to_csv(index=False)


def export_comparison_csv(reports: list[AnalysisReport]) -> str:
    """Export multi-song comparison table as formula-safe CSV."""
    rows = [{k: _sanitize_csv_cell(v) for k, v in build_summary_row(r).items()} for r in reports]
    df = pd.DataFrame(rows)
    return df.to_csv(index=False)
