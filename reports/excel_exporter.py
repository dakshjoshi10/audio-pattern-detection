"""Phase 8 Professional Excel (.xlsx) Report Generator via OpenPyXL.

Creates multi-worksheet structured reports with navy headers, frozen top rows,
auto-filters, readable column widths, OpenPyXL charts, strict Unicode preservation,
and spreadsheet formula-injection neutralization. Never embeds VBA macros.
"""

from __future__ import annotations

import io
from typing import Any, Optional

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from core.schemas import AnalysisReport, ModuleStatus
from reports.exporters import _sanitize_csv_cell, build_summary_row

_HEADER_FILL = PatternFill(start_color="1E1B4B", end_color="1E1B4B", fill_type="solid")
_HEADER_FONT = Font(color="F8FAFC", bold=True, size=10)
_TITLE_FONT = Font(color="0F172A", bold=True, size=12)
_WARN_FILL = PatternFill(start_color="FEF2F2", end_color="FEF2F2", fill_type="solid")
_WARN_FONT = Font(color="7F1D1D", bold=True, size=10)


def _safe_cell(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float)):
        return val
    return _sanitize_csv_cell(str(val))


def _style_sheet(ws, rows: list[list[Any]], freeze: str = "A2", add_filter: bool = True) -> None:
    for r_idx, row in enumerate(rows, start=1):
        safe_row = [_safe_cell(c) for c in row]
        ws.append(safe_row)
        if r_idx == 1:
            for c_idx in range(1, len(safe_row) + 1):
                cell = ws.cell(row=1, column=c_idx)
                cell.fill = _HEADER_FILL
                cell.font = _HEADER_FONT
                cell.alignment = Alignment(vertical="center", wrap_text=True)

    ws.freeze_panes = freeze
    if add_filter and len(rows) >= 1 and len(rows[0]) >= 1:
        end_col = get_column_letter(len(rows[0]))
        ws.auto_filter.ref = f"A1:{end_col}{len(rows)}"

    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or "")
            max_len = max(max_len, min(len(val_str), 65))
        ws.column_dimensions[col_letter].width = max(12, max_len + 4)


def generate_excel_report(
    report: AnalysisReport,
    include_sections: Optional[list[str]] = None,
    include_lyrics: bool = True,
    include_research: bool = True,
) -> bytes:
    """Build a multi-sheet macro-free XLSX workbook containing only available modules."""
    secs = set(include_sections or [
        "overview", "signal", "rhythm", "mood_genre", "instruments",
        "vocals", "autotune", "raag", "lyrics", "quality", "wellness", "provenance",
    ])
    wb = Workbook()
    # 1. Overview
    ws_over = wb.active
    ws_over.title = "Overview"
    summary = build_summary_row(report)
    ov_rows = [["Metric", "Value"]] + [[k, v] for k, v in summary.items()]
    _style_sheet(ws_over, ov_rows)
    # Highlight disclaimer row
    for row_cells in ws_over.iter_rows(min_row=2, max_col=2):
        if row_cells[0].value == "wellness_disclaimer":
            for c in row_cells:
                c.fill = _WARN_FILL
                c.font = _WARN_FONT

    # 2. Audio Metadata
    m = report.metadata
    ws_meta = wb.create_sheet("Audio Metadata")
    _style_sheet(
        ws_meta,
        [
            ["Field", "Value"],
            ["Song ID", m.song_id],
            ["Title", m.title],
            ["Original Filename", m.original_filename],
            ["Format", m.format.upper()],
            ["MIME Type", m.mime_type],
            ["Duration (s)", m.duration_sec],
            ["Sample Rate (Hz)", m.sample_rate],
            ["Channels", m.channels],
            ["Bit Depth", m.bit_depth or "N/A"],
            ["Codec", m.codec or "N/A"],
            ["Decoder", m.decoder_used],
            ["File Size (bytes)", m.file_size_bytes],
            ["SHA-256", m.sha256],
            ["Rights Confirmed", m.rights_confirmed],
        ],
    )

    if "signal" in secs:
        s = report.signal
        ws_sig = wb.create_sheet("Signal Features")
        sig_rows: list[list[Any]] = [
            ["Feature", "Value", "Unit / Notes"],
            ["RMS Mean", s.rms_mean, "Amplitude"],
            ["RMS Peak", s.rms_peak, "Amplitude"],
            ["Spectral Centroid Mean", s.spectral_centroid_mean_hz, "Hz"],
            ["Spectral Bandwidth Mean", s.spectral_bandwidth_mean_hz, "Hz"],
            ["Spectral Rolloff Mean", s.spectral_rolloff_mean_hz, "Hz"],
            ["Zero-Crossing Rate Mean", s.zcr_mean, "Rate"],
        ]
        for idx, val in enumerate(s.mfcc_mean, start=1):
            sig_rows.append([f"MFCC-{idx} Mean", round(val, 4), "Cepstral"])
        _style_sheet(ws_sig, sig_rows)

    if "rhythm" in secs:
        r = report.rhythm
        p = report.pitch
        ws_rhy = wb.create_sheet("Rhythm and Tempo")
        _style_sheet(
            ws_rhy,
            [
                ["Metric", "Value"],
                ["Status", r.status.value],
                ["Estimated BPM", r.bpm if r.bpm is not None else "Unable to determine"],
                ["Is Ambiguous", r.is_ambiguous],
                ["Stability Label", r.stability_label],
                ["Beat Count", r.beat_count],
                ["Onset Count", len(r.onset_times_sec)],
                ["Pitch F0 Method", p.f0_method],
                ["F0 Median (Hz)", p.f0_median_hz or "N/A"],
                ["Estimated Key", p.estimated_key],
                ["Key Ambiguity", p.key_ambiguity],
            ],
        )

    if "mood_genre" in secs and (report.mood.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL} or report.genre.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}):
        ws_mg = wb.create_sheet("Mood and Genre")
        mg_rows: list[list[Any]] = [["Category", "Label", "Score", "Score Type"]]
        for lbl, sc in report.mood.scores.items():
            mg_rows.append(["Mood", lbl, sc, report.mood.score_type])
        for lbl, sc in report.genre.scores.items():
            mg_rows.append(["Genre", lbl, sc, report.genre.score_type])
        _style_sheet(ws_mg, mg_rows)

    if "instruments" in secs and report.instruments.predicted_instruments:
        ws_inst = wb.create_sheet("Instruments")
        inst_rows = [["Instrument", "Family", "Score", "Support Tier", "Indian Instrument"]]
        for item in report.instruments.predicted_instruments:
            inst_rows.append([item.label, item.family, item.score, item.support_tier, item.is_indian_instrument])
        _style_sheet(ws_inst, inst_rows)

    if "vocals" in secs and report.vocal_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        v = report.vocal_intelligence
        ws_voc = wb.create_sheet("Vocal Intelligence")
        _style_sheet(
            ws_voc,
            [
                ["Metric", "Value"],
                ["Status", v.display_status],
                ["Vocal Source", v.input_source],
                ["Vocal Activity Ratio", v.vocal_activity_ratio],
                ["Voiced Duration (s)", v.voiced_duration_sec],
                ["F0 Median (Hz)", v.f0_median_hz or "N/A"],
                ["Vocal Range (Semitones)", v.vocal_range_semitones or "N/A"],
                ["Vibrato Rate (Hz)", v.vibrato_rate_hz or "N/A"],
                ["Vibrato Extent (cents)", v.vibrato_extent_cents or "N/A"],
                ["Vocal-to-Accompaniment Ratio (dB)", v.vocal_to_accompaniment_db or "N/A"],
            ],
        )

    if "autotune" in secs and report.autotune.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        a = report.autotune
        ws_at = wb.create_sheet("Pitch Correction")
        _style_sheet(
            ws_at,
            [
                ["Metric", "Value"],
                ["Evidence Category", a.evidence_category],
                ["Experimental Heuristic Score (Uncalibrated)", a.experimental_heuristic_score if a.experimental_heuristic_score is not None else "N/A"],
                ["Method Version", a.method_version],
                ["Note", "Never claims definite plugin/software attribution."],
            ],
        )

    if "raag" in secs and report.raag_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        rg = report.raag_intelligence
        ws_rc = wb.create_sheet("Raag Candidates")
        rc_rows: list[list[Any]] = [["Rank", "Raag ID", "Name", "Tradition", "Score", "Score Type", "Tonic Hz", "Tonic Reliability"]]
        cands = ([rg.primary_candidate] if rg.primary_candidate else []) + list(rg.alternative_candidates)
        for idx, c in enumerate(cands, start=1):
            rc_rows.append([idx, c.raag_id, c.name_en, c.tradition, c.score, c.score_type, rg.tonic.estimated_tonic_hz or "N/A", rg.tonic.reliability_score])
        _style_sheet(ws_rc, rc_rows)

        if rg.swara.swara_occupancy_pct:
            ws_sw = wb.create_sheet("Swara Analysis")
            sw_rows: list[list[Any]] = [["Swara", "Occupancy %", "Mean Duration (s)"]]
            for sw, pct in rg.swara.swara_occupancy_pct.items():
                sw_rows.append([sw, pct, rg.swara.swara_mean_duration_sec.get(sw, 0.0)])
            _style_sheet(ws_sw, sw_rows)

        if rg.segments:
            ws_rs = wb.create_sheet("Raag Segments")
            rs_rows: list[list[Any]] = [["Start (s)", "End (s)", "Candidate", "Tradition", "Score", "Status", "Uncertainty"]]
            for sg in rg.segments:
                rs_rows.append([sg.start_sec, sg.end_sec, sg.primary_candidate, sg.tradition, sg.score if sg.score is not None else "N/A", sg.status, sg.uncertainty_note])
            _style_sheet(ws_rs, rs_rows)

    if include_lyrics and "lyrics" in secs and report.lyrics_transcription.active_segments:
        ws_lyr = wb.create_sheet("Lyrics")
        lyr_rows: list[list[Any]] = [["Segment #", "Start (s)", "End (s)", "Language", "Text", "Repeated Chorus"]]
        for seg in report.lyrics_transcription.active_segments:
            lyr_rows.append([seg.segment_id, seg.start_sec, seg.end_sec, seg.language, seg.text, seg.is_repeated_chorus])
        _style_sheet(ws_lyr, lyr_rows)

        if report.lyrics_translation.segments:
            ws_tr = wb.create_sheet("Translations")
            tr_rows: list[list[Any]] = [["Segment #", "Source Lang", "Target Lang", "Source Text", "Translated Text", "Model"]]
            for ts in report.lyrics_translation.segments:
                tr_rows.append([ts.segment_id, ts.source_language, ts.target_language, ts.source_text, ts.translated_text, report.lyrics_translation.model_name])
            _style_sheet(ws_tr, tr_rows)

    if "quality" in secs:
        q = report.quality
        ws_q = wb.create_sheet("Audio Quality")
        q_rows: list[list[Any]] = [
            ["Metric", "Value"],
            ["Technical Quality Index", q.technical_quality_index],
            ["LUFS Integrated", q.lufs_integrated if q.lufs_integrated is not None else "N/A"],
            ["Peak dBFS", q.peak_dbfs],
            ["RMS dBFS", q.rms_dbfs],
            ["Crest Factor (dB)", q.crest_factor_db],
            ["Dynamic Range (dB)", q.dynamic_range_db],
            ["Clipping Detected", q.clipping_detected],
            ["Clipped %", q.clipped_percentage],
            ["Silence Ratio", q.silence_ratio],
            ["Stereo Balance", q.channel_balance_label],
        ]
        for band, pct in q.band_energy_pct.items():
            q_rows.append([f"Band Energy: {band} (%)", pct])
        _style_sheet(ws_q, q_rows)

    if "wellness" in secs and report.wellness_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        w = report.wellness_intelligence
        ws_w = wb.create_sheet("Wellness Research")
        w_rows: list[list[Any]] = [["Context", "Heuristic Score", "Score Type", "Signals", "Research IDs"]]
        for c in w.listening_contexts:
            w_rows.append([c.context, c.suitability_score, c.score_type, ", ".join(c.supporting_signals), ", ".join(c.research_reference_ids)])
        _style_sheet(ws_w, w_rows)
        if len(w.listening_contexts) >= 2:
            chart = BarChart()
            chart.title = "Listening Context Heuristic Suitability"
            chart.y_axis.title = "Heuristic Score (0-1)"
            data_ref = Reference(ws_w, min_col=2, min_row=1, max_row=min(13, len(w_rows)))
            cats_ref = Reference(ws_w, min_col=1, min_row=2, max_row=min(13, len(w_rows)))
            chart.add_data(data_ref, titles_from_data=True)
            chart.set_categories(cats_ref)
            chart.width = 16
            chart.height = 9
            ws_w.add_chart(chart, "G2")

        if include_research and w.research_associations:
            ws_refs = wb.create_sheet("Research References")
            rr_rows: list[list[Any]] = [["ID", "Authors", "Year", "Title", "Journal", "DOI", "Base Level", "Claim-Specific Level", "Limitations"]]
            for ev in w.research_associations:
                rr_rows.append([ev.research_id, ev.authors, ev.publication_year, ev.title, ev.journal, ev.doi or ev.source_url, ev.base_study_level, ev.effective_evidence_level, ev.limitations])
            _style_sheet(ws_refs, rr_rows)

    if "provenance" in secs:
        ws_prov = wb.create_sheet("Model Provenance")
        prov_rows = [["Telemetry Key", "Value"]] + [[k, str(v)] for k, v in (report.model_telemetry or {}).items()]
        _style_sheet(ws_prov, prov_rows)

    ws_lim = wb.create_sheet("Limitations")
    lim_items = [[report.wellness_intelligence.disclaimer]] + [[x] for x in report.wellness_intelligence.limitations]
    _style_sheet(ws_lim, [["Notice / Analysis Limitation"]] + lim_items)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def generate_batch_excel_report(reports: list[AnalysisReport]) -> bytes:
    """Export consolidated multi-track Excel workbook safely without VBA macros."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Batch Overview"
    if not reports:
        _style_sheet(ws, [["Status", "Notes"], ["Empty", "No completed reports in batch."]])
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    keys = list(build_summary_row(reports[0]).keys())
    rows: list[list[Any]] = [keys] + [[build_summary_row(r).get(k, "") for k in keys] for r in reports]
    _style_sheet(ws, rows)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
