"""Phase 8 Professional PDF Report Generator with Pango/HarfBuzz Indic Script Shaping (EN/HI/GU).

Uses WeasyPrint (Pango + HarfBuzz + Cairo) so Devanagari (Hindi) and Gujarati vowel signs,
conjuncts, and ligatures shape authentically without overlapping or reordered matras.
Includes embedded real-signal waveform/spectrogram PNG charts, configurable sections,
model provenance, limitations, and mandatory educational disclaimer.
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from core.i18n import t
from core.schemas import AnalysisReport, ModuleStatus

DEFAULT_SECTIONS: tuple[str, ...] = (
    "overview",
    "signal",
    "rhythm",
    "mood_genre",
    "instruments",
    "vocals",
    "autotune",
    "raag",
    "lyrics",
    "quality",
    "wellness",
    "provenance",
)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _render_signal_charts_b64(report: AnalysisReport) -> dict[str, str]:
    """Render waveform and spectrogram PNG charts via Pillow purely from computed arrays."""
    out: dict[str, str] = {}
    sig = report.signal
    if not sig.waveform_amplitude and not sig.spectrogram_db:
        return out
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except Exception:
        return out

    if sig.waveform_amplitude and len(sig.waveform_amplitude) >= 2:
        w, h = 760, 150
        img = Image.new("RGB", (w, h), (15, 23, 42))
        draw = ImageDraw.Draw(img)
        mid_y = h // 2
        draw.line([(0, mid_y), (w, mid_y)], fill=(51, 65, 85), width=1)
        arr = np.asarray(sig.waveform_amplitude, dtype=np.float32)
        max_abs = float(np.max(np.abs(arr))) or 1.0
        norm = arr / max_abs
        idx = np.linspace(0, len(norm) - 1, w).astype(int)
        sampled = norm[idx]
        pts = [(x, int(mid_y - float(val) * (mid_y - 10))) for x, val in enumerate(sampled)]
        for x, y in pts:
            draw.line([(x, mid_y), (x, y)], fill=(20, 184, 166), width=1)
        draw.line(pts, fill=(94, 234, 212), width=1)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out["waveform"] = base64.b64encode(buf.getvalue()).decode("ascii")

    if sig.spectrogram_db:
        arr = np.asarray(sig.spectrogram_db, dtype=np.float32)
        if arr.ndim == 2 and arr.size > 0:
            lo = float(np.min(arr))
            hi = float(np.max(arr))
            span = (hi - lo) if (hi - lo) > 1e-6 else 1.0
            norm = np.clip((arr - lo) / span, 0.0, 1.0)
            norm = np.flipud(norm)  # high freq on top
            # Navy -> Indigo -> Teal -> Warm Gold gradient
            r = np.clip(norm * 245, 11, 245).astype(np.uint8)
            g = np.clip((norm**1.3) * 195 + (1 - norm) * 16, 16, 220).astype(np.uint8)
            b = np.clip(np.sin(norm * np.pi) * 180 + (1 - norm) * 42, 32, 240).astype(np.uint8)
            rgb = np.stack([r, g, b], axis=-1)
            spec_img = Image.fromarray(rgb, mode="RGB").resize((760, 180), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            spec_img.save(buf, format="PNG")
            out["spectrogram"] = base64.b64encode(buf.getvalue()).decode("ascii")

    return out


def build_report_html(
    report: AnalysisReport,
    ui_language: str = "en",
    include_sections: Optional[list[str]] = None,
    include_lyrics: bool = True,
    include_research: bool = True,
) -> str:
    """Build print-styled semantic HTML ready for HarfBuzz/Pango PDF rendering."""
    lang = ui_language if ui_language in {"en", "hi", "gu"} else "en"
    secs = set(include_sections or DEFAULT_SECTIONS)
    charts = _render_signal_charts_b64(report)
    m = report.metadata
    gen_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    disclaimer = report.wellness_intelligence.disclaimer or t("phase7.disclaimer", lang)

    css = """
    @page {
        size: A4;
        margin: 18mm 14mm 18mm 14mm;
        @top-left { content: "Audio Pattern Detection — AI Music Intelligence & Wellness"; font-size: 7.5pt; color: #64748B; }
        @top-right { content: "Educational Research Report"; font-size: 7.5pt; color: #64748B; }
        @bottom-left { content: "Not a medical diagnosis tool • Confidential User Report"; font-size: 7.5pt; color: #64748B; }
        @bottom-right { content: "Page " counter(page) " of " counter(pages); font-size: 7.5pt; color: #475569; }
    }
    body {
        font-family: "Noto Sans", "Noto Sans Devanagari", "Noto Sans Gujarati",
                     "Kohinoor Devanagari", "Kohinoor Gujarati", "Kohinoor",
                     "Mukta Mahee", "Arial Unicode MS", sans-serif;
        color: #0F172A;
        font-size: 9.5pt;
        line-height: 1.48;
    }
    .cover {
        background: linear-gradient(135deg, #0B1020 0%, #1E1B4B 60%, #0F3D3E 100%);
        color: #F8FAFC;
        padding: 22px 24px;
        border-radius: 10px;
        margin-bottom: 14px;
        page-break-after: avoid;
    }
    .cover h1 { margin: 0 0 6px 0; font-size: 18pt; color: #F8FAFC; }
    .cover .sub { font-size: 10pt; color: #CBD5E1; margin-bottom: 10px; }
    .badge { display: inline-block; background: rgba(20, 184, 166, 0.25); border: 1px solid #14B8A6; color: #99F6E4; padding: 2px 8px; border-radius: 99px; font-size: 8pt; }
    .disclaimer {
        background: #FEF2F2;
        border-left: 4px solid #DC2626;
        padding: 8px 12px;
        font-size: 8.5pt;
        color: #7F1D1D;
        margin: 10px 0 14px 0;
        border-radius: 4px;
    }
    h2 {
        font-size: 12pt;
        color: #1E1B4B;
        border-bottom: 1.5px solid #CBD5E1;
        padding-bottom: 3px;
        margin-top: 16px;
        margin-bottom: 8px;
        page-break-after: avoid;
    }
    table {
        width: 100%;
        border-collapse: collapse;
        margin-bottom: 10px;
        font-size: 8.5pt;
    }
    th, td {
        border: 1px solid #CBD5E1;
        padding: 5px 7px;
        text-align: left;
        vertical-align: top;
        word-wrap: break-word;
    }
    th { background: #F1F5F9; font-weight: 700; color: #1E293B; }
    .kpi-grid { display: flex; gap: 8px; margin-bottom: 10px; }
    .kpi { flex: 1; background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 6px; padding: 8px 10px; }
    .kpi .lbl { font-size: 7.5pt; color: #64748B; text-transform: uppercase; }
    .kpi .val { font-size: 11pt; font-weight: 700; color: #0F172A; }
    .chart-box { margin: 8px 0; text-align: center; }
    .chart-box img { max-width: 100%; border: 1px solid #E2E8F0; border-radius: 6px; }
    .small { font-size: 8pt; color: #475569; }
    """

    parts: list[str] = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<style>{css}</style></head><body>",
        "<div class='cover'>",
        f"<span class='badge'>{_esc(t('app.title', lang))} • v{_esc(report.pipeline_version)}</span>",
        f"<h1>{_esc(m.title)}</h1>",
        f"<div class='sub'>{_esc(t('app.subtitle', lang))} • Generated {_esc(gen_ts)}</div>",
        f"<div class='small' style='color:#94A3B8;'>Format: {_esc(m.format.upper())} | Duration: {m.duration_sec:.2f}s | {m.sample_rate:,} Hz | Channels: {m.channels} | Profile: {_esc(report.execution_profile)}</div>",
        "</div>",
        f"<div class='disclaimer'><strong>Educational Disclaimer ({_esc(lang.upper())}):</strong> {_esc(disclaimer)}<br/>{_esc(t('phase7.disclaimer', lang))}</div>",
    ]

    if "overview" in secs:
        bpm_txt = f"{report.rhythm.bpm:.1f} BPM" if report.rhythm.bpm is not None else "N/A"
        parts.append(f"<h2>1. {_esc(t('nav.dashboard', lang))} & Executive Summary</h2>")
        parts.append(
            "<div class='kpi-grid'>"
            f"<div class='kpi'><div class='lbl'>Duration</div><div class='val'>{m.duration_sec:.2f} s</div></div>"
            f"<div class='kpi'><div class='lbl'>Tempo</div><div class='val'>{_esc(bpm_txt)}</div></div>"
            f"<div class='kpi'><div class='lbl'>Key</div><div class='val'>{_esc(report.pitch.estimated_key)}</div></div>"
            f"<div class='kpi'><div class='lbl'>Technical Quality</div><div class='val'>{report.quality.technical_quality_index:.1f} / 100</div></div>"
            "</div>"
        )
        parts.append(
            "<table><tr><th>Field</th><th>Value</th><th>Field</th><th>Value</th></tr>"
            f"<tr><td>Song ID</td><td>{_esc(m.song_id)}</td><td>SHA-256</td><td>{_esc(m.sha256[:24])}...</td></tr>"
            f"<tr><td>Original File</td><td>{_esc(m.original_filename)}</td><td>Codec / Decoder</td><td>{_esc(m.codec or 'N/A')} / {_esc(m.decoder_used)}</td></tr>"
            f"<tr><td>Size</td><td>{m.file_size_bytes:,} bytes</td><td>Analysis Created</td><td>{_esc(report.created_at)}</td></tr>"
            "</table>"
        )

    if "signal" in secs:
        s = report.signal
        parts.append(f"<h2>2. {_esc(t('nav.audio_analysis', lang))} — Signal & Frequency</h2>")
        parts.append(
            "<table><tr><th>RMS Mean</th><th>Spectral Centroid</th><th>Bandwidth</th><th>Rolloff</th><th>ZCR</th></tr>"
            f"<tr><td>{s.rms_mean:.5f}</td><td>{s.spectral_centroid_mean_hz:.1f} Hz</td><td>{s.spectral_bandwidth_mean_hz:.1f} Hz</td><td>{s.spectral_rolloff_mean_hz:.1f} Hz</td><td>{s.zcr_mean:.5f}</td></tr>"
            "</table>"
        )
        if s.dominant_frequencies:
            df_rows = "".join(
                f"<tr><td>{float(item.get('frequency_hz', 0.0)):.2f} Hz</td><td>{float(item.get('magnitude_db', 0.0)):.2f} dB</td></tr>"
                for item in s.dominant_frequencies[:5]
            )
            parts.append(f"<table><tr><th>Dominant Peak Frequency</th><th>Magnitude (dB)</th></tr>{df_rows}</table>")
        if "waveform" in charts:
            parts.append(f"<div class='chart-box'><img src='data:image/png;base64,{charts['waveform']}'/></div>")
        if "spectrogram" in charts:
            parts.append(f"<div class='chart-box'><img src='data:image/png;base64,{charts['spectrogram']}'/></div>")

    if "rhythm" in secs:
        r = report.rhythm
        p = report.pitch
        parts.append("<h2>3. Rhythm, Tempo & Pitch Summary</h2>")
        parts.append(
            "<table><tr><th>BPM</th><th>Tempo Stability</th><th>Beats</th><th>Onsets</th><th>F0 Median</th><th>Key</th></tr>"
            f"<tr><td>{r.bpm if r.bpm is not None else 'Unable to determine'}</td><td>{_esc(r.stability_label)}</td>"
            f"<td>{r.beat_count}</td><td>{len(r.onset_times_sec)}</td>"
            f"<td>{f'{p.f0_median_hz:.2f} Hz' if p.f0_median_hz else 'N/A'}</td><td>{_esc(p.estimated_key)}</td></tr></table>"
        )

    if "mood_genre" in secs and (report.mood.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL} or report.genre.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}):
        parts.append(f"<h2>4. {_esc(t('nav.mood_genre', lang))} (Uncalibrated Model Scores)</h2>")
        parts.append(
            "<table><tr><th>Category</th><th>Status</th><th>Predictions</th></tr>"
            f"<tr><td>Acoustic Mood</td><td>{_esc(report.mood.display_status)}</td><td>{_esc(', '.join(report.mood.top_moods) or 'None')}</td></tr>"
            f"<tr><td>Genre</td><td>{_esc(report.genre.display_status)}</td><td>{_esc(', '.join(report.genre.predicted_genres) or 'None')}</td></tr>"
            "</table>"
        )

    if "instruments" in secs and report.instruments.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        inst_rows = "".join(
            f"<tr><td>{_esc(i.label)}</td><td>{_esc(i.family)}</td><td>{i.score:.4f}</td><td>{_esc(i.support_tier)}</td></tr>"
            for i in report.instruments.predicted_instruments[:12]
        )
        parts.append(f"<h2>5. {_esc(t('nav.instruments', lang))}</h2>")
        parts.append(f"<table><tr><th>Instrument</th><th>Family</th><th>Model Score</th><th>Support Tier</th></tr>{inst_rows or '<tr><td colspan=4>None detected above threshold</td></tr>'}</table>")

    if "vocals" in secs and report.vocal_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        v = report.vocal_intelligence
        parts.append(f"<h2>6. {_esc(t('nav.vocals', lang))} & Source Separation</h2>")
        parts.append(
            "<table><tr><th>Vocal Source</th><th>Activity Ratio</th><th>Median F0</th><th>Range (Semitones)</th><th>Vibrato Rate / Extent</th></tr>"
            f"<tr><td>{_esc(v.input_source)}</td><td>{v.vocal_activity_ratio:.2%}</td>"
            f"<td>{f'{v.f0_median_hz:.2f} Hz' if v.f0_median_hz else 'N/A'}</td>"
            f"<td>{v.vocal_range_semitones or 'N/A'}</td>"
            f"<td>{v.vibrato_rate_hz or 'N/A'} Hz / {v.vibrato_extent_cents or 'N/A'} cents</td></tr></table>"
        )

    if "autotune" in secs and report.autotune.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        a = report.autotune
        parts.append("<h2>7. Experimental Pitch-Correction Evidence</h2>")
        parts.append(
            "<table><tr><th>Evidence Category</th><th>Heuristic Score (Uncalibrated)</th><th>Limitation</th></tr>"
            f"<tr><td>{_esc(a.evidence_category)}</td><td>{a.experimental_heuristic_score if a.experimental_heuristic_score is not None else 'N/A'}</td>"
            f"<td>Does not attribute commercial plugins or software.</td></tr></table>"
        )

    if "raag" in secs and report.raag_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        rg = report.raag_intelligence
        cand = rg.primary_candidate
        parts.append(f"<h2>8. {_esc(t('nav.raag', lang))} (Experimental Reference Match)</h2>")
        parts.append(
            "<table><tr><th>Status</th><th>Tonic (Sa)</th><th>Primary Candidate</th><th>Tradition</th><th>Supervised Status</th></tr>"
            f"<tr><td>{_esc(rg.display_status)}</td><td>{rg.tonic.estimated_tonic_hz or 'N/A'} Hz (rel={rg.tonic.reliability_score:.2f})</td>"
            f"<td>{_esc(cand.name_en if cand else 'None')}</td><td>{_esc(cand.tradition if cand else 'N/A')}</td>"
            f"<td>{_esc(rg.supervised_classifier_status)}</td></tr></table>"
        )
        if rg.segments:
            seg_rows = "".join(
                f"<tr><td>{sg.start_sec:.1f}–{sg.end_sec:.1f}s</td><td>{_esc(sg.primary_candidate)}</td><td>{_esc(sg.tradition)}</td><td>{f'{sg.score:.3f}' if sg.score is not None else 'N/A'}</td></tr>"
                for sg in rg.segments[:12]
            )
            parts.append(f"<table><tr><th>Window</th><th>Candidate</th><th>Tradition</th><th>Match Score</th></tr>{seg_rows}</table>")

    if include_lyrics and "lyrics" in secs and (report.lyrics_transcription.active_segments or report.language_detection.segments):
        lyr = report.lyrics_transcription
        tr = report.lyrics_translation
        parts.append(f"<h2>9. {_esc(t('nav.lyrics', lang))}</h2>")
        parts.append(
            f"<p class='small'>Detected Language: <strong>{_esc(report.language_detection.primary_language_name)}</strong> "
            f"| Sentiment: <strong>{_esc(report.lyrical_sentiment.overall_label)}</strong> "
            f"| Edited by User: {'Yes' if lyr.has_user_edits else 'No'}</p>"
        )
        if lyr.active_segments:
            l_rows = "".join(
                f"<tr><td>{s.start_sec:.2f}–{s.end_sec:.2f}s</td><td>{_esc(s.language)}</td><td>{_esc(s.text)}</td></tr>"
                for s in lyr.active_segments[:40]
            )
            parts.append(f"<table><tr><th>Time</th><th>Lang</th><th>Lyrics Segment</th></tr>{l_rows}</table>")
        if tr.segments:
            t_rows = "".join(
                f"<tr><td>{s.start_sec:.2f}–{s.end_sec:.2f}s</td><td>{_esc(s.source_language)} → {_esc(s.target_language)}</td><td>{_esc(s.translated_text)}</td></tr>"
                for s in tr.segments[:40]
            )
            parts.append(f"<table><tr><th>Time</th><th>Pair</th><th>Translated Text ({_esc(tr.model_name)})</th></tr>{t_rows}</table>")

    if "quality" in secs:
        q = report.quality
        parts.append("<h2>10. Technical Audio Quality</h2>")
        parts.append(
            "<table><tr><th>LUFS (BS.1770-4)</th><th>Peak dBFS</th><th>Dynamic Range</th><th>Clipping</th><th>Silence Ratio</th><th>Stereo Balance</th></tr>"
            f"<tr><td>{q.lufs_integrated if q.lufs_integrated is not None else 'N/A'} LUFS</td><td>{q.peak_dbfs:.2f} dBFS</td>"
            f"<td>{q.dynamic_range_db:.2f} dB</td><td>{'Yes' if q.clipping_detected else 'No'} ({q.clipped_percentage:.3f}%)</td>"
            f"<td>{q.silence_ratio:.2%}</td><td>{_esc(q.channel_balance_label)}</td></tr></table>"
        )

    if "wellness" in secs and report.wellness_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        w = report.wellness_intelligence
        parts.append(f"<h2>11. {_esc(t('nav.wellness', lang))}</h2>")
        ctx_rows = "".join(
            f"<tr><td>{_esc(c.context)}</td><td>{c.suitability_score:.4f}</td><td>{_esc(c.score_type)}</td><td>{_esc(', '.join(c.research_reference_ids) or '—')}</td></tr>"
            for c in w.listening_contexts[:8]
        )
        parts.append(f"<table><tr><th>Listening Context</th><th>Heuristic Score</th><th>Score Type</th><th>Linked Studies</th></tr>{ctx_rows}</table>")
        if include_research and w.research_associations:
            r_rows = "".join(
                f"<tr><td>{_esc(ev.research_id)}</td><td>{_esc(ev.authors)} ({ev.publication_year or 'N/A'}): {_esc(ev.title)}</td><td>{_esc(ev.effective_evidence_level)}</td><td>{_esc(ev.doi or ev.source_url)}</td></tr>"
                for ev in w.research_associations[:10]
            )
            parts.append(f"<table><tr><th>ID</th><th>Verified Study</th><th>Claim-Specific Tier</th><th>DOI / Link</th></tr>{r_rows}</table>")

    if "provenance" in secs:
        parts.append("<h2>12. Model Provenance & Analysis Limitations</h2>")
        prov_rows = "".join(
            f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>"
            for k, v in (report.model_telemetry or {}).items()
        )
        if prov_rows:
            parts.append(f"<table><tr><th>Telemetry Field</th><th>Value</th></tr>{prov_rows}</table>")
        lims = report.wellness_intelligence.limitations or [
            "Outputs represent computational measurements, uncalibrated model scores, and research citations for educational exploration only."
        ]
        parts.append("<ul>" + "".join(f"<li class='small'>{_esc(item)}</li>" for item in lims[:8]) + "</ul>")

    parts.append("</body></html>")
    return "".join(parts)


def _write_pdf_via_subprocess(html_str: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "report.html"
        pdf_path = Path(tmpdir) / "report.pdf"
        html_path.write_text(html_str, encoding="utf-8")
        env = {**os.environ}
        if Path("/opt/homebrew/lib").exists():
            cur = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            env["DYLD_FALLBACK_LIBRARY_PATH"] = f"/opt/homebrew/lib:{cur}".strip(":")
        subprocess.run(
            [sys.executable, "-m", "reports.pdf_exporter", str(html_path), str(pdf_path)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return pdf_path.read_bytes()


def generate_pdf_report(
    report: AnalysisReport,
    ui_language: str = "en",
    include_sections: Optional[list[str]] = None,
    include_lyrics: bool = True,
    include_research: bool = True,
) -> bytes:
    """Compile PDF bytes via WeasyPrint (Pango+HarfBuzz). Uses clean macOS fallback if dyld path needed."""
    html_str = build_report_html(
        report=report,
        ui_language=ui_language,
        include_sections=include_sections,
        include_lyrics=include_lyrics,
        include_research=include_research,
    )
    if (
        sys.platform == "darwin"
        and "/opt/homebrew/lib" not in os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        and Path("/opt/homebrew/lib/libgobject-2.0.0.dylib").exists()
    ):
        return _write_pdf_via_subprocess(html_str)

    try:
        import weasyprint

        return weasyprint.HTML(string=html_str).write_pdf()
    except OSError:
        return _write_pdf_via_subprocess(html_str)


def _cli() -> int:
    if len(sys.argv) != 3:
        return 2
    import weasyprint

    html_in = Path(sys.argv[1]).read_text(encoding="utf-8")
    pdf_bytes = weasyprint.HTML(string=html_in).write_pdf()
    Path(sys.argv[2]).write_bytes(pdf_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
