# Professional PDF, Excel & Multi-Format Report Generation

## 1. HarfBuzz Indic-Shaped PDF Reports ([reports/pdf_exporter.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/reports/pdf_exporter.py))
- Built on **WeasyPrint 70.0** (`BSD-3-Clause`) using **Pango + HarfBuzz + Cairo** so English, Hindi (**Devanagari**), and Gujarati scripts render authentic GSUB/GPOS conjuncts and vowel signs (`ि`, `ક્ષ`, `જ્ઞ`, etc.), verified visually on Apple Silicon using `pypdfium2` page renders.
- Embeds real waveform & log-spectrogram PNG visuals rendered via Pillow purely from computed `SignalAnalysisResult` arrays (never placeholder charts).
- Includes `@page` running headers/footers, page numbers (`Page X of Y`), configurable sections, toggleable lyrics/citations, only available modules, model provenance, analysis limitations, and the mandatory non-medical educational disclaimer.

## 2. Multi-Worksheet Excel Reports ([reports/excel_exporter.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/reports/excel_exporter.py))
- Built via **OpenPyXL 3.1.5** (`MIT`), generating up to 18 structured worksheets (`Overview`, `Audio Metadata`, `Signal Features`, `Rhythm and Tempo`, `Mood and Genre`, `Instruments`, `Vocal Intelligence`, `Pitch Correction`, `Raag Candidates`, `Swara Analysis`, `Raag Segments`, `Lyrics`, `Translations`, `Audio Quality`, `Wellness Research`, `Research References`, `Model Provenance`, `Limitations`) dynamically for available data only, plus consolidated `generate_batch_excel_report(...)` batch workbooks.
- Includes frozen headers, auto-filters, OpenPyXL bar charts, zero VBA macros, full UTF-8 Indic preservation, and spreadsheet formula-injection neutralization (`'=` prefixing).
