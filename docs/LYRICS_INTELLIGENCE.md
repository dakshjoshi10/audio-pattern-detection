# Phase 6: Multilingual Lyrics, Language Detection & Lyrical Intelligence

## 1. Architecture Overview

Phase 6 extends the framework-agnostic `engines/` and `core/` layers cleanly without coupling to Streamlit:

```
Audio (Existing Phase 4 Isolated Vocal Stem OR Original Mix -> 16 kHz Mono)
   │
   ├──▶ engines/lyrics_extraction.py     (Faster-Whisper CTranslate2 int8 + Silence/Instrumental/Loop Hallucination Gates)
   ├──▶ User Manual Lyrics Editor        (Preserves machine_segments intact; edits update active_segments + stale_downstream)
   │
   ├──▶ engines/language_detection.py    (Whisper Acoustic LID + langid + Script/Lexical Differentiation + Mixed Candidates)
   ├──▶ engines/translation.py           (JustFrederik/nllb-200-distilled-600M-ct2-int8: Direct EN <-> HI <-> GU)
   ├──▶ engines/lyrical_sentiment.py     (cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual; isolated from audio mood)
   └──▶ engines/lyrical_themes.py        (14-Theme Multilingual Lexicon Heuristic with segment-ID evidence links)
```

## 2. Independent Language Controls
Three language choices remain strictly orthogonal across UI, backend services, and session state:
1. **Application Interface Language (`ui_language`):** `en`, `hi`, `gu` sidebar switch (never triggers re-transcription or translation).
2. **Song Transcription Language (`lyrics_language`):** `auto` or manual ISO (`en`, `hi`, `gu`, plus any Whisper-supported language).
3. **Translation Target Language (`translation_target_language`):** Independent `en`, `hi`, or `gu` selector in Translation Studio.

## 3. Sequential Heavy-Model Memory Governance
[engines/model_manager.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/model_manager.py) provides `register_cache_cleaner` + `clear_model_cache(exclude_cleaner=...)` across Phase 3 (`AST`/`CLAP`), Phase 4 (`HDemucs`), and Phase 6 (`Whisper`, `CT2 NLLB-200`, `XLM-RoBERTa`). Loading any heavy NLP/ASR engine automatically evicts unrelated cached weights and runs `gc.collect()`, while lightweight runs set `unload_after=True`.

## 4. Security, Privacy & Copyright Safeguards
- Processing defaults to local offline CPU execution (`ALLOW_EXTERNAL_APIS=false`), zero external API uploads.
- Transcripts and translations live inside session-scoped `AnalysisReport` objects (`tmp/sessions/<session_id>`), never shared globally across users, and are deleted alongside song artifacts.
- User-edited text is HTML-escaped via `html.escape()` before UI rendering, and [reports/exporters.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/reports/exporters.py) prefixes spreadsheet formula trigger characters (`=`, `+`, `-`, `@`, `\t`, `\r`) via `_sanitize_csv_cell()` to prevent CSV formula injection.
- Subtitle exporters produce valid UTF-8 `.txt`, timestamped `.txt`, `.srt`, `.vtt`, and `.lrc` preserving Devanagari and Gujarati characters cleanly.
