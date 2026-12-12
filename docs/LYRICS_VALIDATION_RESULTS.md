# Phase 6 Lyrics, Language Detection & Translation Validation Results

## 1. Text Normalization & Scoring Methodology
Implemented in [engines/lyrics_extraction.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/lyrics_extraction.py) (`normalize_text_for_scoring`, `compute_wer_cer`):
1. Applies **Unicode NFC normalization** (`unicodedata.normalize("NFC", text)`) so decomposed Devanagari/Gujarati vowel signs (`matras`) and `anusvara`/`chandrabindu` sequences normalize consistently before scoring.
2. Replaces ASCII punctuation and Devanagari sentence delimiters (`।`, `॥`) with whitespace while retaining Indic combining marks.
3. Lowercases Latin characters and computes Levenshtein **Word Error Rate (WER)** and space-stripped **Character Error Rate (CER)**.

## 2. Spoken-Language Verification Results (Genuine Model Inference)

| Language & Audio Fixture | Model Used | Detected Lang (Prob) | Reference vs. Hypothesis Outcome | WER | CER |
| --- | --- | --- | --- | --- | --- |
| **English (`en_sam.wav`, `en_US`)** | `faster-whisper-small` (`int8`) | `en` (`0.9957`) | Exact transcription (`The morning sun rises quietly over the calm river while music plays softly.`) | **0.0000** | **0.0000** |
| **English (`en_sam.wav`, `en_US`)** | `faster-whisper-base` (`int8`) | `en` (`0.9980`) | Exact transcription | **0.0000** | **0.0000** |
| **Hindi (`hi_lekha.wav`, `hi_IN`)** | `faster-whisper-small` (`int8`) | `hi` (`0.8569`) | Devanagari (`यह सुभेक का संगीत हमारे मन को शानती और खोशी देता है`) | **0.2500** | **0.1538** |
| **Hindi (`hi_lekha.wav`, `hi_IN`)** | `faster-whisper-base` (`int8`) | `hi` (`0.9439`) | Emitted Urdu/Arabic script despite `hi` audio LID (`یا سبے...`) — demonstrates why `small` is recommended for Devanagari | **1.0000** | **1.0000** |
| **Gujarati (`gu_0.wav`, OpenSLR SLR78)** | `ukta-app/whisper-gujarati-ct2` (`gu`) | `gu` (`1.0000`) | Native Gujarati script, drifted on rare proper noun (`અરવલ`) | **1.3750** | **0.9744** |
| **Gujarati (`gu_1.wav`, OpenSLR SLR78)** | `ukta-app/whisper-gujarati-ct2` (`gu`) | `gu` (`1.0000`) | Native Gujarati script (`ગામમાં મુખ્યત્વે...` vs compound term `કમ્પાઉન્ડ`) | **1.0000** | **0.8841** |
| **Gujarati (`gu_2.wav`, OpenSLR SLR78)** | `ukta-app/whisper-gujarati-ct2` (`gu`) | `gu` (`1.0000`) | Accurate Gujarati phrase (`એક સમયે આને મગની એક પ્રજાતિ ગણવામાં આવતી હતી`) | **0.3000** | **0.0789** |
| **Mixed EN + HI Concatenated Audio** | `faster-whisper-small` (`auto`) | `English + Mixed (HI)` (`50.55%` EN / `49.45%` HI) | Pause-segmented decoding recovered both `[0.0–3.68s] (en)` and `[5.22–8.82s] (hi)` cleanly | N/A | N/A |
| **Voice + Stereo Chord Mix -> HDemucs Vocal Stem -> ASR** | `HDemucs` + `faster-whisper-small` | `en` | Isolated vocal stem decoded accurately (`0.0000` WER / `0.0000` CER) | **0.0000** | **0.0000** |

## 3. Sung-Vocal Evaluation Limitation (Explicit Blocker)
- While spoken speech + synthetic accompaniment + neural stem separation tests passed cleanly, **no appropriately licensed multi-lingual (English / Hindi / Gujarati) sung-vocal ground-truth lyrics dataset** (e.g. JamendoLyrics / MUSDB-Lyrics equivalents for Hindi/Gujarati) is bundled or available locally.
- Consequently, real-world sung-vocal WER/CER under melisma, vibrato, chorus doubling, and commercial mix mastering is **not fabricated** and remains explicitly pending a ground-truth sung-lyric evaluation dataset.

## 4. Direct Translation & Sentiment Verification (Re-Audited in Phase 7)
- **Manual Language Override Transparency (Phase 7 Audit):** When the user manually selects a song language (`language_hint != "auto"`), `extract_lyrics` logs `language_selection_mode = "manual_forced"` and sets `language_probability = None` so a forced prior (`1.0`) is never displayed as empirical recognition probability.
- **Gujarati Experimental Status:** Gujarati ASR (`gu` / `gujarati-ct2`) emits an explicit experimental/limited-quality banner reflecting observed `7.89%–97.44%` spoken CER (singing unvalidated), and XLM-RoBERTa Gujarati sentiment explicitly flags zero-shot cross-lingual transfer uncertainty.
- **CT2 NLLB-200 (`JustFrederik/nllb-200-distilled-600M-ct2-int8`):** Verified coherent zero-pivot outputs across all **6 pairs** (`en->hi`, `en->gu`, `hi->en`, `hi->gu`, `gu->en`, `gu->hi`); can be disabled cleanly at runtime via `ALLOW_NONCOMMERCIAL_MODELS=false`.
- **XLM-RoBERTa Sentiment (`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`):** Verified positive vs. negative polarity discrimination (`0.864–0.987`) on English, Hindi Devanagari, and experimental zero-shot Gujarati script inputs, plus `Mixed` polarity aggregation across contrasting segments.
