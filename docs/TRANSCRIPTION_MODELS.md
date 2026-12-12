# Transcription Model Evaluation & Hallucination Controls

Implementation: [engines/lyrics_extraction.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/lyrics_extraction.py)

## 1. Model Selection & Hardware Compatibility
We evaluated OpenAI Whisper (PyTorch), `faster-whisper` (`ctranslate2` CPU `int8`), and quantized Whisper `large-v3-turbo` on macOS Apple Silicon (ARM64, Python 3.11.15).

| Model / Backend | Weight Footprint | License | Empirical Behavior (EN / HI / GU) | Verdict |
| --- | --- | --- | --- | --- |
| **`Systran/faster-whisper-small`** (`int8`) | **`461.1 MiB`** (`~927 MB` HF cache dir) | MIT | Clean EN (`~0%` WER on spoken clip) & Devanagari HI (`यह सुभेक...`); Gujarati frequently outputs Devanagari/Latin phonetic approximations | **Primary Default (Balanced Local)** |
| **`Systran/faster-whisper-base`** (`int8`) | **`138.5 MiB`** (`~282 MB` cache) | MIT | Clean EN (`0%` WER), but emitted Arabic/Urdu script on Hindi (`HI_lekha`) and Latinized Gujarati | **Lightweight Cloud / Fast Option** |
| **`ukta-app/whisper-gujarati-ct2`** (`int8`) | **`241.3 MiB`** | Apache-2.0 | Emits native **Gujarati script** (`ગુજરાતી લિપિ`); moderate open-speech WER | **Specialized Gujarati Script Option** |
| `Zoont/faster-whisper-large-v3-turbo-int8-ct2` | `780.0 MiB` | MIT | Tested empirically on OpenSLR Gujarati (`GU_0..2`) -> **rejected** due to corrupted Gujarati Unicode token collapse (`ખખણ૨ઉ...`) | **Rejected after empirical check** |
| Vanilla `openai-whisper` (PyTorch FP32) | `~1.5x–3x` higher RAM/latency | MIT | Higher CPU memory overhead vs `ctranslate2 int8` | **Not selected** |

## 2. Robustness & Hallucination Rejection
To prevent fabricating lyrics on silence, instrumental passages, or musical interludes without erasing real songs' repeating choruses:
- **Pre-ASR Audio Gates:** Rejects near-silent audio (`rms < 1e-4`), static sine calibration tones (`flux < 0.04 & flatness < 0.02`), and low-vocal isolated stems (`vocal_activity_ratio < 0.04`).
- **Segment-Level Rejection Criteria:**
  - Empty/non-alphanumeric text or known Whisper outro/caption hallucinations (`"thank you for watching"`, `"subscribe"`, `"amara.org"`, etc.)
  - High `no_speech_prob > 0.72` paired with `avg_logprob < -1.10`
  - Extreme low token log probability (`avg_logprob < -1.65`)
  - Intra-segment degenerate n-gram looping (`>= 4` identical consecutive 1–3 word n-grams or `>= 68%` single-token dominance within a single segment) or extreme `compression_ratio > 2.65` with low `avg_logprob`.
- **Chorus Preservation:** Identical multi-word lines recurring across **separate song timestamps** are tagged `is_repeated_chorus=True` and preserved cleanly.

## 3. Speech vs. Singing Limitations
Whisper models are trained primarily on spoken speech. Sung vocals with melisma, vibrato, pitch shifting, reverberation, backing harmonies, or residual instrumental bleed exhibit substantially higher WER/CER than clean speech benchmarks.
