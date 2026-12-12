# Lyrical Sentiment & Theme Analysis Methodology

Implementations: [engines/lyrical_sentiment.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/lyrical_sentiment.py), [engines/lyrical_themes.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/lyrical_themes.py)

## 1. Sentiment Model Selection & Empirical Audit

| Candidate | Weight Size | License | Empirical EN / HI / GU Check | Verdict |
| --- | --- | --- | --- | --- |
| **`cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual`** | **`1,060.7 MiB`** (`pytorch_model.bin`) | Check upstream HF model card | **EN+, EN-, HI+, HI-, GU+, GU- all classified accurately** (`0.864–0.987` top class score on test polarity lines) | **SELECTED** |
| `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | `516.2 MiB` | Apache-2.0 | Failed poetic negative sentences (`EN-` predicted positive `0.666`; `GU-` predicted positive `0.556`) | **Rejected after empirical check** |

## 2. Output Contract & Gujarati Fallback Policy
- Outputs `Positive`, `Negative`, `Neutral`, `Mixed` (when contrasting positive & negative segments occur in the same song), or `Unable to determine`.
- Fine-tuned upstream on 8 languages (`ar, en, fr, de, hi, it, sp, pt`); **Gujarati (`gu`)** relies on XLM-RoBERTa's multilingual backbone zero-shot transfer, with an automatic optional fallback to translated English text when a Gujarati segment is ambiguous (`neutral > 0.70`) and fresh English translation exists. This fallback is explicitly flagged (`used_translation_fallback=True`).

## 3. Lyrical Themes (`multilingual_lexicon_heuristic_v1`)
- Matches **14 target themes** (`Love`, `Romance`, `Separation`, `Friendship`, `Hope`, `Motivation`, `Devotion`, `Celebration`, `Nostalgia`, `Sadness`, `Nature`, `Patriotism`, `Spirituality`, `Personal reflection`) across curated English, Hindi (Devanagari + transliterated), and Gujarati tokens.
- Scores are explicitly labelled `uncalibrated_heuristic_keyword_match_score` and trace directly to exact `segment_ids` and matched keywords.

## 4. Strict Interpretive Boundaries
- Lyrical sentiment and lyrical themes describe **textual content only**.
- They remain strictly separate from **Phase 3 acoustic mood**, **Phase 4 vocal measurements**, **Phase 5 Raag identification**, and **Phase 7 wellness research**.
- They never infer the singer's real-life emotions or the listener's mental health.
