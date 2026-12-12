# Language Detection & Code-Switching Methodology

Implementation: [engines/language_detection.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/language_detection.py)

## 1. Multi-Cue Language Identification (Never Script Alone)
A critical design rule in Phase 6 is **never assuming Unicode script alone uniquely identifies a language** (for example, Devanagari writes Hindi, Marathi, Nepali, and Sanskrit, while Whisper occasionally emits phonetic Devanagari or Latin for Gujarati).

`analyze_languages()` combines three complementary signals per transcript segment:
1. **Acoustic Whisper LID (`detected_language`, `language_probability`):** Extracted from raw audio spectrograms before decoding.
2. **Statistical Text LID (`langid==1.1.6`, BSD-2-Clause):** Character n-gram Naive Bayes model run on segments with `>= 14` alphabetic characters; preserves any ISO language detected (`fr`, `es`, `mr`, `pa`, `bn`, `ta`, `te`, `ur`, etc.) rather than forcing audio into EN/HI/GU.
3. **Lexical Function-Word Differentiation:** Distinguishes Hindi Devanagari from Marathi Devanagari (`आहे`, `तुम्ही`, etc.) and detects Romanized Hinglish/Gujlish lexical markers in Latin text.

## 2. Mixed-Language & Code-Switching Candidates
- **Inter-Segment Transitions:** Flagged when consecutive segments shift cleanly between distinct languages (e.g., `hi` -> `en`).
- **Intra-Segment Candidates (`is_mixed_candidate=True`):** Flagged when a segment exhibits multiple non-trivial scripts (`>= 4` letters each) or competing English + Hindi/Gujarati stopwords.
- **Explicit Limitation:** Word-level code-switching boundary timestamps are **not** scientifically validated and are explicitly presented strictly as heuristic segment-level candidates.
