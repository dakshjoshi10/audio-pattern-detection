# Vocal Intelligence & Pitch Analysis

## Overview
Phase 4 adds dedicated vocal activity, fundamental frequency (`F0`), vibrato, loudness, balance, and segment-level vocal analysis in [engines/vocal_analysis.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/vocal_analysis.py), presented in the upgraded [pages/vocal_intelligence.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/pages/vocal_intelligence.py).

## Input Modes
1. **Isolated Vocal Stem (`isolated_vocal_stem`):** Primary mode when HDemucs source separation is enabled. Computes vocal-to-accompaniment RMS ratio (`dB`) against the summed instrumental stem (`drums + bass + other`).
2. **Full-Mix Fallback (`full_mix_fallback`):** Used when source separation is disabled (such as in the Lightweight Cloud Profile) or unavailable. Explicitly labeled as `Partial (Full-Mix Fallback)` and excluded from Auto-Tune pitch-correction evidence estimation.

## Extracted Measurements vs. Experimental Interpretations

| Feature | Method / Definition | Classification |
| --- | --- | --- |
| Vocal activity ratio & voiced/unvoiced duration | RMS frames > `-48 dBFS` & `librosa.pyin` voiced probability `>= 0.45` | Measured DSP feature |
| Median, P10, P90 & robust F0 range | 5th–95th percentile of reliable voiced `pYIN` F0 frames (`C2`–`C7`), converted to semitones, octaves, and nearest musical notes | Measured DSP feature |
| Pitch stability & transition rate | Frame-to-frame cent delta std dev (filtering octave jumps `>= 700c`) and rate of shifts `>= 50c` per second | Measured DSP feature |
| Vocal RMS dBFS & LUFS | Un-normalized isolated vocal RMS & ITU-R BS.1770-4 (`pyloudnorm`) | Measured DSP feature |
| Vocal-to-accompaniment ratio | `20 * log10(rms_vocal / rms_instrumental)` | Measured stem balance |
| Periodic vibrato rate & extent | Savitzky/median detrended cent curve FFT in `3.5–8.5 Hz` on voiced runs `>= 0.45s` (`prominence >= 0.14`, extent `2*sqrt(2)*RMS_cents`) | Experimental acoustic measurement |
| Vocal clarity index | Mean `pYIN` voicing probability over active frames | Experimental indicator (not perceptual MOS) |
| Silence / breath-like ratio | Unvoiced low-energy gaps (`<= -45 dBFS` or low-RMS elevated ZCR) | Experimental heuristic |

## Strict Boundaries & Unsupported Capabilities
- **No voice-type, demographic, or health inference:** Pitch range never labels a singer's voice type (soprano/alto/tenor/bass), identity, gender, age, or vocal health.
- **No independent lead vs. backing vocal separation:** HDemucs outputs a single combined `vocals` stem; lead vocals and backing harmonies cannot be separated independently.
