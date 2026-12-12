# Pitch-Correction Evidence Validation Plan (Future Benchmark)

## Why Independent Validation is Required
Synthetic signals (stepped MIDI tones, smooth glides, synthetic vibrato) verify mathematical correctness of feature extractors (`near_12tet_grid_ratio_12c`, `stabilized_segment_ratio`, `abrupt_quantized_transitions`, vibrato FFT), **not** real-world classification accuracy.

## Planned Labelled Corpus Design
To calibrate probabilities and potentially unlock the `Strong evidence of pitch correction` category in a future release, evaluation must include three cleanly separated recording classes with artist/session-disjoint splits:
1. **Natural Uncorrected Vocals (Hard Negatives):**
   - Classically trained Hindustani, Carnatic, Western classical, and pop singers performing sustained notes without pitch correction.
   - Singers with steady natural intonation and minimal vibrato, plus expressive pitch-glides (`meend`, `gamaka`) and wide vibrato.
2. **Manually Corrected Vocals:**
   - Studio tracks edited manually (note-by-note graphical pitch adjustment / timing comping) with varying degrees of natural micro-pitch retention.
3. **Automatically Corrected Vocals:**
   - Tracks processed with varying retune speeds (subtle natural correction vs. hard-quantized effect) across both clean studio vocal stems and source-separated mixes (`HDemucs` stem outputs) to quantify source-separation artifact false positives.

## Target Evaluation Metrics
- Per-category Precision, Recall, Macro-F1 across the 4 evidence categories.
- False-Positive Rate specifically on **natural trained singers** and **source-separated mixes** (`vocal-to-accompaniment < -6 dB`).
- Calibration error (ECE / reliability diagram) before ever reporting calibrated probabilities.
