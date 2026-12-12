# Tonic (Sa / Shadja) Estimation Methodology

Implementation: [engines/tonic_estimation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/tonic_estimation.py)

## 1. Design Rationale & License Hygiene
In Hindustani and Carnatic art music, absolute pitch varies by performer, instrument, and concert (e.g., male vocal ~C#3–D3, female vocal ~G#3–B3, instrumental sitar/violin/bansuri ~C#3–E3). All meaningful melodic analysis therefore depends on estimating the performer's **Tonic (Sa)**.

We evaluated `essentia` (`TonicIndianArtMusic`) and `compiam` during research; both are licensed under **AGPL-3.0-or-later**. To maintain BSD/MIT/ISC license compatibility across our educational repository, we implemented a clean multi-cue tonic estimator inspired by Gulati, Salamon & Serra using Librosa/NumPy/SciPy:

1. **Multi-Octave Harmonic Summation CQT Salience:**
   - Resamples or analyzes mono audio via Librosa CQT at `60 bins/octave` (20-cent microtonal resolution) across 4 octaves starting from `C2`.
   - Applies harmonic summation across the first 4 harmonics (`h = 1..4`) with decay weights `[1.0, 0.5, 0.33, 0.25]`.
   - Restricts primary Sa search to realistic performing tonic bands `[90 Hz, 380 Hz]`.
2. **Temporal Drone / Tanpura Constancy:**
   - Measures frame-wise pitch-class persistence and temporal stability (`low variance / high sustained presence`) so a continuous tanpura/shruti box drone reinforces true Sa candidates rather than transient melodic peaks.
3. **Predominant F0 Phrase-Resting Support:**
   - When an extracted `f0_hz` contour (`pYIN`) is supplied, pitch classes occurring frequently in sustained voiced regions reinforce the candidate salience.
4. **Why Not Highest-Count Note or Lowest Frequency Alone?**
   - Many Raags emphasize *Pancham* (`P`, +700c) or *Madhyam* (`M`/`m`) or spend significant duration in the *Mandhra* (lower octave) below Sa. Combining harmonic salience, drone constancy, and multi-candidate ranking avoids naive `argmax(histogram)` failures.

## 2. Manual Override & Output Fields
- Users can supply either `manual_tonic_hz` (exact Hz) or `manual_tonic_note` (e.g., `C#3`, `D3`, `G#3`) via UI controls or `AnalysisOptions`.
- Outputs in `TonicEstimationResult` include:
  - `estimated_tonic_hz`, `note_name`
  - `reliability_score`, `reliability_label`
  - Ranked alternative `candidates` (`TonicCandidate`)
  - `supporting_measurements` and explicit `limitations`
  - `UNABLE_TO_DETERMINE` when audio is silent or unpitched noise.
