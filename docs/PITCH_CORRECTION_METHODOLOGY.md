# Experimental Pitch-Correction Evidence Methodology

> **Important Scientific & Product Boundary:** [engines/autotune_analysis.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/autotune_analysis.py) is an **experimental research estimator**. It never claims to prove that a specific commercial plugin (e.g., Auto-Tune, Melodyne) or software was used, and it never reports uncalibrated scores as calibrated probabilities.

## 1. Pre-Conditions & Quality Gates
1. **Isolated Vocal Stem Required:** Refuses estimation (`Unable to determine`) when run on an unseparated full mix (`full_mix_fallback`).
2. **Minimum Voiced Duration:** Requires at least **`1.5 s`** (`>= 25` reliable frames) of `pYIN` voiced vocals (`voiced_prob >= 0.45`, RMS `> -48 dBFS`).
3. **Bleed / Reliability Gate:** If vocal-to-accompaniment ratio `< -12.0 dB` AND mean voicing reliability `< 0.52`, returns `Unable to determine`.

## 2. Mathematical Feature Definitions
Let $f_0(t)$ be reliable voiced fundamental frequency frames in Hz. Continuous MIDI pitch is:
$$m(t) = 69 + 12 \log_2\left(\frac{f_0(t)}{440}\right)$$
Deviation in cents from the nearest 12-tone equal-tempered semitone target $\text{round}(m(t))$ is:
$$\Delta c(t) = 100 \cdot \big(m(t) - \text{round}(m(t))\big)$$

Measured indicators combined in the multi-indicator heuristic:
1. **12-TET Grid Proximity:** `near_12tet_grid_ratio_12c` = fraction of voiced frames with $|\Delta c(t)| \le 12$ cents, plus `mean_abs_cent_deviation`.
2. **Sustained-Note Stabilization:** Contiguous voiced segments $\ge 0.22\text{ s}$ with consecutive step changes $\le 65$ cents. Measures `median_sustained_pitch_std_cents` and `stabilized_segment_ratio` (segments with $\sigma \le 11$ cents).
3. **Abrupt Quantized Transitions:** Shifts $\ge 80$ cents occurring within $\le 60\text{ ms}$ where the destination pitch immediately settles within $\le 18$ cents.
4. **Vibrato Damping Indicator:** Whether sustained segments lack measurable `3.5–8.5 Hz` periodic modulation.

## 3. Evidence Categories & Policy Gate
- **`Strong evidence of pitch correction`:** **Gated OFF** (`allow_calibrated_strong_evidence=False`) until validated on an independent labelled benchmark. Heuristic thresholds alone never enable this category.
- **`Possible evidence of pitch correction`:** Returned only when `>= 2` independent indicators align (`experimental_heuristic_score >= 0.52`).
- **`No strong evidence detected`:** Insufficient multi-indicator evidence (explicitly states this does not prove absence of editing).
- **`Unable to determine`:** Insufficient vocal duration, full-mix input, silence, noise, or excessive bleed/uncertainty.
