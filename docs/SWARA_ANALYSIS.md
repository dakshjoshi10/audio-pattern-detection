# Tonic-Relative Swara & Continuous Intonation Analysis

Implementation: [engines/swara_analysis.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/swara_analysis.py)

## 1. Continuous Cents Representation
Expressive intonation in Indian classical music relies on *Shruti* microtonal inflections, *Meend* (glides), *Andolan* (slow oscillations), and *Kan* (grace notes). Rather than quantizing every frame onto a rigid 12-TET piano grid immediately, `analyze_swaras()` computes continuous Sa-relative cents:

$$\text{relative\_cents}(t) = 1200 \cdot \log_2\left(\frac{f_0(t)}{f_{\text{Sa}}}\right)$$

Octave register is preserved in the continuous contour (e.g., `[-1200c, +2400c]`), while octave-folded pitch class (`relative_cents mod 1200`) feeds a **60-bin continuous cent histogram** (20 cents per bin).

## 2. Discrete 12-Swara Mapping
For structured comparison against curated Aroha/Avaroha grammars and Pakads, voiced frames within `±48 cents` of a 12-semitone chromatic degree map to the 12-Swara alphabet:

`S` (0c), `r` (100c), `R` (200c), `g` (300c), `G` (400c), `m` (500c), `M` (600c), `P` (700c), `d` (800c), `D` (900c), `n` (1000c), `N` (1100c).

Note that `cents_to_swara_index()` explicitly leaves pitch glides and inter-swara ornamental transitions unforced (`None`) when outside the `±48c` tolerance.

## 3. Extracted Features & Visual Outputs
- **Note Occupancy & Durations:** Relative time occupancy and total voiced seconds per Swara (`S..N`).
- **Sustained-Note Events:** Contiguous event segmentation tracking start/end timestamps, mean cents, duration, and register.
- **12×12 Note-Transition Matrix:** Row-normalized empirical transition probabilities between consecutive Swara events.
- **Ascending & Descending Digraphs:** Separates ascending (`Δcents > +20c`) vs. descending (`Δcents < -20c`) transitions because Indian classical grammar (e.g., *Bihag*, *Bhimpalasi*, *Desh*, *Khamaj*) frequently forbids ascending notes that appear in descent.
- **Ornamentation Heuristics:** Detects pitch-glide rate (*Meend*-like trajectories), slow oscillatory deviation around sustained targets (*Andolan*-like motion), and short transient grace inflections (*Kan*-like touches) purely as acoustic contour indicators.
- **41-Dimensional ML Feature Vector ([engines/raag_features.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/raag_features.py)):** Tonic-invariant vector (`swara_occ_*`, transition summary, interval distribution, ornamentation density, register spread) ready for supervised models in `training/`.
