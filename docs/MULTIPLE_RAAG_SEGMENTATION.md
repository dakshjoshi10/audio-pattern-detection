# Experimental Multiple-Raag Temporal Segmentation

Implementation: [engines/raag_segmentation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/raag_segmentation.py)

## 1. Purpose
Medleys (*Ragamalika*), multi-stage Hindustani recitals, or devotional suites can transition between different Raags over time. Conversely, ordinary melodic modulation within a single Raag (e.g., moving to the upper octave or resting briefly on *Pancham*) should not trigger spurious Raag changes.

## 2. Algorithm
1. **Sliding Context Windows:** Analyzes overlapping melodic windows (`window_sec=20.0`, `hop_sec=10.0` default; configurable in `AnalysisOptions` and the UI) reusing the already-extracted F0 contour and tonic Sa—never re-running separation or redundant pitch extraction.
2. **Per-Window Rejection:** Windows with `< 4` Swara events or failing open-set checks remain `insufficient_melodic_evidence` or `unknown_raag_or_non_raag`—never forced into a Raag label.
3. **Temporal Merging & Minimum Segment Duration (`min_segment_sec=15.0`):** Adjacent windows sharing the same top candidate (or identical unknown state) merge smoothly; isolated transient single-window flips shorter than `min_segment_sec` are absorbed or damped rather than treated as definitive Raag switches.
4. **Possible Transition Markers (`RaagTransitionMarker`):** Proposed **only** when both adjacent merged segments reach sustained duration with distinct recognized candidates.

## 3. Limitations
- Labelled multi-Raag concert recordings (*Ragamalika* / modulated concerts) are not yet available in the test corpus; therefore transition timestamps and HMM-style boundary smoothing remain explicitly marked **experimental**.
- Tempo variations or unaccompanied percussion solos (*Tabla* / *Thani Avarthanam* interludes) appropriately appear as `insufficient_melodic_evidence` gaps in the timeline.
