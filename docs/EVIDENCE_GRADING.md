# Internal Evidence Classification Methodology

Implemented in [engines/evidence_evaluation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/evidence_evaluation.py).

> **Important Distinction:** These four levels (`Level A`–`Level D`) are **project-internal educational categorizations** designed for honest user presentation in this application. They are **not** a validated clinical guideline (such as GRADE or USPSTF).

## 1. Evidence Tiers
1. **Level A — Clinical research evidence:** Systematic reviews, Cochrane reviews, meta-analyses, or sufficiently powered RCTs (`n >= 80` or pooled review) matching both the intervention mechanism and population scope.
2. **Level B — Preliminary research:** Exploratory or pilot RCTs, small-sample studies (`n < 80`), single-group pre-post trials without controls, observational/cross-sectional surveys, or mechanistic neuroimaging reviews.
3. **Level C — Traditional association:** Cultural, historical, or musicological associations (such as Hindustani Prahar time theory or Carnatic Bhava/Rasa notes). Never automatically promoted to Level A or B scientific proof.
4. **Level D — Insufficient evidence:** Absent verified research for a Raag/context, null pooled meta-analyses (`R03`, `R15`), Very Low GRADE reviews (`R08`), or context/intervention mismatches after claim-specific appraisal.

## 2. Claim-Specific Appraisal Rules (`evaluate_claim_evidence`)
Rather than treating an entire paper as permanently "Level A", `evaluate_claim_evidence(record, requested_context, clinical_claim_requested)` evaluates the **specific claim**:
- **Clinical Cure Guardrail:** Any `clinical_claim_requested=True` check on everyday song analysis downgrades to **Level D**.
- **Therapist-Led Therapy vs. Passive Playback (`R02`):** Studies evaluating credentialed music therapists (`de Witte et al., 2022`) retain `base_study_level = Level A` in clinic but downgrade cleanly to **`effective_level = Level D`** for automated passive listening apps.
- **Null / Very-Low GRADE Reviews (`R03`, `R08`, `R15`):** Stay **Level D** regardless of requested listening context.
- **Context Transfer Guardrail:** Applying hospital/surgical studies (`R05`, `R06`) to unrelated everyday contexts (e.g., `Exercise` or `Study`) downgrades **`effective_level` to Level D** with an explicit transfer mismatch rationale.
- **Sample-Size Cap:** Single studies with `n < 80` (non-meta-analyses) cannot exceed **Level B**.
