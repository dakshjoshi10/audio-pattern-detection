"""Phase 7 Internal Evidence Classification & Claim-Specific Appraisal Engine.

Defines the 4 internal evidence tiers (Level A–D) cleanly separated from clinical guidelines:
- Level A — Clinical research evidence
- Level B — Preliminary research
- Level C — Traditional association
- Level D — Insufficient evidence

Critically, grades the *specific association/claim* (considering study design, sample size,
bias/GRADE certainty, population, intervention type such as therapist-led music therapy vs.
passive listening, and direct relevance) rather than blindly promoting peer-reviewed papers.
"""

from __future__ import annotations

from typing import Any, Optional

LEVEL_A = "Level A — Clinical research evidence"
LEVEL_B = "Level B — Preliminary research"
LEVEL_C = "Level C — Traditional association"
LEVEL_D = "Level D — Insufficient evidence"

VALID_EVIDENCE_LEVELS: tuple[str, ...] = (LEVEL_A, LEVEL_B, LEVEL_C, LEVEL_D)


def get_evidence_taxonomy_definitions() -> list[dict[str, str]]:
    """Return project-internal evidence grading tier definitions (not a clinical guideline)."""
    return [
        {
            "level": LEVEL_A,
            "criteria": "Systematic reviews/meta-analyses or well-powered RCTs matching target population and intervention with transparent bias appraisal.",
            "guardrail": "Must not generalize therapist-delivered clinical therapy or surgical hospital care directly to passive home listening cures.",
        },
        {
            "level": LEVEL_B,
            "criteria": "Pilot RCTs, small-N trials (<80), single-group pre-post designs, cross-sectional surveys, or mechanistic neuroimaging syntheses.",
            "guardrail": "Clearly discloses small sample size, unblinded/VR confounds, or observational correlation limits.",
        },
        {
            "level": LEVEL_C,
            "criteria": "Historical, cultural, or musicological traditions (e.g., Hindustani Prahar time theory or Carnatic Bhava).",
            "guardrail": "Never upgraded automatically to clinical or scientific proof.",
        },
        {
            "level": LEVEL_D,
            "criteria": "No adequate verified study exists for the association, or systematic meta-analyses found null or very-low-certainty effects.",
            "guardrail": "Explicitly displays 'Insufficient verified research evidence'; prohibits therapeutic claims.",
        },
    ]


def evaluate_claim_evidence(
    record: dict[str, Any],
    requested_context: Optional[str] = None,
    clinical_claim_requested: bool = False,
) -> dict[str, Any]:
    """Grade the evidence of a curated study *relative to a specific listening context or claim*.

    Prevents automatic Level A assignment merely because a paper is peer-reviewed:
    - Clinical disease-treatment claims on passive listening downgrade to Level D.
    - Therapist-led music therapy studies (e.g. R02) downgrade to Level D when applied to
      unsupervised everyday song playback.
    - Null/very-low-certainty meta-analyses (e.g. R03, R08, R15) remain Level D.
    """
    base_cat = str(record.get("evidence_category") or LEVEL_D)
    ref_id = str(record.get("id") or "")
    design = str(record.get("study_design") or "").lower()
    sample_n = record.get("sample_size")
    applicable = [c.lower() for c in record.get("applicable_contexts", [])]

    if base_cat not in VALID_EVIDENCE_LEVELS:
        base_cat = LEVEL_D

    # Never upgrade Traditional associations into Level A/B research
    if "traditional" in base_cat.lower() or ref_id.startswith("TRAD_"):
        return {
            "effective_level": LEVEL_C,
            "base_study_level": LEVEL_C,
            "rationale": "Cultural/musicological tradition only; not empirical scientific or clinical proof.",
            "downgraded": False,
        }

    # If caller asks whether a general song cures/treats a clinical condition -> always Level D here
    if clinical_claim_requested:
        return {
            "effective_level": LEVEL_D,
            "base_study_level": base_cat,
            "rationale": "Everyday music analysis outputs never substantiate disease-treatment or clinical cure claims.",
            "downgraded": True,
        }

    # Null / Very-low GRADE reviews stay Level D
    if base_cat == LEVEL_D:
        return {
            "effective_level": LEVEL_D,
            "base_study_level": LEVEL_D,
            "rationale": str(record.get("limitations") or "Pooled meta-analysis reported null or very-low-certainty results."),
            "downgraded": False,
        }

    # Check intervention mismatch: therapist-delivered music therapy (R02) != passive listening app
    interv = str(record.get("intervention") or "").lower()
    if "trained music therapist" in interv or "music therapist" in str(record.get("population") or "").lower() or ref_id == "R02":
        return {
            "effective_level": LEVEL_D,
            "base_study_level": base_cat,
            "rationale": (
                "Source study evaluates credentialed therapist-delivered clinical music therapy (Level A in clinic), "
                "which does NOT generalize to passive everyday song playback (Level D for app listening)."
            ),
            "downgraded": True,
        }

    # Check context mismatch: e.g. Surgical inpatient trials applied to Meditation/Work/Study -> downgrade
    if requested_context:
        req_low = requested_context.strip().lower()
        if applicable and req_low not in applicable and req_low not in {"general", "all"}:
            return {
                "effective_level": LEVEL_D,
                "base_study_level": base_cat,
                "rationale": (
                    f"Study population/protocol does not directly cover listening context '{requested_context}'; "
                    "insufficient direct evidence for this transfer."
                ),
                "downgraded": True,
            }

    # Enforce Level B cap if sample size is small (<80) or non-RCT exploratory/observational design
    is_meta = "meta-anal" in design or "systematic review" in design or "cochrane" in design
    if base_cat == LEVEL_A and not is_meta and (sample_n is not None and int(sample_n) < 80):
        return {
            "effective_level": LEVEL_B,
            "base_study_level": base_cat,
            "rationale": f"Downgraded from Level A due to small sample size (n={sample_n}).",
            "downgraded": True,
        }

    return {
        "effective_level": base_cat,
        "base_study_level": base_cat,
        "rationale": str(record.get("applicability_restrictions") or record.get("limitations") or "Evaluated against study scope and design."),
        "downgraded": False,
    }
