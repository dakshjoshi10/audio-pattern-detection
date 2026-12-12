"""Tests verifying Phase 7+ future AI modules never fabricate predictions and expose honest states."""

from __future__ import annotations

from core.schemas import ModuleStatus
from engines.raag_detection import load_seed_raag_catalog
from engines.wellness_engine import load_wellness_research_catalog, run_wellness_lookup


def test_future_modules_return_honest_unconfigured_state():
    res = run_wellness_lookup()
    assert res.status == ModuleStatus.NOT_CONFIGURED
    assert res.display_status in {"Model not configured", "Not yet available"}
    assert res.prediction_labels == []
    assert res.scores == {}
    assert len(res.limitations) >= 1


def test_seed_catalogs_loaded_without_medical_claims():
    raag_cat = load_seed_raag_catalog()
    assert len(raag_cat["hindustani_examples"]) >= 20
    assert len(raag_cat["carnatic_examples"]) >= 20

    wellness_cat = load_wellness_research_catalog()
    statement = wellness_cat["medical_safety_statement"].lower()
    assert "does not provide medical diagnosis" in statement or "not diagnose" in statement
    assert len(wellness_cat["evidence_taxonomy"]) == 4
    assert len(wellness_cat["research_references"]) >= 15
