"""Phase 3 Instrument Recognition Engine using MIT AST (AudioSet 527 ontology)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.schemas import (
    InstrumentAnalysisResult,
    InstrumentDetectionItem,
    ModuleStatus,
    SegmentPrediction,
)
from engines.model_manager import (
    ASTInferenceBundle,
    ModelUnavailableError,
    run_ast_inference,
)

INDIAN_TARGET_INSTRUMENTS: tuple[str, ...] = (
    "Tabla", "Sitar", "Harmonium", "Bansuri", "Sarangi", "Tanpura",
    "Veena", "Santoor", "Dholak", "Shehnai", "Mridangam",
)

WESTERN_TARGET_INSTRUMENTS: tuple[str, ...] = (
    "Guitar", "Piano", "Violin", "Drums", "Bass", "Keyboard",
    "Synthesizer", "Saxophone", "Flute",
)

# Strictly verified against MIT/ast-finetuned-audioset-10-10-0.4593 config.json
# Note: Tabla and Sitar have dedicated AudioSet classes; Dholak/Harmonium/Bansuri/etc. do NOT.
# Generic Drum or Plucked string instrument NEVER substitutes for Tabla/Dholak/Sitar.
AST_INSTRUMENT_MAP: dict[str, dict] = {
    "Tabla": {"audioset": ("Tabla",), "family": "Percussion", "indian": True},
    "Sitar": {"audioset": ("Sitar",), "family": "Plucked string", "indian": True},
    "Guitar": {
        "audioset": ("Guitar", "Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar"),
        "family": "Plucked string",
        "indian": False,
    },
    "Piano": {"audioset": ("Piano", "Electric piano"), "family": "Keyboard", "indian": False},
    "Violin": {"audioset": ("Violin, fiddle",), "family": "Bowed string", "indian": False},
    "Drums": {
        "audioset": ("Drum", "Drum kit", "Drum machine", "Snare drum", "Bass drum"),
        "family": "Percussion",
        "indian": False,
    },
    "Bass": {"audioset": ("Bass guitar", "Double bass"), "family": "String / Bass", "indian": False},
    "Keyboard": {"audioset": ("Keyboard (musical)", "Electronic organ"), "family": "Keyboard", "indian": False},
    "Synthesizer": {"audioset": ("Synthesizer",), "family": "Electronic / Synth", "indian": False},
    "Saxophone": {"audioset": ("Saxophone",), "family": "Brass / Woodwind", "indian": False},
    "Flute": {"audioset": ("Flute",), "family": "Wind / Woodwind", "indian": False},
}

AST_FAMILY_CLASSES: dict[str, tuple[str, ...]] = {
    "Percussion": ("Percussion", "Mallet percussion", "Drum"),
    "Plucked string": ("Plucked string instrument",),
    "Bowed string": ("Bowed string instrument", "String section"),
    "Wind / Woodwind": ("Wind instrument, woodwind instrument",),
    "Brass": ("Brass instrument",),
    "Keyboard": ("Keyboard (musical)",),
}


def _extract_instrument_scores(probs_row: np.ndarray, label2id: dict[str, int]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for label, spec in AST_INSTRUMENT_MAP.items():
        vals = [float(probs_row[label2id[n]]) for n in spec["audioset"] if n in label2id]
        scores[label] = round(max(vals) if vals else 0.0, 4)
    return scores


def _extract_family_scores(probs_row: np.ndarray, label2id: dict[str, int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for fam, raw_names in AST_FAMILY_CLASSES.items():
        vals = [float(probs_row[label2id[n]]) for n in raw_names if n in label2id]
        out[fam] = round(max(vals) if vals else 0.0, 4)
    return out


def analyze_instruments(
    y_mono: np.ndarray,
    sr: int,
    ast_bundle: Optional[ASTInferenceBundle] = None,
    ast_model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    chunk_sec: float = 10.0,
    max_chunks: int = 6,
    local_files_only: bool = False,
    device: str = "cpu",
    enabled: bool = True,
) -> InstrumentAnalysisResult:
    """Detect supported instruments and parent instrument families with segment timelines."""
    all_targets = INDIAN_TARGET_INSTRUMENTS + WESTERN_TARGET_INSTRUMENTS
    supported = list(AST_INSTRUMENT_MAP.keys())
    unsupported = [inst for inst in all_targets if inst not in AST_INSTRUMENT_MAP]

    if not enabled:
        return InstrumentAnalysisResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            model_name="None (disabled)",
            supported_labels=supported,
            unsupported_labels=unsupported,
            limitations=["Instrument recognition was disabled in analysis options."],
        )

    if y_mono.size == 0 or float(np.max(np.abs(y_mono))) < 1e-5:
        return InstrumentAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=ast_model_id,
            supported_labels=supported,
            unsupported_labels=unsupported,
            limitations=["Silent audio contains no audible instruments."],
            unable_to_determine_reason="Audio is silent or near-zero amplitude.",
        )

    try:
        bundle = ast_bundle or run_ast_inference(
            y_mono,
            sr,
            model_id=ast_model_id,
            chunk_sec=chunk_sec,
            max_chunks=max_chunks,
            local_files_only=local_files_only,
            device=device,
        )
    except ModelUnavailableError as exc:
        return InstrumentAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=ast_model_id,
            supported_labels=supported,
            unsupported_labels=unsupported,
            limitations=[str(exc)],
            unable_to_determine_reason=f"Could not load AST model: {exc}",
        )

    inst_scores = _extract_instrument_scores(bundle.pooled_probs, bundle.label2id)
    fam_scores = _extract_family_scores(bundle.pooled_probs, bundle.label2id)

    sorted_inst = sorted(inst_scores.items(), key=lambda kv: kv[1], reverse=True)
    detected_items = [
        InstrumentDetectionItem(
            label=lbl,
            family=AST_INSTRUMENT_MAP[lbl]["family"],
            score=sc,
            is_indian_instrument=AST_INSTRUMENT_MAP[lbl]["indian"],
            support_tier="direct_audioset_class",
        )
        for lbl, sc in sorted_inst
        if sc >= 0.04
    ]

    segments: list[SegmentPrediction] = []
    activity_timeline: list[dict[str, Any]] = []
    for idx, (st, ed) in enumerate(bundle.chunk_windows):
        seg_scores = _extract_instrument_scores(bundle.chunk_probs[idx], bundle.label2id)
        seg_sorted = sorted(seg_scores.items(), key=lambda kv: kv[1], reverse=True)
        seg_labels = [k for k, v in seg_sorted[:4] if v >= 0.04]
        segments.append(
            SegmentPrediction(
                start_sec=st,
                end_sec=ed,
                top_label=seg_labels[0] if seg_labels else "Unable to determine",
                labels=seg_labels,
                scores=seg_scores,
            )
        )
        row_tl: dict[str, Any] = {"segment": f"{st:.1f}–{ed:.1f}s", "start_sec": st, "end_sec": ed}
        row_tl.update(seg_scores)
        activity_timeline.append(row_tl)

    sine_score = float(bundle.pooled_probs[bundle.label2id["Sine wave"]]) if "Sine wave" in bundle.label2id else 0.0
    max_fam = max(fam_scores.values()) if fam_scores else 0.0

    if not detected_items and max_fam < 0.05:
        return InstrumentAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=bundle.model_id,
            model_version="AudioSet-527 (BSD-3-Clause)",
            score_type="uncalibrated_audioset_sigmoid",
            score_meaning="Independent AudioSet per-class sigmoid outputs; NOT calibrated probabilities.",
            supported_labels=supported,
            unsupported_labels=unsupported,
            predicted_instruments=[],
            instrument_families=fam_scores,
            scores=inst_scores,
            segments=segments,
            activity_timeline=activity_timeline,
            limitations=[
                "9 Indian classical/folk instruments (Harmonium, Bansuri, Sarangi, Tanpura, Veena, Santoor, Dholak, Shehnai, Mridangam) are unsupported by AudioSet.",
                "Generic Drum or Plucked String detections are never substituted for Tabla or Dholak.",
            ],
            unable_to_determine_reason=(
                f"No supported instrument or family exceeded threshold (0.04); 'Sine wave'={sine_score:.3f}."
            ),
            inference_time_sec=bundle.inference_time_sec,
        )

    return InstrumentAnalysisResult(
        status=ModuleStatus.COMPLETED if detected_items else ModuleStatus.PARTIAL,
        display_status="Completed" if detected_items else "Partial (Family Only)",
        model_name=bundle.model_id,
        model_version="AudioSet-527 (BSD-3-Clause)",
        score_type="uncalibrated_audioset_sigmoid",
        score_meaning="Independent AudioSet per-class sigmoid outputs; NOT calibrated probabilities.",
        supported_labels=supported,
        unsupported_labels=unsupported,
        predicted_instruments=detected_items,
        instrument_families=fam_scores,
        scores=inst_scores,
        segments=segments,
        activity_timeline=activity_timeline,
        limitations=[
            "Direct AudioSet instrument coverage includes Tabla, Sitar, and 9 Western instruments; Harmonium, Bansuri, Sarangi, Tanpura, Veena, Santoor, Dholak, Shehnai, and Mridangam are unsupported in the current ontology.",
            "Dense polyphonic mixes can mask softer solo instruments or trigger broader parent instrument families.",
        ],
        unable_to_determine_reason=None if detected_items else "Only parent instrument families exceeded 0.05; fine-grained labels uncertain.",
        inference_time_sec=bundle.inference_time_sec,
    )


def run_instrument_detection(*args, **kwargs) -> InstrumentAnalysisResult:
    all_targets = INDIAN_TARGET_INSTRUMENTS + WESTERN_TARGET_INSTRUMENTS
    supported = list(AST_INSTRUMENT_MAP.keys())
    unsupported = [inst for inst in all_targets if inst not in AST_INSTRUMENT_MAP]
    if not args and "y_mono" not in kwargs:
        return InstrumentAnalysisResult(
            status=ModuleStatus.NOT_CONFIGURED,
            display_status="No audio provided",
            model_name="MIT/ast-finetuned-audioset-10-10-0.4593",
            supported_labels=supported,
            unsupported_labels=unsupported,
        )
    return analyze_instruments(*args, **kwargs)
