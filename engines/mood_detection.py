"""Phase 3 Acoustic Mood & Emotion Detection Engine (AST AudioSet + optional CLAP zero-shot).

Phase 4 Audit Fix:
- Preserves exact original AudioSet labels in `raw_model_scores`.
- Explicitly distinguishes direct AudioSet equivalents (Happy music -> Happy, Sad music -> Sad)
  from approximate semantic associations (Tender music -> Calm, Exciting music -> Energetic,
  Angry music -> Aggressive, Scary music -> Mysterious, Chant/Mantra -> Devotional).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.schemas import (
    ModuleStatus,
    MoodAnalysisResult,
    PitchAnalysisResult,
    RhythmAnalysisResult,
    SegmentPrediction,
    SignalAnalysisResult,
)
from engines.model_manager import (
    ASTInferenceBundle,
    CLAPInferenceBundle,
    ModelUnavailableError,
    run_ast_inference,
    run_clap_inference,
)

ALL_TARGET_MOODS: tuple[str, ...] = (
    "Happy",
    "Sad",
    "Romantic",
    "Calm",
    "Peaceful",
    "Energetic",
    "Motivational",
    "Devotional",
    "Nostalgic",
    "Aggressive",
    "Mysterious",
    "Reflective",
)

# Supervised AudioSet classes in MIT/ast-finetuned-audioset-10-10-0.4593
AST_MOOD_MAP: dict[str, tuple[str, ...]] = {
    "Happy": ("Happy music",),
    "Sad": ("Sad music",),
    "Calm": ("Tender music",),
    "Energetic": ("Exciting music",),
    "Aggressive": ("Angry music",),
    "Mysterious": ("Scary music",),
    "Devotional": ("Chant", "Mantra"),
}

AST_ASSOCIATION_METADATA: dict[str, dict[str, str]] = {
    "Happy": {
        "source_labels": "Happy music",
        "mapping_type": "direct_equivalent",
        "note": "Direct AudioSet music mood label.",
    },
    "Sad": {
        "source_labels": "Sad music",
        "mapping_type": "direct_equivalent",
        "note": "Direct AudioSet music mood label.",
    },
    "Calm": {
        "source_labels": "Tender music",
        "mapping_type": "approximate_inferred_association",
        "note": "Approximate semantic association from AudioSet 'Tender music'; not an equivalent validated 'Calm' label.",
    },
    "Energetic": {
        "source_labels": "Exciting music",
        "mapping_type": "approximate_inferred_association",
        "note": "Approximate semantic association from AudioSet 'Exciting music'.",
    },
    "Aggressive": {
        "source_labels": "Angry music",
        "mapping_type": "approximate_inferred_association",
        "note": "Approximate semantic association from AudioSet 'Angry music'.",
    },
    "Mysterious": {
        "source_labels": "Scary music",
        "mapping_type": "approximate_inferred_association",
        "note": "Approximate semantic association from AudioSet 'Scary music'; dark/suspenseful music may differ from 'Mysterious'.",
    },
    "Devotional": {
        "source_labels": "Chant, Mantra",
        "mapping_type": "approximate_inferred_association",
        "note": "Approximate semantic association from AudioSet vocal tags 'Chant' / 'Mantra'; not a validated devotional genre/mood classifier.",
    },
}

CLAP_MOOD_PROMPTS: dict[str, str] = {
    "Happy": "cheerful happy upbeat joyful music",
    "Sad": "sad melancholic sorrowful emotional music",
    "Romantic": "romantic gentle expressive love song music",
    "Calm": "calm soothing soft relaxing music",
    "Peaceful": "peaceful serene tranquil ambient music",
    "Energetic": "energetic fast driving dynamic dance or rock music",
    "Motivational": "motivational uplifting inspiring triumphant music",
    "Devotional": "devotional spiritual bhajan mantra prayer music",
    "Nostalgic": "nostalgic bittersweet retro sentimental music",
    "Aggressive": "aggressive intense heavy angry distorted music",
    "Mysterious": "mysterious dark suspenseful eerie atmospheric music",
    "Reflective": "reflective contemplative thoughtful slow instrumental music",
}
_CLAP_REJECT_PROMPT = "non-musical silence, pure test tone, noise, or speech without musical mood"


def _supporting_acoustic_context(
    signal: Optional[SignalAnalysisResult],
    rhythm: Optional[RhythmAnalysisResult],
    pitch: Optional[PitchAnalysisResult],
) -> dict[str, Any]:
    ctx: dict[str, Any] = {}
    if signal is not None:
        ctx["rms_mean"] = signal.rms_mean
        ctx["spectral_centroid_mean_hz"] = signal.spectral_centroid_mean_hz
    if rhythm is not None:
        ctx["bpm"] = rhythm.bpm
        ctx["rhythm_stability"] = rhythm.stability_label
    if pitch is not None:
        ctx["estimated_key"] = pitch.estimated_key
    return ctx


def _extract_ast_mood_scores(
    probs_row: np.ndarray, label2id: dict[str, int]
) -> tuple[dict[str, float], dict[str, float]]:
    mapped: dict[str, float] = {}
    raw: dict[str, float] = {}
    for mood_label, audioset_names in AST_MOOD_MAP.items():
        vals = []
        for n in audioset_names:
            if n in label2id:
                v = round(float(probs_row[label2id[n]]), 4)
                raw[n] = v
                vals.append(v)
        mapped[mood_label] = round(max(vals) if vals else 0.0, 4)
    return mapped, raw


def _build_inferred_associations_list() -> list[dict[str, str]]:
    return [
        {
            "target_mood": mood_label,
            "original_audioset_labels": meta["source_labels"],
            "mapping_type": meta["mapping_type"],
            "note": meta["note"],
        }
        for mood_label, meta in AST_ASSOCIATION_METADATA.items()
    ]


def analyze_mood(
    y_mono: np.ndarray,
    sr: int,
    signal: Optional[SignalAnalysisResult] = None,
    rhythm: Optional[RhythmAnalysisResult] = None,
    pitch: Optional[PitchAnalysisResult] = None,
    ast_bundle: Optional[ASTInferenceBundle] = None,
    clap_bundle: Optional[CLAPInferenceBundle] = None,
    use_clap: bool = False,
    ast_model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    clap_model_id: str = "laion/clap-htsat-unfused",
    chunk_sec: float = 10.0,
    max_chunks: int = 6,
    local_files_only: bool = False,
    device: str = "cpu",
    enabled: bool = True,
) -> MoodAnalysisResult:
    """Run acoustic mood detection via CLAP zero-shot (advanced) or AST AudioSet (lightweight)."""
    if not enabled:
        return MoodAnalysisResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            model_name="None (disabled)",
            unsupported_labels=list(ALL_TARGET_MOODS),
            supporting_acoustic_features=_supporting_acoustic_context(signal, rhythm, pitch),
            limitations=["Mood detection was disabled in analysis options."],
        )

    if y_mono.size == 0 or float(np.max(np.abs(y_mono))) < 1e-5:
        return MoodAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=clap_model_id if use_clap else ast_model_id,
            supported_labels=list(ALL_TARGET_MOODS if use_clap else AST_MOOD_MAP.keys()),
            unsupported_labels=[] if use_clap else [m for m in ALL_TARGET_MOODS if m not in AST_MOOD_MAP],
            supporting_acoustic_features=_supporting_acoustic_context(signal, rhythm, pitch),
            limitations=["Silent or near-zero audio signal has no audible mood."],
            unable_to_determine_reason="Audio is silent or near-zero amplitude.",
        )

    acoustic_ctx = _supporting_acoustic_context(signal, rhythm, pitch)

    # Path A: Advanced Profile — LAION CLAP zero-shot across all 12 mood labels + non-musical guard
    if use_clap:
        try:
            prompts = [CLAP_MOOD_PROMPTS[m] for m in ALL_TARGET_MOODS] + [_CLAP_REJECT_PROMPT]
            bundle = clap_bundle or run_clap_inference(
                y_mono,
                sr,
                text_prompts=prompts,
                model_id=clap_model_id,
                chunk_sec=min(chunk_sec, 6.0),
                max_chunks=max_chunks,
                local_files_only=local_files_only,
                device=device,
            )
        except ModelUnavailableError as exc:
            return MoodAnalysisResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Model unavailable",
                model_name=clap_model_id,
                supported_labels=list(ALL_TARGET_MOODS),
                supporting_acoustic_features=acoustic_ctx,
                limitations=[str(exc)],
                unable_to_determine_reason=f"Could not load CLAP model: {exc}",
            )

        mood_scores = {
            m: round(float(bundle.pooled_probs[i]), 4)
            for i, m in enumerate(ALL_TARGET_MOODS)
        }
        raw_prompt_scores = {
            CLAP_MOOD_PROMPTS[m]: mood_scores[m] for m in ALL_TARGET_MOODS
        }
        reject_score = float(bundle.pooled_probs[-1])
        raw_prompt_scores[_CLAP_REJECT_PROMPT] = round(reject_score, 4)
        sorted_moods = sorted(mood_scores.items(), key=lambda kv: kv[1], reverse=True)

        segments: list[SegmentPrediction] = []
        for idx, (st, ed) in enumerate(bundle.chunk_windows):
            row = bundle.chunk_logits[idx]
            ex = np.exp((row - np.max(row)) * 10.0)
            p_row = ex / np.sum(ex)
            seg_scores = {m: round(float(p_row[i]), 4) for i, m in enumerate(ALL_TARGET_MOODS)}
            seg_reject = float(p_row[-1])
            top_seg = sorted(seg_scores.items(), key=lambda kv: kv[1], reverse=True)
            if seg_reject > top_seg[0][1]:
                segments.append(
                    SegmentPrediction(
                        start_sec=st,
                        end_sec=ed,
                        top_label="Unable to determine",
                        labels=[],
                        scores=seg_scores,
                        note=f"Non-musical/ambiguous prompt scored higher ({seg_reject:.3f}).",
                    )
                )
            else:
                seg_labels = [k for k, v in top_seg[:3] if v >= 0.08]
                segments.append(
                    SegmentPrediction(
                        start_sec=st,
                        end_sec=ed,
                        top_label=top_seg[0][0],
                        labels=seg_labels,
                        scores=seg_scores,
                    )
                )

        if reject_score > sorted_moods[0][1] or sorted_moods[0][1] < 0.09:
            return MoodAnalysisResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Unable to determine",
                model_name=bundle.model_id,
                model_version="htsat-unfused (Apache-2.0)",
                score_type="uncalibrated_zero_shot_softmax",
                score_meaning="Relative softmax score across 12 CLAP mood text prompts plus 1 non-musical rejection prompt; NOT a calibrated probability.",
                supported_labels=list(ALL_TARGET_MOODS),
                unsupported_labels=[],
                top_moods=[],
                scores=mood_scores,
                raw_model_scores=raw_prompt_scores,
                segments=segments,
                supporting_acoustic_features=acoustic_ctx,
                limitations=[
                    "Zero-shot CLAP audio-text similarity has not been calibrated on a multi-label Indian/Western music mood benchmark.",
                    "Acoustic mood is independent of lyrical sentiment and vocal performance emotion.",
                ],
                unable_to_determine_reason=(
                    f"Non-musical/unclear mood prompt scored {reject_score:.3f} vs top mood '{sorted_moods[0][0]}' ({sorted_moods[0][1]:.3f})."
                ),
                inference_time_sec=bundle.inference_time_sec,
            )

        top_moods = [k for k, v in sorted_moods if v >= 0.09][:4]
        return MoodAnalysisResult(
            status=ModuleStatus.COMPLETED,
            display_status="Completed",
            model_name=bundle.model_id,
            model_version="htsat-unfused (Apache-2.0)",
            score_type="uncalibrated_zero_shot_softmax",
            score_meaning="Relative softmax score across 12 CLAP mood text prompts plus 1 non-musical rejection prompt; NOT a calibrated probability.",
            supported_labels=list(ALL_TARGET_MOODS),
            unsupported_labels=[],
            top_moods=top_moods,
            scores=mood_scores,
            raw_model_scores=raw_prompt_scores,
            segments=segments,
            supporting_acoustic_features=acoustic_ctx,
            limitations=[
                "Scores reflect zero-shot CLAP audio-text alignment and are NOT calibrated probabilities.",
                "Acoustic mood is analyzed purely from audio texture/dynamics and kept separate from lyrical sentiment and vocal emotion.",
            ],
            inference_time_sec=bundle.inference_time_sec,
        )

    # Path B: Lightweight Cloud Profile — MIT AST AudioSet supervised mood subset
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
        return MoodAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=ast_model_id,
            supported_labels=list(AST_MOOD_MAP.keys()),
            unsupported_labels=[m for m in ALL_TARGET_MOODS if m not in AST_MOOD_MAP],
            inferred_associations=_build_inferred_associations_list(),
            supporting_acoustic_features=acoustic_ctx,
            limitations=[str(exc)],
            unable_to_determine_reason=f"Could not load AST model: {exc}",
        )

    music_score = float(bundle.pooled_probs[bundle.label2id["Music"]]) if "Music" in bundle.label2id else 0.0
    sine_score = float(bundle.pooled_probs[bundle.label2id["Sine wave"]]) if "Sine wave" in bundle.label2id else 0.0
    mood_scores, raw_scores = _extract_ast_mood_scores(bundle.pooled_probs, bundle.label2id)
    sorted_moods = sorted(mood_scores.items(), key=lambda kv: kv[1], reverse=True)
    inferred_assoc = _build_inferred_associations_list()

    segments = []
    for idx, (st, ed) in enumerate(bundle.chunk_windows):
        seg_scores, _ = _extract_ast_mood_scores(bundle.chunk_probs[idx], bundle.label2id)
        seg_sorted = sorted(seg_scores.items(), key=lambda kv: kv[1], reverse=True)
        seg_labels = [k for k, v in seg_sorted[:3] if v >= 0.03]
        segments.append(
            SegmentPrediction(
                start_sec=st,
                end_sec=ed,
                top_label=seg_labels[0] if seg_labels else "Unable to determine",
                labels=seg_labels,
                scores=seg_scores,
            )
        )

    unsupported = [m for m in ALL_TARGET_MOODS if m not in AST_MOOD_MAP]
    if (music_score < 0.10 and sorted_moods[0][1] < 0.05) or (sine_score > 0.35 and music_score < 0.25):
        return MoodAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=bundle.model_id,
            model_version="AudioSet-527 (BSD-3-Clause)",
            score_type="uncalibrated_audioset_sigmoid",
            score_meaning="Independent per-class sigmoid outputs from AST AudioSet; NOT calibrated probabilities.",
            supported_labels=list(AST_MOOD_MAP.keys()),
            unsupported_labels=unsupported,
            top_moods=[],
            scores=mood_scores,
            raw_model_scores=raw_scores,
            inferred_associations=inferred_assoc,
            segments=segments,
            supporting_acoustic_features=acoustic_ctx,
            limitations=[
                "AST directly models 'Happy music' and 'Sad music'; Calm ('Tender music'), Mysterious ('Scary music'), Energetic ('Exciting music'), Aggressive ('Angry music'), and Devotional ('Chant'/'Mantra') are approximate inferred semantic associations rather than validated equivalent labels.",
                "Original AudioSet scores are preserved separately in raw_model_scores.",
                "Romantic, Peaceful, Motivational, Nostalgic, and Reflective are unsupported in AST-only Cloud Profile.",
                "Acoustic mood is kept strictly separate from lyrical sentiment and vocal emotion.",
            ],
            unable_to_determine_reason=(
                f"Low musical content or synthetic tone detected (AudioSet 'Music'={music_score:.3f}, 'Sine wave'={sine_score:.3f})."
            ),
            inference_time_sec=bundle.inference_time_sec,
        )

    top_moods = [k for k, v in sorted_moods if v >= 0.03][:4]
    if not top_moods:
        return MoodAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=bundle.model_id,
            model_version="AudioSet-527 (BSD-3-Clause)",
            score_type="uncalibrated_audioset_sigmoid",
            score_meaning="Independent per-class sigmoid outputs from AST AudioSet; NOT calibrated probabilities.",
            supported_labels=list(AST_MOOD_MAP.keys()),
            unsupported_labels=unsupported,
            top_moods=[],
            scores=mood_scores,
            raw_model_scores=raw_scores,
            inferred_associations=inferred_assoc,
            segments=segments,
            supporting_acoustic_features=acoustic_ctx,
            limitations=[
                "AudioSet mood tags fired below the 0.03 threshold; original AudioSet label scores are preserved in raw_model_scores.",
            ],
            unable_to_determine_reason="No supported AudioSet mood tag exceeded the minimum score threshold (0.03).",
            inference_time_sec=bundle.inference_time_sec,
        )

    return MoodAnalysisResult(
        status=ModuleStatus.COMPLETED,
        display_status="Completed",
        model_name=bundle.model_id,
        model_version="AudioSet-527 (BSD-3-Clause)",
        score_type="uncalibrated_audioset_sigmoid",
        score_meaning="Independent per-class sigmoid outputs from AST AudioSet; NOT calibrated probabilities.",
        supported_labels=list(AST_MOOD_MAP.keys()),
        unsupported_labels=unsupported,
        top_moods=top_moods,
        scores=mood_scores,
        raw_model_scores=raw_scores,
        inferred_associations=inferred_assoc,
        segments=segments,
        supporting_acoustic_features=acoustic_ctx,
        limitations=[
            "Direct AudioSet tags: Happy ('Happy music'), Sad ('Sad music'). Approximate inferred associations: Calm ('Tender music'), Energetic ('Exciting music'), Aggressive ('Angry music'), Mysterious ('Scary music'), Devotional ('Chant'/'Mantra').",
            "Original AudioSet scores are preserved in raw_model_scores.",
            "Romantic, Peaceful, Motivational, Nostalgic, and Reflective require the Advanced Local Profile (CLAP).",
            "Acoustic mood is separate from lyrical sentiment and vocal emotion.",
        ],
        inference_time_sec=bundle.inference_time_sec,
    )


def run_mood_detection(*args, **kwargs) -> MoodAnalysisResult:
    """Backward-compatible wrapper returning MoodAnalysisResult."""
    if not args and "y_mono" not in kwargs:
        return MoodAnalysisResult(
            status=ModuleStatus.NOT_CONFIGURED,
            display_status="No audio provided",
            model_name="MIT/ast-finetuned-audioset-10-10-0.4593",
            supported_labels=list(AST_MOOD_MAP.keys()),
            unsupported_labels=[m for m in ALL_TARGET_MOODS if m not in AST_MOOD_MAP],
            inferred_associations=_build_inferred_associations_list(),
        )
    return analyze_mood(*args, **kwargs)
