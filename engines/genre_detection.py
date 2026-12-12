"""Phase 3 Multi-Label Genre Detection Engine using MIT AST (AudioSet 527 ontology)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.schemas import GenreAnalysisResult, ModuleStatus, SegmentPrediction
from engines.model_manager import (
    ASTInferenceBundle,
    ModelUnavailableError,
    run_ast_inference,
)

ALL_TARGET_GENRES: tuple[str, ...] = (
    "Pop",
    "Rock",
    "Jazz",
    "Blues",
    "Classical",
    "Bollywood",
    "Hindustani",
    "Carnatic",
    "Indian folk",
    "Gujarati folk",
    "Devotional",
    "Ghazal",
    "Sufi",
    "Hip-hop",
    "Rap",
    "EDM",
    "Electronic",
    "Instrumental",
    "Fusion",
)

# Strictly mapped ONLY to explicit supervised AudioSet classes in MIT/ast-finetuned-audioset-10-10-0.4593
AST_GENRE_MAP: dict[str, tuple[str, ...]] = {
    "Pop": ("Pop music",),
    "Rock": ("Rock music", "Progressive rock", "Punk rock", "Rock and roll", "Psychedelic rock"),
    "Jazz": ("Jazz", "Swing music"),
    "Blues": ("Blues", "Rhythm and blues"),
    "Classical": ("Classical music",),
    "Bollywood": ("Music of Bollywood",),
    "Carnatic": ("Carnatic music",),
    "Hip-hop": ("Hip hop music",),
    "EDM": ("Electronic dance music", "House music", "Trance music", "Drum and bass"),
    "Electronic": ("Electronic music", "Electronica"),
}

# Supplementary raw AudioSet regional/context tags reported transparently without relabeling them as unsupported Indian subgenres
RAW_AUDIOSET_AUX_GENRES: tuple[str, ...] = (
    "Folk music",
    "Traditional music",
    "Music of Asia",
    "Middle Eastern music",
    "Soul music",
    "Ambient music",
    "New-age music",
    "Vocal music",
    "Soundtrack music",
    "Dance music",
)


def _extract_genre_scores(probs_row: np.ndarray, label2id: dict[str, int]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for target, raw_names in AST_GENRE_MAP.items():
        vals = [float(probs_row[label2id[n]]) for n in raw_names if n in label2id]
        scores[target] = round(max(vals) if vals else 0.0, 4)
    return scores


def analyze_genre(
    y_mono: np.ndarray,
    sr: int,
    ast_bundle: Optional[ASTInferenceBundle] = None,
    ast_model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    chunk_sec: float = 10.0,
    max_chunks: int = 6,
    local_files_only: bool = False,
    device: str = "cpu",
    enabled: bool = True,
) -> GenreAnalysisResult:
    """Estimate multi-label genres strictly from supported AudioSet classes."""
    unsupported = [g for g in ALL_TARGET_GENRES if g not in AST_GENRE_MAP]
    if not enabled:
        return GenreAnalysisResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            model_name="None (disabled)",
            supported_labels=list(AST_GENRE_MAP.keys()),
            unsupported_labels=unsupported,
            limitations=["Genre detection was disabled in analysis options."],
        )

    if y_mono.size == 0 or float(np.max(np.abs(y_mono))) < 1e-5:
        return GenreAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=ast_model_id,
            supported_labels=list(AST_GENRE_MAP.keys()),
            unsupported_labels=unsupported,
            limitations=["Silent audio contains no musical genre signal."],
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
        return GenreAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=ast_model_id,
            supported_labels=list(AST_GENRE_MAP.keys()),
            unsupported_labels=unsupported,
            limitations=[str(exc)],
            unable_to_determine_reason=f"Could not load AST model: {exc}",
        )

    music_score = float(bundle.pooled_probs[bundle.label2id["Music"]]) if "Music" in bundle.label2id else 0.0
    sine_score = float(bundle.pooled_probs[bundle.label2id["Sine wave"]]) if "Sine wave" in bundle.label2id else 0.0

    genre_scores = _extract_genre_scores(bundle.pooled_probs, bundle.label2id)
    raw_aux = {
        raw: round(float(bundle.pooled_probs[bundle.label2id[raw]]), 4)
        for raw in RAW_AUDIOSET_AUX_GENRES
        if raw in bundle.label2id and float(bundle.pooled_probs[bundle.label2id[raw]]) >= 0.03
    }

    sorted_genres = sorted(genre_scores.items(), key=lambda kv: kv[1], reverse=True)

    segments: list[SegmentPrediction] = []
    for idx, (st, ed) in enumerate(bundle.chunk_windows):
        seg_scores = _extract_genre_scores(bundle.chunk_probs[idx], bundle.label2id)
        seg_sorted = sorted(seg_scores.items(), key=lambda kv: kv[1], reverse=True)
        seg_labels = [k for k, v in seg_sorted[:3] if v >= 0.04]
        segments.append(
            SegmentPrediction(
                start_sec=st,
                end_sec=ed,
                top_label=seg_labels[0] if seg_labels else "Unable to determine",
                labels=seg_labels,
                scores=seg_scores,
            )
        )

    if (music_score < 0.12 and sorted_genres[0][1] < 0.06) or (sine_score > 0.35 and music_score < 0.25):
        return GenreAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=bundle.model_id,
            model_version="AudioSet-527 (BSD-3-Clause)",
            score_type="uncalibrated_audioset_sigmoid",
            score_meaning="Independent per-class AudioSet sigmoid outputs; NOT calibrated probabilities.",
            supported_labels=list(AST_GENRE_MAP.keys()),
            unsupported_labels=unsupported,
            predicted_genres=[],
            scores=genre_scores,
            raw_audioset_music_tags=raw_aux,
            segments=segments,
            limitations=[
                "Hindustani, Indian folk, Gujarati folk, Devotional, Ghazal, Sufi, Rap, Instrumental, and Fusion are NOT distinct classes in AudioSet and are explicitly excluded.",
                "Bollywood and Carnatic are reported strictly from AudioSet acoustic classes, never from track language.",
            ],
            unable_to_determine_reason=(
                f"Insufficient musical genre evidence ('Music'={music_score:.3f}, 'Sine wave'={sine_score:.3f})."
            ),
            inference_time_sec=bundle.inference_time_sec,
        )

    predicted = [k for k, v in sorted_genres if v >= 0.04][:5]
    if not predicted:
        return GenreAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=bundle.model_id,
            model_version="AudioSet-527 (BSD-3-Clause)",
            score_type="uncalibrated_audioset_sigmoid",
            score_meaning="Independent per-class AudioSet sigmoid outputs; NOT calibrated probabilities.",
            supported_labels=list(AST_GENRE_MAP.keys()),
            unsupported_labels=unsupported,
            predicted_genres=[],
            scores=genre_scores,
            raw_audioset_music_tags=raw_aux,
            segments=segments,
            limitations=[
                "None of the 10 supported AudioSet genre classes exceeded the 0.04 activation threshold.",
                "Unsupported genres (Hindustani, Gujarati folk, Ghazal, Sufi, etc.) require domain-specific classifiers in future phases.",
            ],
            unable_to_determine_reason="Top supported genre score fell below minimum threshold (0.04).",
            inference_time_sec=bundle.inference_time_sec,
        )

    return GenreAnalysisResult(
        status=ModuleStatus.COMPLETED,
        display_status="Completed",
        model_name=bundle.model_id,
        model_version="AudioSet-527 (BSD-3-Clause)",
        score_type="uncalibrated_audioset_sigmoid",
        score_meaning="Independent per-class AudioSet sigmoid outputs; NOT calibrated probabilities.",
        supported_labels=list(AST_GENRE_MAP.keys()),
        unsupported_labels=unsupported,
        predicted_genres=predicted,
        scores=genre_scores,
        raw_audioset_music_tags=raw_aux,
        segments=segments,
        limitations=[
            "Only 10 target genres exist in AudioSet's supervised ontology. Unsupported genres (Hindustani, Indian folk, Gujarati folk, Devotional, Ghazal, Sufi, Rap, Instrumental, Fusion) are never fabricated.",
            "Bollywood ('Music of Bollywood') and Carnatic ('Carnatic music') predictions reflect AudioSet acoustic patterns, not metadata or language.",
        ],
        inference_time_sec=bundle.inference_time_sec,
    )


def run_genre_detection(*args, **kwargs) -> GenreAnalysisResult:
    if not args and "y_mono" not in kwargs:
        unsupported = [g for g in ALL_TARGET_GENRES if g not in AST_GENRE_MAP]
        return GenreAnalysisResult(
            status=ModuleStatus.NOT_CONFIGURED,
            display_status="No audio provided",
            model_name="MIT/ast-finetuned-audioset-10-10-0.4593",
            supported_labels=list(AST_GENRE_MAP.keys()),
            unsupported_labels=unsupported,
        )
    return analyze_genre(*args, **kwargs)
