"""Phase 3 Audio Embeddings & Music Similarity Engine (CLAP / AST / Acoustic Baseline).

Phase 4 Audit Fix:
- Strictly verifies matching embedding space (`method`, `model_name`, `neural_embedding_dim`)
  before comparing any two neural embedding vectors; never compares vectors from
  incompatible embedding spaces directly.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.schemas import (
    AnalysisReport,
    EmbeddingBundle,
    ModuleStatus,
    QualityAnalysisResult,
    RhythmAnalysisResult,
    SignalAnalysisResult,
)
from engines.model_manager import ASTInferenceBundle, CLAPInferenceBundle


class IncompatibleEmbeddingSpaceError(ValueError):
    """Raised when attempting to compare vectors from different embedding spaces."""


def build_acoustic_baseline_vector(
    signal: SignalAnalysisResult,
    rhythm: RhythmAnalysisResult,
    quality: QualityAnalysisResult,
) -> list[float]:
    """Construct a standardized, L2-normalized 34-dim acoustic feature vector from Phase 1/2 DSP."""
    mfcc_scaled = [float(v) / 100.0 for v in (signal.mfcc_mean[:13] + [0.0] * 13)[:13]]
    chroma_scaled = [float(v) for v in (signal.chroma_mean[:12] + [0.0] * 12)[:12]]
    bpm_scaled = float(rhythm.bpm or 0.0) / 200.0
    centroid_scaled = float(signal.spectral_centroid_mean_hz) / 5000.0
    bw_scaled = float(signal.spectral_bandwidth_mean_hz) / 4000.0
    rolloff_scaled = float(signal.spectral_rolloff_mean_hz) / 10000.0
    rms_scaled = float(signal.rms_mean) * 2.0
    zcr_scaled = float(signal.zcr_mean) * 10.0
    bass_pct = float(quality.band_energy_pct.get("bass", 0.0)) / 100.0
    mid_pct = float(quality.band_energy_pct.get("midrange", 0.0)) / 100.0
    treble_pct = float(quality.band_energy_pct.get("treble", 0.0)) / 100.0

    vec = np.array(
        mfcc_scaled
        + chroma_scaled
        + [bpm_scaled, centroid_scaled, bw_scaled, rolloff_scaled, rms_scaled, zcr_scaled, bass_pct, mid_pct, treble_pct],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return [round(float(x), 6) for x in vec]


def build_embedding_bundle(
    signal: SignalAnalysisResult,
    rhythm: RhythmAnalysisResult,
    quality: QualityAnalysisResult,
    ast_bundle: Optional[ASTInferenceBundle] = None,
    clap_bundle: Optional[CLAPInferenceBundle] = None,
    enabled: bool = True,
) -> EmbeddingBundle:
    """Create EmbeddingBundle preferring CLAP 512-dim > AST 768-dim > Acoustic Baseline."""
    baseline = build_acoustic_baseline_vector(signal, rhythm, quality)

    if enabled and clap_bundle is not None and clap_bundle.embedding_512.size > 0:
        return EmbeddingBundle(
            status=ModuleStatus.COMPLETED,
            method="clap_audio_embedding_512",
            model_name=clap_bundle.model_id,
            neural_embedding_dim=int(clap_bundle.embedding_512.size),
            neural_embedding=[round(float(x), 6) for x in clap_bundle.embedding_512],
            acoustic_baseline_dim=len(baseline),
            acoustic_baseline_vector=baseline,
            limitations=[
                "CLAP embeddings capture general semantic audio similarity; similarity never implies common authorship or copyright infringement."
            ],
        )

    if enabled and ast_bundle is not None and ast_bundle.embedding_768.size > 0:
        return EmbeddingBundle(
            status=ModuleStatus.COMPLETED,
            method="ast_hidden_embedding_768",
            model_name=ast_bundle.model_id,
            neural_embedding_dim=int(ast_bundle.embedding_768.size),
            neural_embedding=[round(float(x), 6) for x in ast_bundle.embedding_768],
            acoustic_baseline_dim=len(baseline),
            acoustic_baseline_vector=baseline,
            limitations=[
                "AST pooled CLS embeddings capture AudioSet spectral representations; similarity never implies common authorship or copyright infringement."
            ],
        )

    return EmbeddingBundle(
        status=ModuleStatus.COMPLETED,
        method="acoustic_feature_baseline",
        model_name="Librosa/DSP 34-dim Acoustic Vector",
        neural_embedding_dim=0,
        neural_embedding=[],
        acoustic_baseline_dim=len(baseline),
        acoustic_baseline_vector=baseline,
        limitations=[
            "Neural embeddings were disabled or unavailable; using L2-normalized 34-dim DSP acoustic baseline (MFCC + Chroma + Spectral + Tempo).",
            "Audio similarity never implies common authorship or copyright infringement.",
        ],
    )


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded [-1.0, 1.0] cosine similarity between two equal-length vectors."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def compare_embedding_bundles(bundle_a: EmbeddingBundle, bundle_b: EmbeddingBundle) -> tuple[float, str]:
    """Compare two EmbeddingBundles only if they inhabit an identical validated vector space."""
    space_a = (bundle_a.method, bundle_a.model_name, bundle_a.neural_embedding_dim)
    space_b = (bundle_b.method, bundle_b.model_name, bundle_b.neural_embedding_dim)
    if (
        space_a == space_b
        and bundle_a.neural_embedding_dim > 0
        and bundle_a.method in {"clap_audio_embedding_512", "ast_hidden_embedding_768"}
        and len(bundle_a.neural_embedding) == len(bundle_b.neural_embedding) == bundle_a.neural_embedding_dim
    ):
        return cosine_similarity(bundle_a.neural_embedding, bundle_b.neural_embedding), bundle_a.method

    if (
        bundle_a.acoustic_baseline_dim > 0
        and bundle_a.acoustic_baseline_dim == bundle_b.acoustic_baseline_dim
    ):
        return (
            cosine_similarity(bundle_a.acoustic_baseline_vector, bundle_b.acoustic_baseline_vector),
            "acoustic_feature_baseline",
        )
    raise IncompatibleEmbeddingSpaceError(
        f"Cannot compare embedding spaces {space_a} and {space_b}."
    )


def compute_similarity_matrix(reports: list[AnalysisReport]) -> dict[str, Any]:
    """Compute pairwise cosine similarity across multiple AnalysisReports in a single shared space."""
    if len(reports) < 2:
        return {
            "method_used": "insufficient_tracks",
            "method_label": "Need at least 2 tracks",
            "incompatible_spaces_detected": False,
            "titles": [],
            "matrix": [],
            "pairs": [],
        }

    # Strictly require identical (method, model_name, neural_embedding_dim) to use neural embeddings
    spaces = {
        (r.embeddings.method, r.embeddings.model_name, r.embeddings.neural_embedding_dim)
        for r in reports
    }
    single_space = len(spaces) == 1
    first_method, first_model, first_dim = next(iter(spaces))
    use_neural = (
        single_space
        and first_dim > 0
        and first_method in {"clap_audio_embedding_512", "ast_hidden_embedding_768"}
        and all(len(r.embeddings.neural_embedding) == first_dim for r in reports)
    )

    incompatible_spaces = (not single_space) and any(r.embeddings.neural_embedding_dim > 0 for r in reports)

    if use_neural:
        method_used = first_method
        vecs = [r.embeddings.neural_embedding for r in reports]
        method_label = (
            f"LAION CLAP 512-dim Cosine Similarity ({first_model})"
            if method_used == "clap_audio_embedding_512"
            else f"MIT AST 768-dim Cosine Similarity ({first_model})"
        )
    else:
        method_used = "acoustic_feature_baseline"
        vecs = [r.embeddings.acoustic_baseline_vector for r in reports]
        suffix = " [Fallback: mixed neural embedding spaces cannot be compared directly]" if incompatible_spaces else ""
        method_label = f"34-dim Acoustic Feature Cosine Baseline (MFCC, Chroma, Spectral, BPM){suffix}"

    n = len(reports)
    mat: list[list[float]] = [[0.0] * n for _ in range(n)]
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(n):
            sim = 1.0 if i == j else round(cosine_similarity(vecs[i], vecs[j]), 4)
            mat[i][j] = sim
            if i < j:
                sha_match = reports[i].metadata.sha256 == reports[j].metadata.sha256
                relation = (
                    "Exact file duplicate (SHA-256 match)"
                    if sha_match
                    else ("High acoustic similarity" if sim >= 0.85 else "Moderate/Low similarity")
                )
                pairs.append(
                    {
                        "track_a": reports[i].metadata.title,
                        "track_b": reports[j].metadata.title,
                        "cosine_similarity": sim,
                        "method": method_label,
                        "assessment": relation,
                    }
                )

    pairs.sort(key=lambda p: p["cosine_similarity"], reverse=True)
    return {
        "method_used": method_used,
        "method_label": method_label,
        "incompatible_spaces_detected": incompatible_spaces,
        "titles": [r.metadata.title for r in reports],
        "matrix": mat,
        "pairs": pairs,
    }
