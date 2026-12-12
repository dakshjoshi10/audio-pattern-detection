"""Lazy pretrained model loading, resource caching, and chunked CPU inference.

Security & privacy invariant:
- Only pretrained model weights and processors are cached process-locally.
- User audio arrays, embeddings, and predictions are NEVER cached globally across sessions.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import librosa
import numpy as np


class ModelUnavailableError(RuntimeError):
    """Raised when a pretrained model cannot be loaded or downloaded."""


_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, Any] = {}
_CACHE_CLEANERS: dict[str, Any] = {}


def register_cache_cleaner(name: str, callback: Any) -> None:
    """Register an external module cache clearer (e.g. Phase 4/6 engines) for coordinated eviction."""
    with _MODEL_LOCK:
        _CACHE_CLEANERS[name] = callback


@dataclass
class ASTInferenceBundle:
    """Chunked + pooled outputs from MIT AST AudioSet classifier."""

    model_id: str
    id2label: dict[int, str]
    label2id: dict[str, int]
    chunk_windows: list[tuple[float, float]]
    chunk_probs: np.ndarray  # shape: (n_chunks, 527)
    pooled_probs: np.ndarray  # shape: (527,)
    embedding_768: np.ndarray  # shape: (768,) L2-normalized
    load_time_sec: float
    inference_time_sec: float


@dataclass
class CLAPInferenceBundle:
    """Chunked + pooled zero-shot outputs and 512-dim embedding from LAION CLAP."""

    model_id: str
    chunk_windows: list[tuple[float, float]]
    chunk_logits: np.ndarray  # shape: (n_chunks, n_prompts)
    pooled_probs: np.ndarray  # softmax across prompts, shape: (n_prompts,)
    pooled_cosine_scores: np.ndarray  # raw audio-text cosine * 100 or cosine, shape: (n_prompts,)
    embedding_512: np.ndarray  # shape: (512,) L2-normalized
    load_time_sec: float
    inference_time_sec: float


def clear_model_cache(exclude_cleaner: Optional[str] = None) -> None:
    """Release cached model objects from process memory (primarily for tests/resource management)."""
    import gc

    with _MODEL_LOCK:
        _LOADED_MODELS.clear()
        cleaners = list(_CACHE_CLEANERS.items())
    for name, fn in cleaners:
        if exclude_cleaner and name == exclude_cleaner:
            continue
        try:
            fn()
        except Exception:
            pass
    gc.collect()


def _select_device(requested: str = "cpu") -> str:
    import torch

    if requested == "auto" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_ast_model(
    model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    local_files_only: bool = False,
    device: str = "cpu",
) -> tuple[Any, Any, str, float]:
    """Lazily load and cache AST feature extractor and classification model."""
    cache_key = f"ast::{model_id}::{device}"
    with _MODEL_LOCK:
        if cache_key in _LOADED_MODELS:
            fe, model, dev = _LOADED_MODELS[cache_key]
            return fe, model, dev, 0.0

        t0 = time.perf_counter()
        try:
            import torch  # noqa: F401
            from transformers import ASTForAudioClassification, AutoFeatureExtractor

            fe = AutoFeatureExtractor.from_pretrained(model_id, local_files_only=local_files_only)
            model = ASTForAudioClassification.from_pretrained(model_id, local_files_only=local_files_only)
            target_dev = _select_device(device)
            model.to(target_dev)
            model.eval()
            load_s = time.perf_counter() - t0
            _LOADED_MODELS[cache_key] = (fe, model, target_dev)
            return fe, model, target_dev, load_s
        except ImportError as exc:
            raise ModelUnavailableError(
                "Optional neural AI packages (torch / transformers) are not installed in the lightweight cloud profile."
            ) from exc
        except Exception as exc:
            raise ModelUnavailableError(
                f"Unable to load AST model '{model_id}' (local_only={local_files_only}): {exc}"
            ) from exc


def get_clap_model(
    model_id: str = "laion/clap-htsat-unfused",
    local_files_only: bool = False,
    device: str = "cpu",
) -> tuple[Any, Any, str, float]:
    """Lazily load and cache LAION CLAP processor and model."""
    cache_key = f"clap::{model_id}::{device}"
    with _MODEL_LOCK:
        if cache_key in _LOADED_MODELS:
            proc, model, dev = _LOADED_MODELS[cache_key]
            return proc, model, dev, 0.0

        t0 = time.perf_counter()
        try:
            import torch  # noqa: F401
            from transformers import ClapModel, ClapProcessor

            proc = ClapProcessor.from_pretrained(model_id, local_files_only=local_files_only)
            model = ClapModel.from_pretrained(model_id, local_files_only=local_files_only)
            target_dev = _select_device(device)
            model.to(target_dev)
            model.eval()
            load_s = time.perf_counter() - t0
            _LOADED_MODELS[cache_key] = (proc, model, target_dev)
            return proc, model, target_dev, load_s
        except ImportError as exc:
            raise ModelUnavailableError(
                "Optional neural AI packages (torch / transformers) are not installed in the lightweight cloud profile."
            ) from exc
        except Exception as exc:
            raise ModelUnavailableError(
                f"Unable to load CLAP model '{model_id}' (local_only={local_files_only}): {exc}"
            ) from exc


def _slice_audio_windows(
    y: np.ndarray,
    sr: int,
    chunk_sec: float,
    max_chunks: int,
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """Split 1D audio into evenly spaced/contiguous windows capped at max_chunks."""
    total_samples = len(y)
    duration_sec = total_samples / float(sr)
    chunk_samples = max(sr, int(chunk_sec * sr))

    if total_samples <= chunk_samples:
        return [y], [(0.0, round(duration_sec, 3))]

    n_full = int(np.ceil(total_samples / float(chunk_samples)))
    if n_full <= max_chunks:
        starts = [i * chunk_samples for i in range(n_full)]
    else:
        starts = np.linspace(0, max(0, total_samples - chunk_samples), max_chunks, dtype=int).tolist()

    chunks: list[np.ndarray] = []
    windows: list[tuple[float, float]] = []
    for st in starts:
        ed = min(total_samples, st + chunk_samples)
        seg = y[st:ed]
        if len(seg) < int(0.5 * sr) and chunks:
            continue
        chunks.append(seg)
        windows.append((round(st / float(sr), 2), round(ed / float(sr), 2)))
    return chunks, windows


def run_ast_inference(
    y_mono: np.ndarray,
    sr: int,
    model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
    chunk_sec: float = 10.0,
    max_chunks: int = 6,
    local_files_only: bool = False,
    device: str = "cpu",
    extract_embedding: bool = True,
) -> ASTInferenceBundle:
    """Run AST AudioSet classification across track segments on CPU/MPS."""
    import torch

    fe, model, target_dev, load_s = get_ast_model(
        model_id=model_id, local_files_only=local_files_only, device=device
    )

    t0 = time.perf_counter()
    y_16k = (
        librosa.resample(np.asarray(y_mono, dtype=np.float32), orig_sr=sr, target_sr=16000)
        if sr != 16000
        else np.asarray(y_mono, dtype=np.float32)
    )

    chunks, windows = _slice_audio_windows(y_16k, 16000, chunk_sec=chunk_sec, max_chunks=max_chunks)
    chunk_probs_list: list[np.ndarray] = []
    emb_list: list[np.ndarray] = []

    with torch.no_grad():
        for seg in chunks:
            inputs = fe(seg, sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(target_dev) for k, v in inputs.items()}
            out = model(**inputs, output_hidden_states=extract_embedding)
            probs = torch.sigmoid(out.logits[0]).detach().cpu().numpy()
            chunk_probs_list.append(probs)
            if extract_embedding and out.hidden_states is not None:
                cls_vec = out.hidden_states[-1][:, 0, :].squeeze(0).detach().cpu().numpy()
                emb_list.append(cls_vec)

    chunk_probs = np.stack(chunk_probs_list, axis=0)
    # Pool using top-mean blend (0.65 mean + 0.35 max) so localized instruments/events aren't diluted
    pooled_probs = 0.65 * np.mean(chunk_probs, axis=0) + 0.35 * np.max(chunk_probs, axis=0)

    if emb_list:
        raw_emb = np.mean(np.stack(emb_list, axis=0), axis=0)
        norm = float(np.linalg.norm(raw_emb))
        emb = (raw_emb / norm).astype(np.float32) if norm > 1e-12 else raw_emb.astype(np.float32)
    else:
        emb = np.zeros(0, dtype=np.float32)

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: int(k) for k, v in id2label.items()}
    inf_s = time.perf_counter() - t0

    return ASTInferenceBundle(
        model_id=model_id,
        id2label=id2label,
        label2id=label2id,
        chunk_windows=windows,
        chunk_probs=chunk_probs,
        pooled_probs=pooled_probs,
        embedding_768=emb,
        load_time_sec=round(load_s, 3),
        inference_time_sec=round(inf_s, 3),
    )


def run_clap_inference(
    y_mono: np.ndarray,
    sr: int,
    text_prompts: list[str],
    model_id: str = "laion/clap-htsat-unfused",
    chunk_sec: float = 5.0,
    max_chunks: int = 12,
    local_files_only: bool = False,
    device: str = "cpu",
) -> CLAPInferenceBundle:
    """Run LAION CLAP zero-shot audio-text scoring and 512-dim embedding extraction."""
    import torch

    proc, model, target_dev, load_s = get_clap_model(
        model_id=model_id, local_files_only=local_files_only, device=device
    )

    t0 = time.perf_counter()
    y_48k = (
        librosa.resample(np.asarray(y_mono, dtype=np.float32), orig_sr=sr, target_sr=48000)
        if sr != 48000
        else np.asarray(y_mono, dtype=np.float32)
    )
    chunks, windows = _slice_audio_windows(y_48k, 48000, chunk_sec=chunk_sec, max_chunks=max_chunks)

    # Encode text prompts once
    with torch.no_grad():
        txt_inputs = proc(text=text_prompts, return_tensors="pt", padding=True)
        txt_inputs = {k: v.to(target_dev) for k, v in txt_inputs.items()}
        txt_out = model.get_text_features(**txt_inputs)
        text_embeds = txt_out if isinstance(txt_out, torch.Tensor) else txt_out.pooler_output
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        logit_scale = model.logit_scale_a.exp() if hasattr(model, "logit_scale_a") else 10.0

        chunk_cosines: list[np.ndarray] = []
        audio_embs: list[np.ndarray] = []
        for seg in chunks:
            a_inputs = proc(audio=seg, sampling_rate=48000, return_tensors="pt")
            a_inputs = {k: v.to(target_dev) for k, v in a_inputs.items()}
            a_out = model.get_audio_features(**a_inputs)
            a_emb = a_out if isinstance(a_out, torch.Tensor) else a_out.pooler_output
            a_emb = a_emb / a_emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos_sim = (a_emb @ text_embeds.T).squeeze(0)
            chunk_cosines.append(cos_sim.detach().cpu().numpy())
            audio_embs.append(a_emb.squeeze(0).detach().cpu().numpy())

        cos_mat = np.stack(chunk_cosines, axis=0)
        pooled_cos = np.mean(cos_mat, axis=0)
        scale_val = float(logit_scale.detach().cpu().item()) if hasattr(logit_scale, "detach") else float(logit_scale)
        logits_t = torch.tensor(pooled_cos * scale_val, dtype=torch.float32)
        pooled_probs = torch.softmax(logits_t, dim=-1).numpy()

        raw_emb = np.mean(np.stack(audio_embs, axis=0), axis=0)
        norm = float(np.linalg.norm(raw_emb))
        emb_512 = (raw_emb / norm).astype(np.float32) if norm > 1e-12 else raw_emb.astype(np.float32)

    inf_s = time.perf_counter() - t0
    return CLAPInferenceBundle(
        model_id=model_id,
        chunk_windows=windows,
        chunk_logits=cos_mat,
        pooled_probs=pooled_probs,
        pooled_cosine_scores=pooled_cos,
        embedding_512=emb_512,
        load_time_sec=round(load_s, 3),
        inference_time_sec=round(inf_s, 3),
    )
