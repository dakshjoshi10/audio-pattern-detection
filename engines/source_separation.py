"""Phase 4 Neural Audio Source Separation Engine using torchaudio Hybrid Demucs.

Model: torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
License: BSD-2-Clause (torchaudio code); Meta Hybrid Demucs research weights (~319 MiB).
Maintenance rationale: Replaces archived facebookresearch/demucs package with official PyTorch torchaudio pipeline.
"""

from __future__ import annotations

import gc
import resource
import sys
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

import librosa
import numpy as np

if TYPE_CHECKING:
    import torch

from core.preprocessing import downsample_1d
from core.schemas import ModuleStatus, SourceSeparationResult, StemInfo
from core.storage import SessionStorageManager
from engines.model_manager import clear_model_cache

_SEP_LOCK = threading.Lock()
_CACHED_SEP_MODEL: dict[str, tuple[object, int, str]] = {}


class SourceSeparationUnavailableError(RuntimeError):
    """Raised when the source-separation model cannot be loaded or executed."""


@dataclass
class SeparationArrays:
    """In-memory separated stems for downstream vocal intelligence without re-reading disk."""

    result: SourceSeparationResult
    sample_rate: int
    vocals_mono: np.ndarray
    instrumental_mono: np.ndarray


def _peak_rss_mb() -> float:
    # ru_maxrss is bytes on macOS (Darwin), KiB on Linux
    import platform

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return round(raw / (1024**2), 2)
    return round(raw / 1024.0, 2)


def _to_dbfs(val: float, floor_db: float = -120.0) -> float:
    if val <= 1e-10:
        return floor_db
    return round(float(max(floor_db, 20.0 * np.log10(val))), 2)


def unload_separation_model() -> None:
    """Release cached separation weights from memory and run GC."""
    with _SEP_LOCK:
        _CACHED_SEP_MODEL.clear()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
        try:
            torch_mod.mps.empty_cache()
        except Exception:
            pass


def get_separation_model(
    device: str = "cpu",
    local_files_only: bool = False,
) -> tuple[object, int, str, float]:
    """Lazily load HDEMUCS_HIGH_MUSDB_PLUS with thread safety and device selection."""
    from pathlib import Path
    try:
        import torch
        from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS
    except ImportError as exc:
        raise SourceSeparationUnavailableError(
            "PyTorch/TorchAudio optional packages are not installed in the lightweight cloud profile."
        ) from exc

    target_dev = "cpu"
    if device == "auto" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        target_dev = "mps"

    cache_key = f"hdemucs::{target_dev}"
    if cache_key in _CACHED_SEP_MODEL:
        m, sr, dev = _CACHED_SEP_MODEL[cache_key]
        return m, sr, dev, 0.0

    t0 = time.perf_counter()
    if local_files_only:
        hub_dir = Path(torch.hub.get_dir())
        if not list(hub_dir.rglob("*hdemucs*.pt")):
            raise SourceSeparationUnavailableError(
                "HDemucs weights not found in local torch hub cache while local_files_only=True."
            )

    try:
        # Evict Phase 3 AST/CLAP weights before loading HDemucs to cap peak RAM
        clear_model_cache()
        gc.collect()

        model = HDEMUCS_HIGH_MUSDB_PLUS.get_model()
        try:
            model = model.to(target_dev)
        except Exception:
            target_dev = "cpu"
            model = model.to("cpu")
        model.eval()
        sr = int(HDEMUCS_HIGH_MUSDB_PLUS.sample_rate)
        load_s = round(time.perf_counter() - t0, 3)
        _CACHED_SEP_MODEL[cache_key] = (model, sr, target_dev)
        return model, sr, target_dev, load_s
    except Exception as exc:
        raise SourceSeparationUnavailableError(
            f"Unable to load HDEMUCS_HIGH_MUSDB_PLUS: {exc}"
        ) from exc


def _prepare_stereo_44k(samples: np.ndarray, orig_sr: int, target_sr: int = 44100) -> Any:
    """Convert mono/stereo float32 audio into shape (1, 2, n_samples) at target_sr."""
    import torch
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        stereo = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            ch0 = arr[:, 0]
            stereo = np.stack([ch0, ch0], axis=0)
        elif arr.shape[1] >= 2:
            stereo = arr[:, :2].T
        else:
            raise ValueError(f"Unsupported channel layout: {arr.shape}")
    else:
        raise ValueError(f"Expected 1D or 2D audio array, got {arr.shape}")

    if orig_sr != target_sr:
        ch_list = [
            librosa.resample(np.ascontiguousarray(stereo[c]), orig_sr=orig_sr, target_sr=target_sr)
            for c in range(2)
        ]
        min_len = min(len(ch_list[0]), len(ch_list[1]))
        stereo = np.stack([ch_list[0][:min_len], ch_list[1][:min_len]], axis=0)

    return torch.from_numpy(np.ascontiguousarray(stereo, dtype=np.float32)).unsqueeze(0)


def _run_chunked_hdemucs(
    model: object,
    mix: Any,
    sr: int,
    device: str,
    chunk_sec: float,
    overlap_sec: float,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Any:
    """Run overlap-add chunked separation with automatic CPU fallback if MPS fails."""
    import torch
    n_samples = mix.shape[-1]
    seg_len = max(sr * 2, int(chunk_sec * sr))
    overlap = max(0, min(seg_len // 3, int(overlap_sec * sr)))
    stride = max(sr, seg_len - overlap)
    n_sources = len(model.sources)

    out_full = torch.zeros(1, n_sources, 2, n_samples, dtype=torch.float32)
    weight_sum = torch.zeros(1, 1, 1, n_samples, dtype=torch.float32)

    starts = list(range(0, n_samples, stride))
    total_chunks = max(1, len(starts))

    with torch.no_grad():
        for idx, start in enumerate(starts):
            end = min(start + seg_len, n_samples)
            chunk = mix[..., start:end]
            pad = 0
            if chunk.shape[-1] < sr:
                pad = sr - chunk.shape[-1]
                chunk_in = torch.nn.functional.pad(chunk, (0, pad))
            else:
                chunk_in = chunk

            ref = chunk_in.mean(0)
            ref_mean = ref.mean()
            ref_std = ref.std().clamp(min=1e-6)
            norm_chunk = (chunk_in - ref_mean) / ref_std

            try:
                est = model(norm_chunk.to(device)).cpu()
            except Exception:
                if device != "cpu":
                    model.to("cpu")
                    device = "cpu"
                    est = model(norm_chunk.cpu()).cpu()
                else:
                    raise

            est = est * ref_std + ref_mean
            if pad > 0:
                est = est[..., :-pad]

            cur_len = est.shape[-1]
            win = torch.ones(cur_len, dtype=torch.float32)
            if start > 0 and overlap > 0 and cur_len >= overlap:
                win[:overlap] = torch.linspace(0.0, 1.0, overlap)
            if end < n_samples and overlap > 0 and cur_len >= overlap:
                win[-overlap:] = torch.linspace(1.0, 0.0, overlap)

            w = win.view(1, 1, 1, -1)
            out_full[..., start:end] += est * w
            weight_sum[..., start:end] += w

            if progress_cb:
                progress_cb((idx + 1) / total_chunks, f"Separating chunk {idx + 1}/{total_chunks}...")

    return out_full / weight_sum.clamp(min=1e-6)


def run_source_separation(
    samples: np.ndarray,
    orig_sr: int,
    song_id: str,
    storage: SessionStorageManager,
    enabled: bool = False,
    max_duration_sec: int = 180,
    chunk_sec: float = 10.0,
    overlap_sec: float = 1.0,
    device: str = "cpu",
    local_files_only: bool = False,
    unload_after: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> SeparationArrays:
    """Separate audio into vocals, drums, bass, other, and combined instrumental stems."""
    if not enabled:
        res = SourceSeparationResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled in active profile",
            chunk_sec=chunk_sec,
            overlap_sec=overlap_sec,
            limitations=[
                "Neural source separation is disabled in the active Lightweight Cloud Profile or user options.",
                "Full-mix pitch analysis cannot replace isolated vocal analysis for pitch-correction evidence.",
            ],
        )
        return SeparationArrays(res, orig_sr, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))

    arr = np.asarray(samples, dtype=np.float32)
    n_orig = arr.shape[0]
    duration_sec = float(n_orig) / float(orig_sr) if orig_sr > 0 else 0.0

    if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-6:
        res = SourceSeparationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            duration_sec=round(duration_sec, 4),
            limitations=["Audio is silent or near-zero amplitude; source separation skipped."],
            unable_to_determine_reason="Audio is silent or near-zero amplitude.",
        )
        return SeparationArrays(res, orig_sr, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))

    if duration_sec > max_duration_sec:
        res = SourceSeparationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Duration limit exceeded",
            duration_sec=round(duration_sec, 4),
            limitations=[
                f"Track duration ({duration_sec:.1f}s) exceeds source separation limit ({max_duration_sec}s)."
            ],
            unable_to_determine_reason=f"Duration exceeds {max_duration_sec}s separation cap.",
        )
        return SeparationArrays(res, orig_sr, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))

    with _SEP_LOCK:
        try:
            model, model_sr, active_dev, load_s = get_separation_model(
                device=device, local_files_only=local_files_only
            )
            t0 = time.perf_counter()
            mix = _prepare_stereo_44k(arr, orig_sr=orig_sr, target_sr=model_sr)
            est = _run_chunked_hdemucs(
                model=model,
                mix=mix,
                sr=model_sr,
                device=active_dev,
                chunk_sec=chunk_sec,
                overlap_sec=overlap_sec,
                progress_cb=progress_cb,
            )
            inf_s = round(time.perf_counter() - t0, 3)

            source_names: list[str] = list(model.sources)  # ['drums', 'bass', 'other', 'vocals']
            est_np = est.squeeze(0).numpy()  # (4, 2, N)

            # Build stem map + combined instrumental
            stem_tensors: dict[str, np.ndarray] = {}
            for idx, sname in enumerate(source_names):
                stem_tensors[sname] = est_np[idx].T  # (N, 2)
            stem_tensors["instrumental"] = (
                stem_tensors.get("drums", 0.0)
                + stem_tensors.get("bass", 0.0)
                + stem_tensors.get("other", 0.0)
            )

            stems_info: dict[str, StemInfo] = {}
            for sname, s_arr in stem_tensors.items():
                s_float = np.asarray(s_arr, dtype=np.float32)
                if not np.all(np.isfinite(s_float)):
                    s_float = np.nan_to_num(s_float, nan=0.0, posinf=1.0, neginf=-1.0)
                # Phase 4 Audit: preserve waveform proportionality instead of hard-clipping if > 0.999
                max_abs = float(np.max(np.abs(s_float)))
                if max_abs > 0.999:
                    s_float = s_float * (0.999 / max_abs)

                rel_key, _ = storage.save_stem_wav(song_id, sname, s_float, model_sr)
                mono_stem = np.mean(s_float, axis=1, dtype=np.float32)
                rms_db = _to_dbfs(float(np.sqrt(np.mean(np.square(mono_stem, dtype=np.float64)))))
                peak_db = _to_dbfs(float(np.max(np.abs(mono_stem))))
                s_dur = round(float(s_float.shape[0]) / float(model_sr), 4)
                times_arr = np.arange(len(mono_stem), dtype=np.float64) / float(model_sr)
                wf_t, wf_amp = downsample_1d(mono_stem, times_arr, max_points=700)

                stems_info[sname] = StemInfo(
                    stem_name=sname,
                    stored_filename=rel_key,
                    sample_rate=model_sr,
                    channels=2,
                    duration_sec=s_dur,
                    rms_dbfs=rms_db,
                    peak_dbfs=peak_db,
                    waveform_times_sec=wf_t,
                    waveform_amplitude=wf_amp,
                )

            vocals_mono = np.mean(stem_tensors["vocals"], axis=1, dtype=np.float32)
            inst_mono = np.mean(stem_tensors["instrumental"], axis=1, dtype=np.float32)
            peak_rss = _peak_rss_mb()

            del mix, est, est_np, stem_tensors
            gc.collect()
            if unload_after:
                _CACHED_SEP_MODEL.clear()
                gc.collect()

            res = SourceSeparationResult(
                status=ModuleStatus.COMPLETED,
                display_status="Completed",
                model_name="torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS",
                model_version="HDemucs (torchaudio)",
                model_license="BSD-2-Clause (torchaudio); Meta Hybrid Demucs weights",
                sample_rate=model_sr,
                duration_sec=round(float(len(vocals_mono)) / float(model_sr), 4),
                chunk_sec=chunk_sec,
                overlap_sec=overlap_sec,
                device_used=active_dev,
                stems=stems_info,
                load_time_sec=load_s,
                inference_time_sec=inf_s,
                peak_rss_mb=peak_rss,
                limitations=[
                    "HDemucs separates into 4 stems (vocals, drums, bass, other) plus summed instrumental; it cannot separate lead vocals from backing vocals or harmonies.",
                    "Separated stems are neural estimates and may retain accompaniment bleed or phase/spectral artifacts.",
                ],
            )
            return SeparationArrays(res, model_sr, vocals_mono, inst_mono)

        except SourceSeparationUnavailableError as exc:
            res = SourceSeparationResult(
                status=ModuleStatus.UNABLE_TO_DETERMINE,
                display_status="Model unavailable",
                duration_sec=round(duration_sec, 4),
                limitations=[str(exc)],
                unable_to_determine_reason=str(exc),
            )
            return SeparationArrays(res, orig_sr, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
        except Exception as exc:
            res = SourceSeparationResult(
                status=ModuleStatus.FAILED,
                display_status="Separation failed",
                duration_sec=round(duration_sec, 4),
                limitations=[f"Source separation error: {exc}"],
                unable_to_determine_reason=f"Source separation failed: {exc}",
            )
            return SeparationArrays(res, orig_sr, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
