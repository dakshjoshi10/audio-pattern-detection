"""Phase 1 & 2 Signal Analysis Engine: waveform, spectrogram, FFT, MFCC, chroma, spectral & energy features."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal as scipy_signal

from core.preprocessing import downsample_1d, downsample_2d_matrix
from core.schemas import ModuleStatus, SignalAnalysisResult


def _classify_frequency_region(freq_hz: float) -> str:
    if freq_hz < 60:
        return "Sub-bass (<60 Hz)"
    if freq_hz < 250:
        return "Bass (60–250 Hz)"
    if freq_hz < 500:
        return "Low-Midrange (250–500 Hz)"
    if freq_hz < 2000:
        return "Midrange (500–2000 Hz)"
    if freq_hz < 4000:
        return "Upper-Midrange (2000–4000 Hz)"
    if freq_hz < 8000:
        return "Presence / Brilliance (4000–8000 Hz)"
    return "Air (>8000 Hz)"


def analyze_signal(y_mono: np.ndarray, sr: int) -> SignalAnalysisResult:
    """Compute real acoustic and spectral features from a mono float32 waveform."""
    y = np.asarray(y_mono, dtype=np.float32)
    duration_sec = float(len(y)) / float(sr) if sr > 0 else 0.0
    warnings: list[str] = []

    if y.size == 0 or sr <= 0:
        return SignalAnalysisResult(
            status=ModuleStatus.FAILED,
            sample_rate=sr,
            duration_sec=duration_sec,
            warnings=["Empty audio buffer provided to signal analyzer."],
        )

    is_near_silent = float(np.max(np.abs(y))) < 1e-6
    if is_near_silent:
        warnings.append("Signal is silent or near-zero amplitude; normalized dB views reflect floor values.")

    # 1. Waveform + RMS envelope
    times = np.arange(len(y), dtype=np.float64) / float(sr)
    wf_times, wf_amp = downsample_1d(y, times, max_points=1800)

    n_fft = min(2048, max(256, 2 ** int(np.floor(np.log2(max(256, len(y)))))))
    hop_length = max(128, min(512, n_fft // 4))

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    env_times, env_vals = downsample_1d(rms, rms_times, max_points=500)

    # 2. STFT Spectrogram (dB)
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(stft)
    ref_val = float(np.max(mag)) if float(np.max(mag)) > 1e-10 else 1.0
    spec_db = librosa.amplitude_to_db(mag, ref=ref_val, top_db=80.0)
    freqs_stft = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    spec_times = librosa.frames_to_time(np.arange(spec_db.shape[1]), sr=sr, hop_length=hop_length)

    # Downsample frequency axis of spectrogram to max 128 bins for fast interactive rendering
    if spec_db.shape[0] > 128:
        freq_idx = np.linspace(0, spec_db.shape[0] - 1, 128, dtype=int)
        spec_db_plot = spec_db[freq_idx, :]
        freqs_plot = freqs_stft[freq_idx]
    else:
        spec_db_plot = spec_db
        freqs_plot = freqs_stft

    spec_matrix_list, spec_times_list = downsample_2d_matrix(spec_db_plot, spec_times, max_cols=220)

    # 3. Frequency Spectrum using FFT (Welch averaged periodogram with fine frequency resolution)
    nperseg = min(len(y), 16384)
    if nperseg < 256:
        nperseg = len(y)
    win = np.hanning(nperseg)
    if len(y) <= nperseg:
        seg = y * win
        fft_vals = np.abs(np.fft.rfft(seg, n=max(nperseg, 4096)))
        fft_freqs = np.fft.rfftfreq(max(nperseg, 4096), d=1.0 / sr)
    else:
        fft_freqs, psd = scipy_signal.welch(
            y, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2, scaling="spectrum"
        )
        fft_vals = np.sqrt(np.maximum(psd, 0.0))

    max_fft = float(np.max(fft_vals)) if float(np.max(fft_vals)) > 1e-12 else 1.0
    fft_db = 20.0 * np.log10(np.maximum(fft_vals / max_fft, 1e-6))

    # Find dominant frequencies via peak picking
    dominant_frequencies: list[dict[str, float]] = []
    if not is_near_silent and len(fft_vals) > 3:
        peaks, props = scipy_signal.find_peaks(
            fft_vals, height=max_fft * 0.08, distance=max(1, int(20.0 / max(1e-6, fft_freqs[1] - fft_freqs[0])))
        )
        if len(peaks) == 0:
            top_idx = int(np.argmax(fft_vals))
            peaks = np.array([top_idx])
        order = np.argsort(fft_vals[peaks])[::-1][:6]
        for idx in peaks[order]:
            # Parabolic interpolation around peak bin for sub-bin accuracy
            hz = float(fft_freqs[idx])
            if 0 < idx < len(fft_vals) - 1:
                y0, y1, y2 = float(fft_vals[idx - 1]), float(fft_vals[idx]), float(fft_vals[idx + 1])
                denom = y0 - 2.0 * y1 + y2
                if abs(denom) > 1e-12:
                    delta = 0.5 * (y0 - y2) / denom
                    bin_hz = float(fft_freqs[1] - fft_freqs[0])
                    hz = max(0.0, hz + delta * bin_hz)
            dominant_frequencies.append(
                {
                    "frequency_hz": round(hz, 2),
                    "relative_db": round(float(fft_db[idx]), 2),
                    "magnitude_ratio": round(float(fft_vals[idx] / max_fft), 4),
                }
            )

    dom_summary = (
        _classify_frequency_region(dominant_frequencies[0]["frequency_hz"])
        if dominant_frequencies
        else "Insufficient energy (near silent)"
    )

    fft_freqs_plot, fft_db_plot = downsample_1d(fft_db, fft_freqs, max_points=900)

    # 4. Spectral features & Zero-Crossing Rate
    centroid = librosa.feature.spectral_centroid(S=mag, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=mag, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=mag, sr=sr, roll_percent=0.85)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)[0]

    _, centroid_tl = downsample_1d(centroid, rms_times, max_points=500)
    _, zcr_tl = downsample_1d(zcr, rms_times, max_points=500)

    # 5. MFCC (13 coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=hop_length)
    mfcc_times = librosa.frames_to_time(np.arange(mfcc.shape[1]), sr=sr, hop_length=hop_length)
    mfcc_matrix_list, mfcc_times_list = downsample_2d_matrix(mfcc, mfcc_times, max_cols=220)

    # 6. Chroma (12 pitch classes)
    if is_near_silent:
        chroma = np.zeros((12, spec_db.shape[1]), dtype=np.float32)
    else:
        chroma = librosa.feature.chroma_stft(S=mag.astype(np.float64) ** 2, sr=sr)
    chroma_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop_length)
    chroma_matrix_list, chroma_times_list = downsample_2d_matrix(chroma, chroma_times, max_cols=220)

    return SignalAnalysisResult(
        status=ModuleStatus.COMPLETED,
        sample_rate=sr,
        duration_sec=round(duration_sec, 4),
        waveform_times_sec=wf_times,
        waveform_amplitude=wf_amp,
        waveform_rms_envelope=env_vals,
        waveform_envelope_times_sec=env_times,
        spectrogram_times_sec=spec_times_list,
        spectrogram_freqs_hz=[round(float(f), 2) for f in freqs_plot],
        spectrogram_db=spec_matrix_list,
        fft_freqs_hz=fft_freqs_plot,
        fft_magnitude_db=fft_db_plot,
        dominant_frequencies=dominant_frequencies,
        dominant_region_summary=dom_summary,
        rms_mean=round(float(np.mean(rms)), 6),
        rms_peak=round(float(np.max(rms)), 6),
        rms_timeline=env_vals,
        rms_times_sec=env_times,
        spectral_centroid_mean_hz=round(float(np.mean(centroid)), 2),
        spectral_centroid_std_hz=round(float(np.std(centroid)), 2),
        spectral_centroid_timeline_hz=centroid_tl,
        spectral_bandwidth_mean_hz=round(float(np.mean(bandwidth)), 2),
        spectral_bandwidth_std_hz=round(float(np.std(bandwidth)), 2),
        spectral_rolloff_mean_hz=round(float(np.mean(rolloff)), 2),
        spectral_rolloff_std_hz=round(float(np.std(rolloff)), 2),
        zcr_mean=round(float(np.mean(zcr)), 6),
        zcr_std=round(float(np.std(zcr)), 6),
        zcr_timeline=zcr_tl,
        mfcc_mean=[round(float(v), 4) for v in np.mean(mfcc, axis=1)],
        mfcc_std=[round(float(v), 4) for v in np.std(mfcc, axis=1)],
        mfcc_matrix=mfcc_matrix_list,
        mfcc_times_sec=mfcc_times_list,
        chroma_mean=[round(float(v), 4) for v in np.mean(chroma, axis=1)],
        chroma_matrix=chroma_matrix_list,
        chroma_times_sec=chroma_times_list,
        warnings=warnings,
    )
