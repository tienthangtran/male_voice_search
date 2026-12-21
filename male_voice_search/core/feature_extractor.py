"""Audio preprocessing and 15-dimensional feature extraction module.

Implements the exact 15D voice feature vector defined in the project specification:
    vector = [c1, c2, ..., c13, F0_median, Spectral_Centroid_mean]

- c1..c13: Mean MFCC coefficients (excluding c0) over Ts active speech frames.
- F0_median: Median of fs / tau_peak over Tv voiced frames, using the ACF peak lag.
- Spectral_Centroid_mean: Mean spectral centroid (Hz) over Ts active speech frames.
"""

from __future__ import annotations

from math import ceil, floor
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

import config


def load_and_normalize_audio(
    file_path: str | Path,
    target_sr: int = config.SAMPLE_RATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an audio file, convert to mono, resample to target_sr, and remove DC offset."""
    path = Path(file_path)
    data, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
    orig_channels = data.shape[1]

    y = np.mean(data, axis=1) if orig_channels > 1 else data[:, 0]

    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)

    y = y - float(np.mean(y))

    # Peak normalization to TARGET_PEAK (0.95 = -0.45 dBFS safe headroom)
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y * (float(config.TARGET_PEAK) / peak)

    if len(y) < config.FRAME_LENGTH:
        y = np.pad(y, (0, config.FRAME_LENGTH - len(y)))

    duration_sec = float(len(y)) / float(target_sr)
    meta = {
        "orig_sample_rate": int(orig_sr),
        "orig_channels": int(orig_channels),
        "sample_rate": int(target_sr),
        "channels": 1,
        "duration_sec": round(duration_sec, 4),
        "file_size_bytes": path.stat().st_size,
    }
    return y.astype(np.float32), meta


def detect_speech_frames(
    frames: np.ndarray,
    top_db: float = config.VAD_TOP_DB,
    min_rms: float = config.VAD_MIN_RMS,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify active speech frames (Ts) by filtering out silence and pauses via frame RMS energy."""
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    max_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
    if max_rms <= 1e-9:
        return np.ones(len(rms), dtype=bool), rms

    db_rel = 20.0 * np.log10((rms + 1e-12) / (max_rms + 1e-12))
    mask = (db_rel >= -top_db) & (rms >= min_rms)

    if not np.any(mask):
        threshold = np.percentile(rms, 60)
        mask = rms >= threshold
        if not np.any(mask):
            mask = np.ones(len(rms), dtype=bool)

    return mask, rms


def estimate_f0_voiced(
    frames: np.ndarray,
    speech_mask: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    f0_min: float = config.F0_MIN_HZ,
    f0_max: float = config.F0_MAX_HZ,
    voiced_threshold: float = config.ACF_VOICED_THRESHOLD,
) -> tuple[float, np.ndarray, int]:
    """Estimate F0 directly from the peak lag of the autocorrelation of each voiced frame."""
    min_period = sr / f0_max
    max_period = sr / f0_min
    gate_min = max(1, floor(min_period))
    gate_max = min(frames.shape[1] - 2, ceil(max_period))
    lag_min = max(1, ceil(min_period))
    lag_max = min(frames.shape[1] - 2, floor(max_period))

    # Zero padding gives the linear autocorrelation R(tau) = sum x[n]*x[n+tau].
    x_zero = frames - np.mean(frames, axis=1, keepdims=True)
    n_fft = 2 * frames.shape[1]
    fft_x = np.fft.rfft(x_zero, n=n_fft, axis=1)
    acf = np.fft.irfft(fft_x * np.conj(fft_x), n=n_fft, axis=1)[:, : frames.shape[1]]
    acf_norm = acf / (acf[:, :1] + 1e-12)

    max_corr = np.max(acf_norm[:, gate_min : gate_max + 1], axis=1)
    voiced_mask = speech_mask & (max_corr >= voiced_threshold)
    peak_lag = lag_min + np.argmax(acf_norm[:, lag_min : lag_max + 1], axis=1)
    f0 = sr / peak_lag
    margin = config.F0_BAND_MARGIN_HZ
    voiced_mask &= (f0 > f0_min + margin) & (f0 < f0_max - margin)

    voiced_f0 = f0[voiced_mask]
    if not voiced_f0.size:
        raise ValueError("Không tìm thấy khung hữu thanh đủ tin cậy để ước lượng F0.")
    return float(np.median(voiced_f0)), np.where(voiced_mask, f0, np.nan), int(voiced_f0.size)


def extract_features(
    file_path: str | Path,
    include_trace: bool = False,
) -> dict[str, Any]:
    """Extract the 15-dimensional feature vector and optional intermediate trace data."""
    y, meta = load_and_normalize_audio(file_path, target_sr=config.SAMPLE_RATE)

    frames = librosa.util.frame(
        y,
        frame_length=config.FRAME_LENGTH,
        hop_length=config.HOP_LENGTH,
    ).T
    total_frames = int(frames.shape[0])

    # Active speech frames (Ts) after filtering silence/pauses
    speech_mask, rms_series = detect_speech_frames(frames)
    ts_count = int(np.sum(speech_mask))

    # 13 MFCC coefficients (c1..c13, discarding c0) averaged over Ts frames
    mfcc_all = librosa.feature.mfcc(
        y=y,
        sr=config.SAMPLE_RATE,
        n_mfcc=config.N_MFCC + 1,
        n_fft=config.FRAME_LENGTH,
        win_length=config.FRAME_LENGTH,
        hop_length=config.HOP_LENGTH,
        window=config.WINDOW_TYPE,
        n_mels=config.N_MELS,
        htk=True,
        center=False,
    )
    mfcc_c1_c13 = mfcc_all[1 : config.N_MFCC + 1, :]
    mfcc_mean = np.mean(mfcc_c1_c13[:, speech_mask], axis=1)

    # Pitch F0 median over Tv voiced frames
    f0_median, f0_series, tv_count = estimate_f0_voiced(
        frames,
        speech_mask=speech_mask,
        sr=config.SAMPLE_RATE,
    )

    # Spectral Centroid mean over Ts active speech frames
    centroid_all = librosa.feature.spectral_centroid(
        y=y,
        sr=config.SAMPLE_RATE,
        n_fft=config.FRAME_LENGTH,
        win_length=config.FRAME_LENGTH,
        hop_length=config.HOP_LENGTH,
        window=config.WINDOW_TYPE,
        center=False,
    )[0]
    centroid_mean = float(np.mean(centroid_all[speech_mask]))

    vector_raw = [round(float(v), 6) for v in mfcc_mean] + [
        round(float(f0_median), 4),
        round(float(centroid_mean), 4),
    ]

    result: dict[str, Any] = {
        "vector_raw": vector_raw,
        "mfcc_mean": [round(float(v), 6) for v in mfcc_mean],
        "f0_median": round(float(f0_median), 4),
        "spectral_centroid_mean": round(float(centroid_mean), 4),
        "total_frames": total_frames,
        "speech_frames_ts": ts_count,
        "voiced_frames_tv": tv_count,
        **meta,
    }

    if include_trace:
        step = max(1, len(y) // 400)
        times_frames = [
            round(float(i * config.HOP_LENGTH + config.FRAME_LENGTH / 2) / config.SAMPLE_RATE, 4)
            for i in range(total_frames)
        ]
        result["trace"] = {
            "waveform": [round(float(v), 4) for v in y[::step]],
            "frame_times": times_frames,
            "rms": [round(float(v), 5) for v in rms_series],
            "speech_mask": [bool(v) for v in speech_mask],
            "f0_series": [None if np.isnan(v) else round(float(v), 2) for v in f0_series],
            "centroid_series": [round(float(v), 2) for v in centroid_all],
        }

    return result
