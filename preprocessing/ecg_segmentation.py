"""R-peak detection and fixed-length beat-centered ECG segmentation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from .signal_preprocessing import normalize_signal


def detect_r_peaks(
    ecg_signal: np.ndarray,
    fs: float = 360.0,
) -> Dict[str, Any]:
    """Detect R-peaks in a 1D ECG signal using NeuroKit2 with a Pan-Tompkins fallback.

    Returns a dictionary containing sorted integer R-peak indices, estimated heart rate,
    and detection method metadata.
    """
    sig = np.asarray(ecg_signal, dtype=np.float64)
    if sig.size < int(fs * 0.5):
        return {
            "r_peaks": np.array([], dtype=np.int64),
            "method": "too_short",
            "heart_rate_bpm": None,
            "rr_intervals_sec": np.array([], dtype=np.float64),
        }

    method_used = "neurokit2"
    r_peaks = np.array([], dtype=np.int64)

    try:
        import neurokit2 as nk

        cleaned = nk.ecg_clean(sig, sampling_rate=int(round(fs)), method="neurokit")
        _, info = nk.ecg_peaks(cleaned, sampling_rate=int(round(fs)), method="neurokit")
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
        peaks = peaks[(peaks >= 0) & (peaks < len(sig))]
        r_peaks = np.unique(peaks)
    except Exception:
        r_peaks = np.array([], dtype=np.int64)

    if len(r_peaks) == 0:
        method_used = "scipy_qrs_fallback"
        r_peaks = _scipy_qrs_detector(sig, fs=fs)

    # Compute RR intervals and mean heart rate if at least 2 R-peaks found
    if len(r_peaks) >= 2:
        rr_sec = np.diff(r_peaks) / float(fs)
        valid_rr = rr_sec[(rr_sec >= 0.25) & (rr_sec <= 2.5)]
        hr_bpm = float(60.0 / np.mean(valid_rr)) if len(valid_rr) > 0 else None
    else:
        rr_sec = np.array([], dtype=np.float64)
        hr_bpm = None

    return {
        "r_peaks": r_peaks,
        "method": method_used,
        "heart_rate_bpm": hr_bpm,
        "rr_intervals_sec": rr_sec,
    }


def _scipy_qrs_detector(sig: np.ndarray, fs: float = 360.0) -> np.ndarray:
    """Pan-Tompkins-inspired QRS detector fallback using SciPy."""
    nyq = 0.5 * fs
    low = min(5.0, 0.2 * nyq)
    high = min(18.0, 0.85 * nyq)
    if low < high and len(sig) > 32:
        sos = sp_signal.butter(2, [low / nyq, high / nyq], btype="bandpass", output="sos")
        filtered = sp_signal.sosfiltfilt(sos, sig - np.mean(sig))
    else:
        filtered = sig - np.mean(sig)

    diff = np.ediff1d(filtered, to_begin=0.0)
    squared = diff ** 2
    win_len = max(3, int(round(0.12 * fs)))
    kernel = np.ones(win_len, dtype=np.float64) / win_len
    integrated = np.convolve(squared, kernel, mode="same")

    min_distance = max(1, int(round(0.28 * fs)))
    threshold = float(np.mean(integrated) + 0.5 * np.std(integrated))
    cand_peaks, _ = sp_signal.find_peaks(integrated, height=threshold, distance=min_distance)

    # Refine each candidate peak to local maximum absolute amplitude in raw signal
    search_rad = max(2, int(round(0.08 * fs)))
    refined: List[int] = []
    for cp in cand_peaks:
        lo = max(0, cp - search_rad)
        hi = min(len(sig), cp + search_rad + 1)
        local_seg = np.abs(sig[lo:hi] - np.median(sig[lo:hi]))
        best = lo + int(np.argmax(local_seg))
        if not refined or (best - refined[-1]) >= min_distance:
            refined.append(best)
    return np.asarray(refined, dtype=np.int64)


def extract_beat_segments(
    ecg_signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: float = 360.0,
    pre_r_sec: float = 0.2667,
    post_r_sec: float = 0.4444,
    beat_length: int = 256,
    normalize_beats: bool = True,
    pad_edges: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract fixed-length beat-centered segments around R-peaks.

    Returns (beats_array [M, beat_length], valid_r_peaks [M]).
    """
    sig = np.asarray(ecg_signal, dtype=np.float64)
    peaks = np.asarray(r_peaks, dtype=np.int64)
    if sig.size == 0 or peaks.size == 0:
        return np.empty((0, beat_length), dtype=np.float32), np.empty((0,), dtype=np.int64)

    pre_samples = int(round(pre_r_sec * fs))
    post_samples = beat_length - pre_samples
    if post_samples <= 0:
        pre_samples = beat_length // 3
        post_samples = beat_length - pre_samples

    beats: List[np.ndarray] = []
    valid_peaks: List[int] = []

    for pk in peaks:
        start = int(pk) - pre_samples
        end = int(pk) + post_samples
        if start >= 0 and end <= len(sig):
            seg = sig[start:end]
        elif pad_edges and 0 <= pk < len(sig):
            left_pad = max(0, -start)
            right_pad = max(0, end - len(sig))
            core = sig[max(0, start) : min(len(sig), end)]
            seg = np.pad(core, (left_pad, right_pad), mode="edge")
        else:
            continue

        if len(seg) != beat_length:
            continue

        if normalize_beats:
            seg = normalize_signal(seg, method="zscore")
        beats.append(seg.astype(np.float32))
        valid_peaks.append(int(pk))

    if not beats:
        return np.empty((0, beat_length), dtype=np.float32), np.empty((0,), dtype=np.int64)

    return np.stack(beats, axis=0), np.asarray(valid_peaks, dtype=np.int64)

