"""Scientific ECG signal validation, loading, preprocessing, and spectral noise analysis."""

from __future__ import annotations

import io
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import wfdb
from scipy import signal as sp_signal


class ECGValidationError(ValueError):
    """Raised when an uploaded or provided ECG input fails validation."""


def validate_sampling_frequency(fs: float) -> float:
    """Validate sampling frequency in Hz."""
    try:
        fs_val = float(fs)
    except (TypeError, ValueError) as exc:
        raise ECGValidationError(f"Invalid sampling frequency: {fs}") from exc
    if not math.isfinite(fs_val) or fs_val <= 0:
        raise ECGValidationError(f"Sampling frequency must be positive and finite; got {fs_val}.")
    if fs_val < 50.0 or fs_val > 5000.0:
        raise ECGValidationError(
            f"Sampling frequency {fs_val} Hz is outside the supported ECG range [50, 5000] Hz."
        )
    return fs_val


def validate_signal_array(
    raw_signal: np.ndarray,
    fs: float,
    min_duration_sec: float = 1.5,
) -> Dict[str, Any]:
    """Validate raw ECG array dimensions, finiteness, variance, and duration."""
    fs_val = validate_sampling_frequency(fs)
    arr = np.asarray(raw_signal, dtype=np.float64)
    if arr.size == 0:
        raise ECGValidationError("The ECG signal is empty (0 samples).")
    if arr.ndim > 2:
        raise ECGValidationError(f"Expected 1D or 2D ECG array, got shape {arr.shape}.")
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[0] == 1:
            arr = arr[0, :]
        else:
            arr = arr[:, 0]

    n_samples = int(arr.shape[0])
    n_missing = int(np.sum(~np.isfinite(arr)))
    if n_missing == n_samples:
        raise ECGValidationError("All ECG samples are NaN or Inf; no valid signal values found.")

    finite_vals = arr[np.isfinite(arr)]
    if float(np.std(finite_vals)) < 1e-12:
        raise ECGValidationError("The ECG signal is constant (zero variance) and carries no waveform.")

    duration_sec = n_samples / fs_val
    warnings: List[str] = []
    if duration_sec < min_duration_sec:
        warnings.append(
            f"Signal duration ({duration_sec:.2f} s) is shorter than recommended ({min_duration_sec:.2f} s)."
        )
    if n_missing > 0:
        warnings.append(f"Detected {n_missing} missing/non-finite sample(s) that will be interpolated.")

    return {
        "n_samples": n_samples,
        "fs": fs_val,
        "duration_sec": duration_sec,
        "n_missing": n_missing,
        "min_amp": float(np.min(finite_vals)),
        "max_amp": float(np.max(finite_vals)),
        "mean_amp": float(np.mean(finite_vals)),
        "std_amp": float(np.std(finite_vals)),
        "warnings": warnings,
    }


def load_tabular_ecg_dataframe(
    file_bytes: bytes,
    filename: str,
) -> pd.DataFrame:
    """Parse an uploaded CSV or TXT ECG file into a validated DataFrame."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise ECGValidationError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in {".csv", ".txt"}:
        raise ECGValidationError(
            f"Unsupported tabular file format '{ext}'. Supported formats are .csv, .txt, and WFDB records."
        )

    text = file_bytes.decode("utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ECGValidationError("Uploaded file contains no data lines.")

    # Detect delimiter explicitly from non-empty sample lines before invoking pandas
    sample_lines = lines[: min(10, len(lines))]
    detected_sep: Optional[str] = None
    for candidate_sep in [",", "\t", ";"]:
        if all(candidate_sep in ln for ln in sample_lines):
            detected_sep = candidate_sep
            break
    if detected_sep is None:
        if any(len(ln.strip().split()) > 1 for ln in sample_lines):
            detected_sep = r"\s+"

    try:
        if detected_sep is None:
            # Single-column file (e.g. one ECG sample per line in .txt)
            df = pd.DataFrame({"value": [ln.strip() for ln in lines]})
            first_is_num = True
            try:
                float(df["value"].iloc[0])
            except ValueError:
                first_is_num = False
            if not first_is_num and len(df) > 1:
                col_name = str(df["value"].iloc[0])
                df = pd.DataFrame({col_name: df["value"].iloc[1:].reset_index(drop=True)})
        else:
            df = pd.read_csv(io.StringIO(text), sep=detected_sep)
    except Exception as exc:
        raise ECGValidationError(f"Could not parse tabular ECG file: {exc}") from exc

    if df is None or df.empty:
        raise ECGValidationError("Could not parse any numeric rows from the uploaded file.")

    # Check if column names themselves look like numbers (headerless multi-column file)
    if detected_sep is not None:
        try:
            [float(str(c)) for c in df.columns]
            headerless = True
        except ValueError:
            headerless = False

        if headerless:
            df = pd.read_csv(io.StringIO(text), sep=detected_sep, header=None)
            df.columns = [f"channel_{i}" for i in range(df.shape[1])]
    else:
        # Rename single numeric column to channel_0 if headerless
        if list(df.columns) == ["value"]:
            df.columns = ["channel_0"]

    numeric_cols = []
    for col in df.columns:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.notna().sum() >= max(1, int(0.5 * len(df))):
            df[col] = coerced
            numeric_cols.append(col)

    if not numeric_cols:
        raise ECGValidationError("No numeric ECG signal columns were detected in the uploaded file.")

    return df


def extract_signal_column(df: pd.DataFrame, column_name: str) -> np.ndarray:
    """Extract a validated numeric 1D signal column from a DataFrame."""
    if column_name not in df.columns:
        raise ECGValidationError(
            f"Selected ECG column '{column_name}' was not found. Available columns: {list(df.columns)}"
        )
    series = pd.to_numeric(df[column_name], errors="coerce")
    if series.notna().sum() == 0:
        raise ECGValidationError(f"Column '{column_name}' does not contain valid numeric ECG values.")
    return series.to_numpy(dtype=np.float64)


def load_wfdb_from_uploaded_files(
    uploaded_files: List[Tuple[str, bytes]],
    channel_index: int = 0,
) -> Dict[str, Any]:
    """Load a WFDB record from uploaded files, requiring both .hea and .dat files.

    WFDB records depend on a header (.hea) and signal data (.dat) file, and optionally
    an annotation (.atr) file. A single .dat or .hea file alone is rejected cleanly.
    """
    if not uploaded_files:
        raise ECGValidationError("No WFDB files were provided.")

    by_ext: Dict[str, List[Tuple[str, bytes]]] = {}
    for fname, data in uploaded_files:
        if not data:
            raise ECGValidationError(f"Uploaded WFDB file '{fname}' is empty.")
        ext = Path(fname).suffix.lower()
        by_ext.setdefault(ext, []).append((Path(fname).name, data))

    if ".hea" not in by_ext or ".dat" not in by_ext:
        missing = [e for e in (".hea", ".dat") if e not in by_ext]
        raise ECGValidationError(
            "Incomplete WFDB record upload. A WFDB record requires both its header (.hea) "
            f"and signal data (.dat) files. Missing: {', '.join(missing)}."
        )

    hea_stems = {Path(name).stem for name, _ in by_ext[".hea"]}
    dat_stems = {Path(name).stem for name, _ in by_ext[".dat"]}
    common_stems = sorted(hea_stems & dat_stems)
    if not common_stems:
        raise ECGValidationError(
            f"WFDB filename mismatch: .hea stems {sorted(hea_stems)} do not match .dat stems {sorted(dat_stems)}."
        )

    record_stem = common_stems[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for fname, data in uploaded_files:
            (tmp_path / Path(fname).name).write_bytes(data)

        record_base = str(tmp_path / record_stem)
        try:
            rec = wfdb.rdrecord(record_base)
        except Exception as exc:
            raise ECGValidationError(f"Failed to read WFDB record '{record_stem}': {exc}") from exc

        if rec.p_signal is None or rec.p_signal.size == 0:
            raise ECGValidationError(f"WFDB record '{record_stem}' contains no physical signal samples.")

        n_channels = rec.p_signal.shape[1]
        if channel_index < 0 or channel_index >= n_channels:
            raise ECGValidationError(
                f"Requested channel index {channel_index} out of range for {n_channels}-channel record."
            )

        sig_names = rec.sig_name if rec.sig_name else [f"ch_{i}" for i in range(n_channels)]
        ann_info: Optional[Dict[str, Any]] = None
        if ".atr" in by_ext:
            atr_stems = {Path(name).stem for name, _ in by_ext[".atr"]}
            if record_stem in atr_stems:
                try:
                    ann = wfdb.rdann(record_base, "atr")
                    ann_info = {
                        "samples": ann.sample.tolist(),
                        "symbols": list(ann.symbol),
                    }
                except Exception:
                    ann_info = None

        return {
            "record_name": record_stem,
            "signals": rec.p_signal.astype(np.float64),
            "signal": rec.p_signal[:, channel_index].astype(np.float64),
            "fs": float(rec.fs),
            "n_channels": int(n_channels),
            "channel_names": list(sig_names),
            "selected_channel": sig_names[channel_index],
            "annotations": ann_info,
        }


def handle_missing_values(signal: np.ndarray) -> Tuple[np.ndarray, int]:
    """Interpolate non-finite (NaN/Inf) samples without altering the input array."""
    arr = np.array(signal, dtype=np.float64, copy=True)
    mask = ~np.isfinite(arr)
    n_missing = int(np.sum(mask))
    if n_missing == 0:
        return arr, 0
    if n_missing == arr.size:
        raise ECGValidationError("Cannot interpolate signal because all samples are missing.")

    valid_idx = np.flatnonzero(~mask)
    missing_idx = np.flatnonzero(mask)
    arr[missing_idx] = np.interp(missing_idx, valid_idx, arr[valid_idx])
    return arr, n_missing


def normalize_signal(signal: np.ndarray, method: str = "zscore") -> np.ndarray:
    """Normalize a 1D ECG signal without mutating the original array.

    Supported methods: 'zscore', 'minmax', 'robust', 'none'.
    """
    arr = np.array(signal, dtype=np.float64, copy=True)
    m = (method or "zscore").lower().strip()
    if m == "none":
        return arr
    if m == "zscore":
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        return (arr - mean) / std if std > 1e-8 else (arr - mean)
    if m == "minmax":
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        span = vmax - vmin
        if span <= 1e-8:
            return np.zeros_like(arr)
        return 2.0 * (arr - vmin) / span - 1.0
    if m == "robust":
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        iqr = float(q75 - q25)
        scale = iqr if iqr > 1e-8 else float(np.std(arr))
        return (arr - med) / scale if scale > 1e-8 else (arr - med)
    raise ValueError(f"Unsupported normalization method '{method}'. Choose from zscore, minmax, robust, none.")


def resample_signal(signal: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    """Resample a 1D ECG signal from orig_fs to target_fs using polyphase filtering."""
    orig_fs = validate_sampling_frequency(orig_fs)
    target_fs = validate_sampling_frequency(target_fs)
    arr = np.array(signal, dtype=np.float64, copy=True)
    if abs(orig_fs - target_fs) < 1e-6:
        return arr

    # Use rational approximation for clean anti-aliased polyphase resampling
    up_int = int(round(target_fs * 10))
    down_int = int(round(orig_fs * 10))
    g = math.gcd(up_int, down_int)
    up = up_int // g
    down = down_int // g

    if up <= 500 and down <= 500:
        resampled = sp_signal.resample_poly(arr, up, down)
    else:
        target_len = max(1, int(round(len(arr) * target_fs / orig_fs)))
        resampled = sp_signal.resample(arr, target_len)
    return resampled.astype(np.float64)


def analyze_noise_components(
    signal: np.ndarray,
    fs: float,
    baseline_cutoff_hz: float = 0.5,
    powerline_hz: float = 60.0,
    high_freq_cutoff_hz: float = 40.0,
) -> Dict[str, Any]:
    """Quantify baseline wander, powerline interference, and high-frequency muscle noise.

    This performs diagnostic spectral analysis without destructively modifying the ECG.
    """
    arr = np.asarray(signal, dtype=np.float64)
    nyq = 0.5 * fs

    # 1. Baseline wander estimation (< 0.5 Hz)
    baseline_ratio = 0.0
    baseline_std = 0.0
    if len(arr) >= 32 and baseline_cutoff_hz < nyq:
        try:
            sos = sp_signal.butter(2, baseline_cutoff_hz / nyq, btype="low", output="sos")
            padlen = min(len(arr) - 1, 3 * (2 * len(sos) + 1))
            if padlen > 0:
                wander = sp_signal.sosfiltfilt(sos, arr - np.mean(arr), padlen=padlen)
                baseline_std = float(np.std(wander))
        except Exception:
            baseline_std = 0.0

    # Welch PSD for band power ratios
    nperseg = min(len(arr), max(64, int(fs * 2)))
    freqs, psd = sp_signal.welch(arr - np.mean(arr), fs=fs, nperseg=nperseg)
    total_power = float(np.trapezoid(psd, freqs)) + 1e-12

    bl_mask = freqs <= baseline_cutoff_hz
    baseline_power = float(np.trapezoid(psd[bl_mask], freqs[bl_mask])) if np.any(bl_mask) else 0.0
    baseline_ratio = baseline_power / total_power

    # 2. Powerline interference (50 Hz and 60 Hz +/- 1.5 Hz)
    powerline_ratios: Dict[str, float] = {}
    for pl_f in (50.0, 60.0):
        if pl_f + 1.5 < nyq:
            mask = (freqs >= pl_f - 1.5) & (freqs <= pl_f + 1.5)
            p_pl = float(np.trapezoid(psd[mask], freqs[mask])) if np.any(mask) else 0.0
            powerline_ratios[f"{int(pl_f)}Hz"] = p_pl / total_power
        else:
            powerline_ratios[f"{int(pl_f)}Hz"] = 0.0

    selected_pl_key = f"{int(round(powerline_hz))}Hz"
    selected_pl_ratio = powerline_ratios.get(
        selected_pl_key, max(powerline_ratios.values()) if powerline_ratios else 0.0
    )

    # 3. High-frequency / muscle noise (> high_freq_cutoff_hz)
    if high_freq_cutoff_hz < nyq:
        hf_mask = freqs >= high_freq_cutoff_hz
        hf_power = float(np.trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 0.0
        hf_ratio = hf_power / total_power
    else:
        hf_ratio = 0.0

    # 4. Dominant diagnostic QRS/T ECG band (0.5 - 40 Hz)
    ecg_mask = (freqs >= baseline_cutoff_hz) & (freqs <= min(high_freq_cutoff_hz, nyq))
    ecg_power = float(np.trapezoid(psd[ecg_mask], freqs[ecg_mask])) if np.any(ecg_mask) else 0.0
    inband_ratio = ecg_power / total_power

    return {
        "baseline_wander_power_ratio": float(baseline_ratio),
        "baseline_wander_std": float(baseline_std),
        "powerline_50hz_ratio": float(powerline_ratios["50Hz"]),
        "powerline_60hz_ratio": float(powerline_ratios["60Hz"]),
        "powerline_selected_ratio": float(selected_pl_ratio),
        "high_freq_noise_ratio": float(hf_ratio),
        "ecg_inband_power_ratio": float(inband_ratio),
        "psd_freqs": freqs,
        "psd_values": psd,
    }


def segment_signal_windows(
    signal: np.ndarray,
    window_length: int,
    step_size: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Split a 1D signal into fixed-length windows with reflection padding on the tail if needed.

    Returns (windows_array [N, window_length], original_length).
    """
    arr = np.asarray(signal, dtype=np.float32)
    orig_len = len(arr)
    if window_length <= 0:
        raise ValueError("window_length must be positive.")
    if step_size is None:
        step_size = window_length

    if orig_len <= window_length:
        pad_len = window_length - orig_len
        if pad_len > 0:
            mode = "reflect" if orig_len > 1 else "edge"
            padded = np.pad(arr, (0, pad_len), mode=mode)
        else:
            padded = arr
        return padded[np.newaxis, :], orig_len

    windows = []
    pos = 0
    while pos + window_length <= orig_len:
        windows.append(arr[pos : pos + window_length])
        pos += step_size

    if pos < orig_len:
        rem = arr[pos:]
        pad_len = window_length - len(rem)
        mode = "reflect" if len(rem) > 1 else "edge"
        windows.append(np.pad(rem, (0, pad_len), mode=mode))

    return np.stack(windows, axis=0), orig_len


def reconstruct_from_windows(
    windows: np.ndarray,
    original_length: int,
    step_size: Optional[int] = None,
) -> np.ndarray:
    """Reconstruct a continuous 1D signal from fixed-length (possibly overlapping) windows."""
    n_win, win_len = windows.shape
    if step_size is None or step_size == win_len:
        flat = windows.reshape(-1)
        return flat[:original_length]

    total_len = (n_win - 1) * step_size + win_len
    acc = np.zeros(total_len, dtype=np.float64)
    counts = np.zeros(total_len, dtype=np.float64)
    for i in range(n_win):
        start = i * step_size
        acc[start : start + win_len] += windows[i]
        counts[start : start + win_len] += 1.0
    counts = np.maximum(counts, 1.0)
    return (acc / counts)[:original_length]


def apply_optional_reference_filter(
    signal: np.ndarray,
    fs: float,
    remove_baseline: bool = False,
    notch_freq: Optional[float] = None,
) -> np.ndarray:
    """Optional conservative classical filter strictly for comparison or inspection.

    NOTE: The primary denoising stage uses the trained 1D U-Net, not classical filtering.
    """
    arr = np.array(signal, dtype=np.float64, copy=True)
    nyq = 0.5 * fs
    if remove_baseline and len(arr) > 32 and 0.5 < nyq:
        sos = sp_signal.butter(2, 0.5 / nyq, btype="high", output="sos")
        padlen = min(len(arr) - 1, 3 * (2 * len(sos) + 1))
        if padlen > 0:
            arr = sp_signal.sosfiltfilt(sos, arr, padlen=padlen)
    if notch_freq is not None and 1.0 < notch_freq < nyq - 1.0 and len(arr) > 32:
        b, a = sp_signal.iirnotch(notch_freq, Q=30.0, fs=fs)
        padlen = min(len(arr) - 1, 3 * max(len(a), len(b)))
        if padlen > 0:
            arr = sp_signal.filtfilt(b, a, arr, padlen=padlen)
    return arr


def preprocess_ecg(
    raw_signal: np.ndarray,
    orig_fs: float,
    target_fs: float = 360.0,
    normalization: str = "zscore",
    segment_seconds: float = 5.0,
    baseline_cutoff_hz: float = 0.5,
    powerline_hz: float = 60.0,
    high_freq_cutoff_hz: float = 40.0,
) -> Dict[str, Any]:
    """Run the complete non-destructive ECG preprocessing pipeline.

    Preserves the original signal in the returned dictionary under 'original_signal'.
    """
    val_info = validate_signal_array(raw_signal, orig_fs)
    original_copy = np.array(raw_signal, dtype=np.float64, copy=True)
    if original_copy.ndim > 1:
        original_copy = original_copy.reshape(-1)

    interpolated, n_missing = handle_missing_values(original_copy)
    resampled = resample_signal(interpolated, orig_fs=val_info["fs"], target_fs=target_fs)
    normalized = normalize_signal(resampled, method=normalization)

    noise_stats = analyze_noise_components(
        normalized,
        fs=target_fs,
        baseline_cutoff_hz=baseline_cutoff_hz,
        powerline_hz=powerline_hz,
        high_freq_cutoff_hz=high_freq_cutoff_hz,
    )

    seg_len = max(int(round(segment_seconds * target_fs)), 32)
    segments, resampled_len = segment_signal_windows(normalized, window_length=seg_len)

    return {
        "original_signal": original_copy,
        "orig_fs": float(val_info["fs"]),
        "interpolated_signal": interpolated,
        "resampled_signal": resampled,
        "processed_signal": normalized,
        "target_fs": float(target_fs),
        "normalization": normalization,
        "n_missing_interpolated": n_missing,
        "original_length": int(len(original_copy)),
        "processed_length": int(resampled_len),
        "duration_sec": float(resampled_len / target_fs),
        "segment_length": int(seg_len),
        "segments": segments,
        "noise_analysis": noise_stats,
        "validation": val_info,
    }

