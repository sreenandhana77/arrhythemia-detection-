"""Mathematically verified denoising and multi-class classification metrics."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from preprocessing.label_mapping import AAMI_CLASSES
from preprocessing.signal_preprocessing import analyze_noise_components


def compute_snr_db(clean: np.ndarray, test: np.ndarray) -> float:
    """Compute Signal-to-Noise Ratio in dB given a clean reference signal."""
    c = np.asarray(clean, dtype=np.float64)
    t = np.asarray(test, dtype=np.float64)
    noise = t - c
    signal_power = float(np.mean(c ** 2))
    noise_power = float(np.mean(noise ** 2))
    if noise_power < 1e-12:
        return 60.0
    if signal_power < 1e-12:
        return -60.0
    return float(10.0 * np.log10(signal_power / noise_power))


def compute_rmse(ref: np.ndarray, pred: np.ndarray) -> float:
    """Root Mean Squared Error between reference and predicted waveforms."""
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    return float(np.sqrt(np.mean((r - p) ** 2)))


def compute_mae(ref: np.ndarray, pred: np.ndarray) -> float:
    """Mean Absolute Error between reference and predicted waveforms."""
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    return float(np.mean(np.abs(r - p)))


def compute_pearson_correlation(ref: np.ndarray, pred: np.ndarray) -> float:
    """Pearson correlation coefficient between reference and predicted signals."""
    r = np.asarray(ref, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    r_c = r - np.mean(r)
    p_c = p - np.mean(p)
    denom = float(np.sqrt(np.sum(r_c ** 2) * np.sum(p_c ** 2)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(r_c * p_c) / denom)


def evaluate_denoising_metrics(
    noisy: np.ndarray,
    denoised: np.ndarray,
    fs: float = 360.0,
    clean_reference: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact denoising metrics when clean_reference exists, or clearly labeled
    reference-free spectral quality indicators otherwise.
    """
    noisy_arr = np.asarray(noisy, dtype=np.float64)
    den_arr = np.asarray(denoised, dtype=np.float64)
    removed_noise = noisy_arr - den_arr

    noisy_spec = analyze_noise_components(noisy_arr, fs=fs)
    den_spec = analyze_noise_components(den_arr, fs=fs)

    metrics: Dict[str, Any] = {
        "has_clean_reference": clean_reference is not None,
        "snr_before_db": None,
        "snr_after_db": None,
        "snr_improvement_db": None,
        "rmse": None,
        "mae": None,
        "pearson_r": None,
        "removed_noise_rms": float(np.sqrt(np.mean(removed_noise ** 2))),
        "inband_power_before": noisy_spec["ecg_inband_power_ratio"],
        "inband_power_after": den_spec["ecg_inband_power_ratio"],
        "inband_power_gain": float(den_spec["ecg_inband_power_ratio"] - noisy_spec["ecg_inband_power_ratio"]),
        "hf_noise_before": noisy_spec["high_freq_noise_ratio"],
        "hf_noise_after": den_spec["high_freq_noise_ratio"],
        "baseline_ratio_before": noisy_spec["baseline_wander_power_ratio"],
        "baseline_ratio_after": den_spec["baseline_wander_power_ratio"],
    }

    if clean_reference is not None:
        clean_arr = np.asarray(clean_reference, dtype=np.float64)
        if len(clean_arr) == len(den_arr):
            snr_in = compute_snr_db(clean_arr, noisy_arr)
            snr_out = compute_snr_db(clean_arr, den_arr)
            metrics.update(
                {
                    "snr_before_db": snr_in,
                    "snr_after_db": snr_out,
                    "snr_improvement_db": float(snr_out - snr_in),
                    "rmse": compute_rmse(clean_arr, den_arr),
                    "mae": compute_mae(clean_arr, den_arr),
                    "pearson_r": compute_pearson_correlation(clean_arr, den_arr),
                }
            )
    else:
        # Reference-free heuristic: NOT an exact SNR, labeled explicitly for transparency
        noise_est_power = float(np.mean(removed_noise ** 2)) + 1e-12
        den_power = float(np.mean(den_arr ** 2)) + 1e-12
        metrics["estimated_output_to_removed_ratio_db"] = float(10.0 * np.log10(den_power / noise_est_power))

    return metrics


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    class_names: Sequence[str] = AAMI_CLASSES,
) -> Dict[str, Any]:
    """Compute full multi-class arrhythmia evaluation metrics from test predictions."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    prec_c, rec_c, f1_c, support_c = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_f1 = float(
        precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )[2]
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cls in enumerate(class_names):
        per_class[cls] = {
            "precision": float(prec_c[idx]),
            "recall": float(rec_c[idx]),
            "f1": float(f1_c[idx]),
            "support": int(support_c[idx]),
        }

    roc_auc_macro: Optional[float] = None
    per_class_auc: Dict[str, Optional[float]] = {cls: None for cls in class_names}
    if y_probs is not None:
        probs = np.asarray(y_probs, dtype=np.float64)
        present_classes = np.unique(y_true)
        if len(present_classes) == len(class_names):
            try:
                roc_auc_macro = float(
                    roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
                )
            except Exception:
                roc_auc_macro = None

        for idx, cls in enumerate(class_names):
            y_bin = (y_true == idx).astype(np.int64)
            if 0 < np.sum(y_bin) < len(y_bin):
                try:
                    per_class_auc[cls] = float(roc_auc_score(y_bin, probs[:, idx]))
                except Exception:
                    per_class_auc[cls] = None

    return {
        "accuracy": acc,
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_f1": weighted_f1,
        "roc_auc_macro_ovr": roc_auc_macro,
        "per_class_roc_auc": per_class_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
        "total_samples": int(len(y_true)),
    }

