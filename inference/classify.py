"""CNN-BiLSTM-Attention arrhythmia classification and MC Dropout uncertainty inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from models.cnn_bilstm_attention import CNNBiLSTMAttention
from models.uncertainty import classify_uncertainty_level, mc_dropout_predict
from preprocessing.ecg_segmentation import detect_r_peaks, extract_beat_segments
from preprocessing.label_mapping import AAMI_CLASSES, AAMI_FULL_NAMES
from utils.helpers import get_device, load_config, resolve_path


def load_classifier_model(
    checkpoint_path: Optional[Path | str] = None,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> tuple[CNNBiLSTMAttention, Dict[str, Any]]:
    """Load trained CNN-BiLSTM-Attention checkpoint. Raises if missing."""
    from inference.denoise import ModelNotTrainedError

    cfg = config or load_config()
    ckpt_path = resolve_path(
        checkpoint_path if checkpoint_path is not None else cfg["paths"]["classifier_checkpoint"]
    )
    if not ckpt_path.exists():
        raise ModelNotTrainedError(
            f"Training Required: Classifier checkpoint not found at {ckpt_path}. "
            "Run python -m training.train_classifier first."
        )

    dev = device or get_device()
    checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model_cfg = checkpoint.get("model_config", cfg["models"]["classifier"])
    model = CNNBiLSTMAttention(
        in_channels=int(model_cfg.get("in_channels", 1)),
        num_classes=int(model_cfg.get("num_classes", 5)),
        cnn_channels=tuple(model_cfg.get("cnn_channels", [32, 64, 128])),
        lstm_hidden=int(model_cfg.get("lstm_hidden", 64)),
        lstm_layers=int(model_cfg.get("lstm_layers", 2)),
        attention_dim=int(model_cfg.get("attention_dim", 64)),
        dropout=float(model_cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(dev)
    model.eval()
    return model, checkpoint


def classify_denoised_ecg(
    denoised_signal: np.ndarray,
    fs: float = 360.0,
    model: Optional[CNNBiLSTMAttention] = None,
    config: Optional[Dict[str, Any]] = None,
    mc_passes: Optional[int] = None,
    reference_r_peaks: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Segment denoised ECG into heartbeats and classify each beat with MC Dropout UQ.

    Never classifies an entire multi-beat recording as a single heartbeat.
    """
    cfg = config or load_config()
    dev = get_device()
    if model is None:
        model, checkpoint = load_classifier_model(config=cfg, device=dev)
    else:
        model = model.to(dev)
        checkpoint = {}

    sig_cfg = cfg["signal"]
    uq_cfg = cfg["uncertainty"]
    n_passes = int(mc_passes if mc_passes is not None else uq_cfg.get("default_mc_passes", 25))
    low_max = float(uq_cfg.get("low_uncertainty_max", 0.30))
    mod_max = float(uq_cfg.get("moderate_uncertainty_max", 0.60))

    if reference_r_peaks is not None and len(reference_r_peaks) > 0:
        r_peaks = np.asarray(reference_r_peaks, dtype=np.int64)
        peak_method = "reference_annotations"
        rr_sec = np.diff(r_peaks) / float(fs) if len(r_peaks) >= 2 else np.array([])
        valid_rr = rr_sec[(rr_sec >= 0.25) & (rr_sec <= 2.5)]
        hr_bpm = float(60.0 / np.mean(valid_rr)) if len(valid_rr) > 0 else None
    else:
        peak_info = detect_r_peaks(denoised_signal, fs=fs)
        r_peaks = peak_info["r_peaks"]
        peak_method = peak_info["method"]
        hr_bpm = peak_info["heart_rate_bpm"]

    beats, valid_peaks = extract_beat_segments(
        denoised_signal,
        r_peaks=r_peaks,
        fs=fs,
        pre_r_sec=float(sig_cfg.get("beat_pre_r_seconds", 0.2667)),
        post_r_sec=float(sig_cfg.get("beat_post_r_seconds", 0.4444)),
        beat_length=int(sig_cfg.get("beat_length", 256)),
        normalize_beats=True,
        pad_edges=True,
    )

    if len(beats) == 0:
        return {
            "success": False,
            "warning": "No valid R-peaks / heartbeat segments could be extracted from this signal. "
            "Signal may be too short or severely corrupted.",
            "r_peaks": r_peaks,
            "peak_detection_method": peak_method,
            "heart_rate_bpm": hr_bpm,
            "beats": beats,
            "valid_peaks": valid_peaks,
            "beat_results": [],
            "recording_summary": {},
        }

    uq_res = mc_dropout_predict(
        model=model,
        inputs=beats,
        num_passes=n_passes,
        device=dev,
        low_uncertainty_max=low_max,
        moderate_uncertainty_max=mod_max,
        class_names=AAMI_CLASSES,
    )

    # Beat-level structured records
    beat_results: List[Dict[str, Any]] = []
    class_counts: Dict[str, int] = {cls: 0 for cls in AAMI_CLASSES}
    for i in range(len(beats)):
        cls_label = uq_res["pred_labels"][i]
        class_counts[cls_label] += 1
        beat_results.append(
            {
                "beat_index": i + 1,
                "r_peak_sample": int(valid_peaks[i]),
                "time_sec": float(valid_peaks[i] / float(fs)),
                "predicted_class": cls_label,
                "predicted_name": AAMI_FULL_NAMES[cls_label],
                "confidence": float(uq_res["confidence"][i]),
                "uncertainty_score": float(uq_res["uncertainty_score"][i]),
                "predictive_entropy": float(uq_res["predictive_entropy"][i]),
                "mutual_information": float(uq_res["mutual_information"][i]),
                "prediction_stability": float(uq_res["prediction_stability"][i]),
                "uncertainty_level": uq_res["uncertainty_levels"][i],
                "probs": uq_res["mean_probs"][i].tolist(),
                "prob_std": np.sqrt(uq_res["pred_variance"][i]).tolist(),
            }
        )

    # Recording-level aggregation: mean MC probability vector across all detected beats
    rec_mean_probs = np.mean(uq_res["mean_probs"], axis=0)
    rec_std_probs = np.sqrt(np.mean(uq_res["pred_variance"], axis=0))
    dom_idx = int(np.argmax(rec_mean_probs))
    dom_class = AAMI_CLASSES[dom_idx]
    rec_entropy = float(np.mean(uq_res["predictive_entropy"]))
    rec_norm_entropy = float(np.mean(uq_res["normalized_entropy"]))
    rec_mi = float(np.mean(uq_res["mutual_information"]))
    rec_stability = float(np.mean(uq_res["prediction_stability"]))
    rec_level = classify_uncertainty_level(rec_norm_entropy, low_max=low_max, moderate_max=mod_max)

    # Representative beat: highest-confidence beat of the dominant class (or beat 0)
    dom_beat_indices = [i for i, b in enumerate(beat_results) if b["predicted_class"] == dom_class]
    if dom_beat_indices:
        rep_idx = max(dom_beat_indices, key=lambda idx: beat_results[idx]["confidence"])
    else:
        rep_idx = 0

    warnings_list: List[str] = []
    if len(beats) < 3:
        warnings_list.append(
            f"Only {len(beats)} heartbeat(s) detected; recording-level summary has limited statistical support."
        )
    if rec_level == "HIGH UNCERTAINTY":
        warnings_list.append(
            "Model prediction has high uncertainty. Further clinical evaluation is recommended."
        )

    return {
        "success": True,
        "warnings": warnings_list,
        "r_peaks": r_peaks,
        "valid_peaks": valid_peaks,
        "peak_detection_method": peak_method,
        "heart_rate_bpm": hr_bpm,
        "beats": beats,
        "mc_results": uq_res,
        "beat_results": beat_results,
        "representative_beat_index": int(rep_idx),
        "recording_summary": {
            "aggregation_method": "Mean Monte Carlo class probability across all detected heartbeat windows",
            "num_beats": int(len(beats)),
            "dominant_class": dom_class,
            "dominant_name": AAMI_FULL_NAMES[dom_class],
            "confidence": float(rec_mean_probs[dom_idx]),
            "mean_probs": rec_mean_probs.tolist(),
            "std_probs": rec_std_probs.tolist(),
            "predictive_entropy": rec_entropy,
            "normalized_entropy": rec_norm_entropy,
            "uncertainty_score": rec_norm_entropy,
            "mutual_information": rec_mi,
            "prediction_stability": rec_stability,
            "uncertainty_level": rec_level,
            "mc_passes": int(n_passes),
            "class_counts": class_counts,
        },
        "checkpoint_meta": {
            "epoch": checkpoint.get("epoch"),
            "val_macro_f1": checkpoint.get("best_val_f1"),
            "profile": checkpoint.get("profile"),
        },
    }

