"""Monte Carlo Dropout uncertainty quantification and calibration metrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from preprocessing.label_mapping import AAMI_CLASSES


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep BatchNorm/LayerNorm in eval mode while enabling Dropout layers for MC sampling."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def classify_uncertainty_level(
    normalized_entropy: float,
    low_max: float = 0.30,
    moderate_max: float = 0.60,
) -> str:
    """Map normalized predictive entropy in [0, 1] to an interpretable uncertainty band."""
    if normalized_entropy <= low_max:
        return "LOW UNCERTAINTY"
    if normalized_entropy <= moderate_max:
        return "MODERATE UNCERTAINTY"
    return "HIGH UNCERTAINTY"


def mc_dropout_predict(
    model: nn.Module,
    inputs: torch.Tensor | np.ndarray,
    num_passes: int = 25,
    device: Optional[torch.device] = None,
    batch_size: int = 128,
    low_uncertainty_max: float = 0.30,
    moderate_uncertainty_max: float = 0.60,
    class_names: Sequence[str] = AAMI_CLASSES,
) -> Dict[str, Any]:
    """Perform Monte Carlo Dropout inference across T stochastic forward passes.

    Note: Monte Carlo Dropout provides an approximate Bayesian uncertainty estimate;
    it is not a mathematical or clinical guarantee of diagnostic reliability.
    """
    if num_passes < 2:
        raise ValueError("num_passes must be at least 2 for Monte Carlo Dropout uncertainty.")

    if device is None:
        device = next(model.parameters()).device

    if isinstance(inputs, np.ndarray):
        tensor_in = torch.from_numpy(inputs.astype(np.float32))
    else:
        tensor_in = inputs.float()

    if tensor_in.ndim == 2:
        tensor_in = tensor_in.unsqueeze(1)
    n_samples = tensor_in.shape[0]
    if n_samples == 0:
        raise ValueError("Cannot run MC Dropout inference on empty input tensor.")

    model = model.to(device)
    enable_mc_dropout(model)

    num_classes = len(class_names)
    pass_probs = np.zeros((num_passes, n_samples, num_classes), dtype=np.float64)
    attn_accum = None

    with torch.no_grad():
        for t in range(num_passes):
            batch_probs: List[np.ndarray] = []
            batch_attn: List[np.ndarray] = []
            for start in range(0, n_samples, batch_size):
                xb = tensor_in[start : start + batch_size].to(device)
                if hasattr(model, "forward_with_attention"):
                    logits, attn = model.forward_with_attention(xb)
                    batch_attn.append(attn.detach().cpu().numpy())
                else:
                    logits = model(xb)
                probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
                batch_probs.append(probs)

            pass_probs[t] = np.concatenate(batch_probs, axis=0)
            if batch_attn:
                cat_attn = np.concatenate(batch_attn, axis=0)
                attn_accum = cat_attn if attn_accum is None else (attn_accum + cat_attn)

    mean_probs = np.mean(pass_probs, axis=0)  # [N, C]
    pred_variance = np.var(pass_probs, axis=0)  # [N, C]
    mean_attention = (attn_accum / num_passes) if attn_accum is not None else None

    eps = 1e-12
    # Predictive entropy H(p) = -sum p(c) log(p(c))
    predictive_entropy = -np.sum(mean_probs * np.log(np.clip(mean_probs, eps, 1.0)), axis=1)
    max_entropy = float(np.log(num_classes))
    normalized_entropy = np.clip(predictive_entropy / max_entropy, 0.0, 1.0)

    # Expected entropy across stochastic passes and mutual information (epistemic term)
    per_pass_entropy = -np.sum(pass_probs * np.log(np.clip(pass_probs, eps, 1.0)), axis=2)
    expected_entropy = np.mean(per_pass_entropy, axis=0)
    mutual_information = np.maximum(0.0, predictive_entropy - expected_entropy)

    pred_indices = np.argmax(mean_probs, axis=1)
    pred_labels = [class_names[idx] for idx in pred_indices]
    confidence = np.max(mean_probs, axis=1)
    uncertainty_score = normalized_entropy  # [0, 1]

    # Prediction stability: fraction of MC passes whose argmax matches the mean prediction
    pass_argmax = np.argmax(pass_probs, axis=2)  # [T, N]
    stability = np.mean(pass_argmax == pred_indices[np.newaxis, :], axis=0)

    uncertainty_levels = [
        classify_uncertainty_level(float(h_norm), low_uncertainty_max, moderate_uncertainty_max)
        for h_norm in normalized_entropy
    ]

    return {
        "num_passes": int(num_passes),
        "pass_probs": pass_probs,
        "mean_probs": mean_probs,
        "pred_variance": pred_variance,
        "total_variance": np.sum(pred_variance, axis=1),
        "predictive_entropy": predictive_entropy,
        "normalized_entropy": normalized_entropy,
        "mutual_information": mutual_information,
        "pred_indices": pred_indices,
        "pred_labels": pred_labels,
        "confidence": confidence,
        "uncertainty_score": uncertainty_score,
        "prediction_stability": stability,
        "uncertainty_levels": uncertainty_levels,
        "mean_attention": mean_attention,
    }


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    n_total = len(y_true)
    for b in range(n_bins):
        if b == 0:
            mask = (confidences >= bin_edges[b]) & (confidences <= bin_edges[b + 1])
        else:
            mask = (confidences > bin_edges[b]) & (confidences <= bin_edges[b + 1])
        count = int(np.sum(mask))
        bin_counts[b] = count
        if count > 0:
            acc = float(np.mean(accuracies[mask]))
            conf = float(np.mean(confidences[mask]))
            bin_acc[b] = acc
            bin_conf[b] = conf
            ece += (count / max(1, n_total)) * abs(acc - conf)

    return {
        "ece": float(ece),
        "n_bins": int(n_bins),
        "bin_edges": bin_edges.tolist(),
        "bin_centers": bin_centers.tolist(),
        "bin_accuracies": bin_acc.tolist(),
        "bin_confidences": bin_conf.tolist(),
        "bin_counts": bin_counts.tolist(),
    }

