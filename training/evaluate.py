"""Evaluate trained 1D U-Net and CNN-BiLSTM-Attention strictly on the untouched test partition."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

import numpy as np
import torch

from inference.classify import load_classifier_model
from inference.denoise import load_unet_model
from models.uncertainty import compute_calibration_metrics, mc_dropout_predict
from preprocessing.label_mapping import AAMI_CLASSES
from utils.helpers import ensure_directories, get_device, get_logger, load_config, resolve_path
from utils.metrics import (
    compute_classification_metrics,
    compute_mae,
    compute_pearson_correlation,
    compute_rmse,
    compute_snr_db,
)

logger = get_logger("evaluate")


def evaluate_models(profile: str = "quick", mc_passes: int = 20) -> Dict[str, Any]:
    """Run held-out patient-wise test evaluation for both models and persist metrics JSON."""
    cfg = load_config()
    ensure_directories(cfg)
    device = get_device()
    data_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / profile

    # 1. Evaluate 1D U-Net Denoiser on test segments
    den_npz = np.load(data_dir / "denoiser_test.npz")
    noisy_test = den_npz["noisy"].astype(np.float32)
    clean_test = den_npz["clean"].astype(np.float32)

    unet, unet_ckpt = load_unet_model(config=cfg, device=device)
    unet.eval()
    denoised_list: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(noisy_test), 32):
            xb = torch.from_numpy(noisy_test[start : start + 32]).unsqueeze(1).to(device)
            yb = unet(xb).squeeze(1).cpu().numpy()
            denoised_list.append(yb)
    denoised_test = np.concatenate(denoised_list, axis=0)

    snr_before, snr_after, rmses, maes, corrs = [], [], [], [], []
    for i in range(len(clean_test)):
        snr_before.append(compute_snr_db(clean_test[i], noisy_test[i]))
        snr_after.append(compute_snr_db(clean_test[i], denoised_test[i]))
        rmses.append(compute_rmse(clean_test[i], denoised_test[i]))
        maes.append(compute_mae(clean_test[i], denoised_test[i]))
        corrs.append(compute_pearson_correlation(clean_test[i], denoised_test[i]))

    denoising_eval = {
        "num_test_segments": int(len(clean_test)),
        "mean_snr_before_db": float(np.mean(snr_before)),
        "mean_snr_after_db": float(np.mean(snr_after)),
        "mean_snr_improvement_db": float(np.mean(snr_after) - np.mean(snr_before)),
        "mean_rmse": float(np.mean(rmses)),
        "mean_mae": float(np.mean(maes)),
        "mean_pearson_r": float(np.mean(corrs)),
        "checkpoint_epoch": unet_ckpt.get("epoch"),
        "checkpoint_profile": unet_ckpt.get("profile"),
    }
    logger.info(
        "U-Net Test Eval | SNR %.2f -> %.2f dB (+%.2f dB) | RMSE=%.4f | MAE=%.4f",
        denoising_eval["mean_snr_before_db"],
        denoising_eval["mean_snr_after_db"],
        denoising_eval["mean_snr_improvement_db"],
        denoising_eval["mean_rmse"],
        denoising_eval["mean_mae"],
    )

    # 2. Evaluate CNN-BiLSTM-Attention + MC Dropout on untouched patient-wise test beats
    cls_npz = np.load(data_dir / "classifier_test.npz")
    X_test = cls_npz["X"].astype(np.float32)
    y_test = cls_npz["y"].astype(np.int64)

    clf, clf_ckpt = load_classifier_model(config=cfg, device=device)
    uq_res = mc_dropout_predict(
        model=clf,
        inputs=X_test,
        num_passes=mc_passes,
        device=device,
        low_uncertainty_max=float(cfg["uncertainty"]["low_uncertainty_max"]),
        moderate_uncertainty_max=float(cfg["uncertainty"]["moderate_uncertainty_max"]),
        class_names=AAMI_CLASSES,
    )

    cls_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=uq_res["pred_indices"],
        y_probs=uq_res["mean_probs"],
        class_names=AAMI_CLASSES,
    )
    calibration = compute_calibration_metrics(uq_res["mean_probs"], y_test, n_bins=10)

    dataset_summary_path = data_dir / "dataset_summary.json"
    dataset_summary = (
        json.loads(dataset_summary_path.read_text(encoding="utf-8"))
        if dataset_summary_path.exists()
        else {}
    )

    eval_payload = {
        "profile": profile,
        "mc_passes": int(mc_passes),
        "denoising_test": denoising_eval,
        "classification_test": cls_metrics,
        "calibration": calibration,
        "uncertainty_test_summary": {
            "mean_confidence": float(np.mean(uq_res["confidence"])),
            "mean_normalized_entropy": float(np.mean(uq_res["normalized_entropy"])),
            "mean_stability": float(np.mean(uq_res["prediction_stability"])),
            "high_uncertainty_fraction": float(
                np.mean([lvl == "HIGH UNCERTAINTY" for lvl in uq_res["uncertainty_levels"]])
            ),
        },
        "dataset_summary": dataset_summary,
        "classifier_checkpoint_epoch": clf_ckpt.get("epoch"),
    }

    out_path = resolve_path(cfg["paths"]["evaluation_dir"]) / "evaluation_results.json"
    out_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    logger.info(
        "Classifier Test Eval | Acc=%.4f | Macro-F1=%.4f | ECE=%.4f | Saved to %s",
        cls_metrics["accuracy"],
        cls_metrics["macro_f1"],
        calibration["ece"],
        out_path,
    )
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models on untouched test partition.")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    parser.add_argument("--mc-passes", type=int, default=20)
    args = parser.parse_args()
    evaluate_models(profile=args.profile, mc_passes=args.mc_passes)


if __name__ == "__main__":
    main()

