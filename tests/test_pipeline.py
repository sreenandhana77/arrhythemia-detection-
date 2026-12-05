"""End-to-end tests for checkpoints, denoising, classification, uncertainty, and PDF generation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.analysis_pipeline import run_complete_ecg_analysis
from inference.classify import load_classifier_model
from inference.denoise import ModelNotTrainedError, load_unet_model
from preprocessing.noise_generation import generate_synthetic_ecg_demo
from utils.helpers import load_config, resolve_path


def test_missing_checkpoint_raises_explicit_error() -> None:
    with pytest.raises(ModelNotTrainedError):
        load_unet_model(checkpoint_path=Path("non_existent_unet_checkpoint.pth"))
    with pytest.raises(ModelNotTrainedError):
        load_classifier_model(checkpoint_path=Path("non_existent_clf_checkpoint.pth"))


def test_end_to_end_pipeline_and_pdf_with_trained_models() -> None:
    cfg = load_config()
    unet_ckpt = resolve_path(cfg["paths"]["unet_checkpoint"])
    clf_ckpt = resolve_path(cfg["paths"]["classifier_checkpoint"])
    if not (unet_ckpt.exists() and clf_ckpt.exists()):
        pytest.skip("Trained model checkpoints not present yet; run training first.")

    demo = generate_synthetic_ecg_demo(duration_sec=8.0, fs=360.0, heart_rate=72, noise_intensity="medium", seed=42)
    result = run_complete_ecg_analysis(
        raw_signal=demo["noisy_signal"],
        orig_fs=360.0,
        source_name="pytest_synthetic_demo",
        is_synthetic=True,
        mc_passes=20,
        clean_reference=demo["clean_signal"],
        generate_pdf=True,
        config=cfg,
    )

    assert len(result["denoising"]["denoised_signal"]) == len(result["preprocessing"]["processed_signal"])
    assert result["denoising"]["metrics"]["has_clean_reference"] is True
    assert result["classification"]["success"] is True
    assert result["classification"]["recording_summary"]["num_beats"] >= 3
    assert result["pdf_bytes"] is not None
    assert result["pdf_bytes"][:4] == b"%PDF"
    assert len(result["pdf_bytes"]) > 5000

