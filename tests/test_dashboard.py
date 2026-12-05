"""Dashboard integration checks for page modules, theme, status checks, and Plotly figures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as ecg_app
from dashboard.theme import check_models_status, load_evaluation_json
from preprocessing.label_mapping import AAMI_CLASSES
from preprocessing.noise_generation import generate_synthetic_ecg_demo
from utils.helpers import load_config
from utils.plotting import (
    plot_beat_with_attention,
    plot_class_probabilities,
    plot_confusion_matrix,
    plot_denoising_overlay,
    plot_denoising_three_panels,
    plot_ecg_waveform,
    plot_psd_analysis,
    plot_reliability_diagram,
    plot_training_history,
)


def test_dashboard_pages_registered_and_models_loaded() -> None:
    assert len(ecg_app.PAGES) == 9
    cfg = load_config()
    status = check_models_status(cfg)
    assert status["unet_status"] in {"Model Loaded", "Training Required"}
    assert status["classifier_status"] in {"Model Loaded", "Training Required"}


def test_plotly_charts_and_evaluation_payload() -> None:
    cfg = load_config()
    demo = generate_synthetic_ecg_demo(duration_sec=5.0, fs=360.0, seed=42)
    noisy = demo["noisy_signal"]
    clean = demo["clean_signal"]

    f1 = plot_ecg_waveform(noisy, fs=360.0, dark_mode=True)
    f2 = plot_denoising_three_panels(noisy, clean, noisy - clean, fs=360.0, dark_mode=True)
    f3 = plot_denoising_overlay(noisy, clean, fs=360.0, clean_ref=clean, dark_mode=False)
    f4 = plot_beat_with_attention(noisy[:256], np.ones(32) / 32.0, fs=360.0, dark_mode=True)
    f5 = plot_class_probabilities(AAMI_CLASSES, np.array([0.8, 0.05, 0.1, 0.03, 0.02]), dark_mode=True)
    f6 = plot_psd_analysis(np.linspace(0, 180, 50), np.ones(50) * 1e-3, dark_mode=True)
    f7 = plot_training_history({"train_loss": [0.5, 0.3], "val_loss": [0.6, 0.4]}, dark_mode=True)
    f8 = plot_confusion_matrix(np.eye(5, dtype=int) * 10, AAMI_CLASSES, dark_mode=True)

    for fig in (f1, f2, f3, f4, f5, f6, f7, f8):
        assert len(fig.data) >= 1

    eval_data = load_evaluation_json(cfg)
    if eval_data is not None and "calibration" in eval_data:
        f9 = plot_reliability_diagram(eval_data["calibration"], dark_mode=True)
        assert len(f9.data) >= 2
