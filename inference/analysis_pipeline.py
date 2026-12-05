"""Central end-to-end ECG analysis pipeline connecting loading, preprocessing, denoising,
classification, uncertainty quantification, and PDF reporting.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np

from inference.classify import classify_denoised_ecg
from inference.denoise import denoise_ecg_signal
from preprocessing.signal_preprocessing import preprocess_ecg
from utils.helpers import load_config, resolve_path
from utils.pdf_generator import generate_ecg_pdf_report


def run_complete_ecg_analysis(
    raw_signal: np.ndarray,
    orig_fs: float,
    source_name: str = "Uploaded ECG",
    is_synthetic: bool = False,
    normalization: Optional[str] = None,
    segment_seconds: Optional[float] = None,
    mc_passes: Optional[int] = None,
    clean_reference: Optional[np.ndarray] = None,
    reference_r_peaks: Optional[np.ndarray] = None,
    generate_pdf: bool = False,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the full end-to-end ECG Intelligence analysis workflow (Steps 1-13)."""
    cfg = config or load_config()
    sig_cfg = cfg["signal"]
    target_fs = float(sig_cfg.get("target_fs", 360.0))
    norm_method = normalization or sig_cfg.get("default_normalization", "zscore")
    seg_sec = float(segment_seconds if segment_seconds is not None else sig_cfg.get("denoiser_segment_seconds", 5.0))

    # Step 2-4: Validate, preprocess, analyze noise, and segment
    prep_res = preprocess_ecg(
        raw_signal=raw_signal,
        orig_fs=orig_fs,
        target_fs=target_fs,
        normalization=norm_method,
        segment_seconds=seg_sec,
        baseline_cutoff_hz=float(sig_cfg.get("baseline_cutoff_hz", 0.5)),
        powerline_hz=float(sig_cfg.get("powerline_hz", 60.0)),
        high_freq_cutoff_hz=float(sig_cfg.get("high_freq_cutoff_hz", 40.0)),
    )

    # Align optional clean reference if provided at target sampling rate
    aligned_clean_ref = None
    if clean_reference is not None:
        from preprocessing.signal_preprocessing import normalize_signal, resample_signal

        clean_resamp = resample_signal(clean_reference, orig_fs=orig_fs, target_fs=target_fs)
        aligned_clean_ref = normalize_signal(clean_resamp, method=norm_method)
        if len(aligned_clean_ref) != len(prep_res["processed_signal"]):
            min_l = min(len(aligned_clean_ref), len(prep_res["processed_signal"]))
            aligned_clean_ref = aligned_clean_ref[:min_l]

    # Step 5-6: 1D U-Net denoising
    den_res = denoise_ecg_signal(
        preprocessed_signal=prep_res["processed_signal"],
        fs=target_fs,
        config=cfg,
        clean_reference=aligned_clean_ref,
    )

    # Step 7-11: Beat segmentation, CNN-BiLSTM-Attention classification, MC Dropout UQ
    cls_res = classify_denoised_ecg(
        denoised_signal=den_res["denoised_signal"],
        fs=target_fs,
        config=cfg,
        mc_passes=mc_passes,
        reference_r_peaks=reference_r_peaks,
    )

    analysis_id = f"ECG-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    result: Dict[str, Any] = {
        "analysis_id": analysis_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_metadata": {
            "source_name": source_name,
            "is_synthetic": bool(is_synthetic),
            "orig_fs": float(orig_fs),
        },
        "preprocessing": prep_res,
        "denoising": den_res,
        "classification": cls_res,
        "pdf_bytes": None,
        "pdf_path": None,
    }

    # Step 13: Optional PDF generation
    if generate_pdf and cls_res.get("success", False):
        pdf_path = resolve_path(cfg["paths"]["reports_dir"]) / f"{analysis_id}.pdf"
        pdf_bytes = generate_ecg_pdf_report(result, config=cfg, output_path=pdf_path)
        result["pdf_bytes"] = pdf_bytes
        result["pdf_path"] = str(pdf_path)

    return result

