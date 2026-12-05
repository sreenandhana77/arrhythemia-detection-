"""ReportLab PDF generator for comprehensive ECG Intelligence analysis reports."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from preprocessing.label_mapping import AAMI_CLASSES, AAMI_FULL_NAMES


def _build_waveform_plot_png(
    noisy: np.ndarray,
    denoised: np.ndarray,
    fs: float,
    r_peaks: Optional[np.ndarray] = None,
) -> io.BytesIO:
    """Render original vs denoised waveform comparison to an in-memory PNG buffer."""
    max_samples = min(len(noisy), int(fs * 10.0))
    t = np.arange(max_samples) / float(fs)

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True, dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].plot(t, noisy[:max_samples], color="#D97706", linewidth=0.9, label="Original / Noisy ECG")
    axes[0].set_title("Original ECG Input (First 10s)", fontsize=9.5, fontweight="bold", color="#0F172A")
    axes[0].set_ylabel("Amplitude", fontsize=8)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=7.5)

    axes[1].plot(t, denoised[:max_samples], color="#0284C7", linewidth=1.0, label="1D U-Net Denoised ECG")
    if r_peaks is not None and len(r_peaks) > 0:
        rp = r_peaks[r_peaks < max_samples]
        if len(rp) > 0:
            axes[1].scatter(rp / float(fs), denoised[rp], color="#E11D48", s=18, zorder=5, label="R-Peaks")
    axes[1].set_title("1D U-Net Denoised ECG & Detected R-Peaks", fontsize=9.5, fontweight="bold", color="#0F172A")
    axes[1].set_xlabel("Time (seconds)", fontsize=8)
    axes[1].set_ylabel("Amplitude", fontsize=8)
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=7.5)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_probability_plot_png(
    mean_probs: np.ndarray,
    std_probs: np.ndarray,
) -> io.BytesIO:
    """Render 5-class AAMI probability distribution bar chart to PNG buffer."""
    fig, ax = plt.subplots(figsize=(6.8, 2.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    bar_colors = ["#0284C7", "#0D9488", "#E11D48", "#D97706", "#7C3AED"]
    x = np.arange(len(AAMI_CLASSES))
    pcts = np.asarray(mean_probs) * 100.0
    errs = np.asarray(std_probs) * 100.0

    bars = ax.bar(x, pcts, yerr=errs, capsize=4, color=bar_colors, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({AAMI_FULL_NAMES[c].split()[0]})" for c in AAMI_CLASSES], fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Mean Probability (%)", fontsize=8.5)
    ax.set_title("5-Class AAMI Arrhythmia Probability Distribution (MC Dropout)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar, p in zip(bars, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, min(105, p + 4), f"{p:.1f}%", ha="center", fontsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_ecg_pdf_report(
    analysis_result: Dict[str, Any],
    config: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> bytes:
    """Generate a complete ReportLab PDF analysis report and optionally save it to disk."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
        title="ECG Intelligence Analysis Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ECGH1",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ECGSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#0284C7"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "ECGH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "ECGBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    disclaimer_style = ParagraphStyle(
        "ECGDisclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#991B1B"),
        backColor=colors.HexColor("#FEF2F2"),
        borderPadding=6,
    )

    app_cfg = config.get("app", {})
    app_name = app_cfg.get("name", "ECG INTELLIGENCE")
    project_title = (
        "Noise-Aware ECG Denoising and Multi-Class Arrhythmia Detection Using 1D U-Net "
        "and CNN-BiLSTM-Attention with Uncertainty Estimation"
    )
    disclaimer_text = app_cfg.get(
        "disclaimer",
        "This application is an educational and research prototype. It is not a medical diagnostic device. "
        "Its predictions should not be used to diagnose, treat, or make clinical decisions. "
        "Consult a qualified healthcare professional for medical evaluation.",
    )

    analysis_id = analysis_result.get("analysis_id", "ECG-ANALYSIS")
    timestamp = analysis_result.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    input_meta = analysis_result.get("input_metadata", {})
    prep = analysis_result.get("preprocessing", {})
    den = analysis_result.get("denoising", {})
    cls_res = analysis_result.get("classification", {})
    den_metrics = den.get("metrics", {})

    story = []
    story.append(Paragraph(app_name, title_style))
    story.append(Paragraph(project_title, subtitle_style))

    # Metadata table
    meta_rows = [
        ["Analysis ID", str(analysis_id), "Analysis Date", str(timestamp)],
        ["Input Source", str(input_meta.get("source_name", "Uploaded ECG")), "Data Origin", "SYNTHETIC DEMO" if input_meta.get("is_synthetic") else "User / MIT-BIH Record"],
        ["Original Fs", f"{prep.get('orig_fs', 0):.1f} Hz", "Target Fs", f"{prep.get('target_fs', 360):.1f} Hz"],
        ["Signal Duration", f"{prep.get('duration_sec', 0):.2f} s", "Normalization", str(prep.get("normalization", "zscore")).upper()],
        ["Denoising Model", "1D U-Net (PyTorch)", "Classifier Model", "CNN-BiLSTM-Attention + MC Dropout"],
    ]
    meta_table = Table(meta_rows, colWidths=[1.2 * inch, 2.2 * inch, 1.2 * inch, 2.4 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))

    # Preprocessing & Denoising Section
    story.append(Paragraph("1. Signal Preprocessing & 1D U-Net Denoising Summary", h2_style))
    noise_an = prep.get("noise_analysis", {})
    if den_metrics.get("has_clean_reference"):
        snr_summary = (
            f"<b>SNR Before Denoising:</b> {den_metrics['snr_before_db']:.2f} dB | "
            f"<b>SNR After Denoising:</b> {den_metrics['snr_after_db']:.2f} dB | "
            f"<b>SNR Improvement:</b> {den_metrics['snr_improvement_db']:+.2f} dB | "
            f"<b>RMSE:</b> {den_metrics['rmse']:.4f} | <b>MAE:</b> {den_metrics['mae']:.4f}"
        )
    else:
        snr_summary = (
            "<b>SNR Note:</b> Exact SNR improvement is unavailable because no clean ground-truth reference signal "
            "exists for this user recording. Reference-free spectral indicators: "
            f"ECG In-Band Power (0.5-40 Hz) changed from {den_metrics.get('inband_power_before', 0)*100:.1f}% "
            f"to {den_metrics.get('inband_power_after', 0)*100:.1f}%; "
            f"High-Frequency Noise Ratio changed from {den_metrics.get('hf_noise_before', 0)*100:.1f}% "
            f"to {den_metrics.get('hf_noise_after', 0)*100:.1f}%."
        )

    prep_text = (
        f"Missing samples interpolated: {prep.get('n_missing_interpolated', 0)}. "
        f"Detected spectral noise before denoising — Baseline wander ratio: "
        f"{noise_an.get('baseline_wander_power_ratio', 0)*100:.2f}%, "
        f"50/60 Hz powerline ratio: {noise_an.get('powerline_selected_ratio', 0)*100:.2f}%, "
        f"High-frequency (&gt;40 Hz) ratio: {noise_an.get('high_freq_noise_ratio', 0)*100:.2f}%.<br/>{snr_summary}"
    )
    story.append(Paragraph(prep_text, body_style))
    story.append(Spacer(1, 6))

    # Waveform comparison figure
    noisy_sig = prep.get("processed_signal")
    den_sig = den.get("denoised_signal")
    r_peaks = cls_res.get("r_peaks")
    if noisy_sig is not None and den_sig is not None:
        wf_png = _build_waveform_plot_png(noisy_sig, den_sig, fs=prep.get("target_fs", 360.0), r_peaks=r_peaks)
        story.append(RLImage(wf_png, width=6.9 * inch, height=3.45 * inch))
        story.append(Spacer(1, 6))

    # Arrhythmia Classification & Uncertainty Section
    story.append(Paragraph("2. Multi-Class Arrhythmia Classification & MC Dropout Uncertainty", h2_style))
    rec_summary = cls_res.get("recording_summary", {})
    dom_cls = rec_summary.get("dominant_class", "N/A")
    dom_name = AAMI_FULL_NAMES.get(dom_cls, dom_cls)
    n_beats = rec_summary.get("num_beats", 0)
    hr_bpm = cls_res.get("heart_rate_bpm")
    hr_str = f"{hr_bpm:.1f} BPM" if hr_bpm is not None else "Unavailable"

    cls_summary_text = (
        f"<b>Detected Beats Analyzed:</b> {n_beats} | <b>Estimated Heart Rate:</b> {hr_str}<br/>"
        f"<b>Recording-Level Dominant Prediction:</b> {dom_name} ({dom_cls}) "
        f"[Aggregated via mean beat-level Monte Carlo probabilities across all {n_beats} beats]<br/>"
        f"<b>Confidence:</b> {rec_summary.get('confidence', 0)*100:.1f}% | "
        f"<b>Uncertainty Score (Normalized Entropy):</b> {rec_summary.get('uncertainty_score', 0)*100:.1f}% | "
        f"<b>Predictive Entropy H(p):</b> {rec_summary.get('predictive_entropy', 0):.4f} nats<br/>"
        f"<b>Prediction Stability ({rec_summary.get('mc_passes', 25)} MC passes):</b> "
        f"{rec_summary.get('prediction_stability', 0)*100:.1f}% | "
        f"<b>Uncertainty Band:</b> {rec_summary.get('uncertainty_level', 'N/A')}"
    )
    story.append(Paragraph(cls_summary_text, body_style))

    if rec_summary.get("uncertainty_level") == "HIGH UNCERTAINTY":
        story.append(Spacer(1, 4))
        story.append(
            Paragraph(
                "<b>UNCERTAINTY WARNING:</b> Model prediction has high uncertainty. Further clinical evaluation is recommended.",
                disclaimer_style,
            )
        )

    story.append(Spacer(1, 6))
    mean_probs = np.asarray(rec_summary.get("mean_probs", [0.2] * 5), dtype=np.float64)
    std_probs = np.asarray(rec_summary.get("std_probs", [0.0] * 5), dtype=np.float64)

    prob_rows = [["AAMI Class", "Clinical Description", "Mean Prob (%)", "MC Std (%)", "Detected Beats"]]
    beat_counts = rec_summary.get("class_counts", {})
    for idx, cls in enumerate(AAMI_CLASSES):
        prob_rows.append(
            [
                cls,
                AAMI_FULL_NAMES[cls],
                f"{mean_probs[idx] * 100:.2f}%",
                f"{std_probs[idx] * 100:.2f}%",
                str(beat_counts.get(cls, 0)),
            ]
        )
    prob_table = Table(prob_rows, colWidths=[0.8 * inch, 2.5 * inch, 1.2 * inch, 1.1 * inch, 1.1 * inch])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(prob_table)
    story.append(Spacer(1, 6))

    prob_png = _build_probability_plot_png(mean_probs, std_probs)
    story.append(RLImage(prob_png, width=6.6 * inch, height=2.4 * inch))
    story.append(Spacer(1, 8))

    # Limitations & Disclaimer
    story.append(Paragraph("3. Methodology Notes, Limitations & Disclaimer", h2_style))
    notes_text = (
        "1) Monte Carlo Dropout provides an approximate measure of predictive uncertainty and is NOT a guarantee of clinical correctness. "
        "Confidence percentages represent softmax probability mass, not clinical probability of disease.<br/>"
        "2) Beat segmentation on unannotated recordings relies on automated R-peak detection, which may degrade on extreme motion artifacts or atypical morphology.<br/>"
        "3) Models were trained and evaluated on the MIT-BIH Arrhythmia Database (single-lead 360 Hz) using patient-wise partitioning."
    )
    story.append(Paragraph(notes_text, body_style))
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>IMPORTANT DISCLAIMER:</b> {disclaimer_text}", disclaimer_style))

    doc.build(story)
    pdf_bytes = buf.getvalue()
    buf.close()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)

    return pdf_bytes

