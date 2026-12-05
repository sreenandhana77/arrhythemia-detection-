"""Interactive Plotly visualizations styled for ECG Intelligence (dark & light themes)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _theme_palette(dark_mode: bool = True) -> Dict[str, str]:
    if dark_mode:
        return {
            "bg": "rgba(11, 18, 32, 0.0)",
            "paper": "rgba(15, 23, 42, 0.72)",
            "grid": "rgba(148, 163, 184, 0.14)",
            "text": "#E2E8F0",
            "muted": "#94A3B8",
            "cyan": "#22D3EE",
            "teal": "#14B8A6",
            "purple": "#A855F7",
            "amber": "#F59E0B",
            "rose": "#F43F5E",
            "green": "#10B981",
        }
    return {
        "bg": "rgba(255, 255, 255, 0.0)",
        "paper": "rgba(248, 250, 252, 0.95)",
        "grid": "rgba(100, 116, 139, 0.15)",
        "text": "#0F172A",
        "muted": "#475569",
        "cyan": "#0284C7",
        "teal": "#0D9488",
        "purple": "#7C3AED",
        "amber": "#D97706",
        "rose": "#E11D48",
        "green": "#059669",
    }


def _apply_layout(
    fig: go.Figure,
    title: str,
    dark_mode: bool = True,
    height: int = 360,
    x_title: str = "",
    y_title: str = "",
) -> go.Figure:
    pal = _theme_palette(dark_mode)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=pal["text"])),
        height=height,
        paper_bgcolor=pal["paper"],
        plot_bgcolor=pal["bg"],
        font=dict(color=pal["text"], family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(l=52, r=24, t=46, b=44),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(title=x_title, gridcolor=pal["grid"], zerolinecolor=pal["grid"]),
        yaxis=dict(title=y_title, gridcolor=pal["grid"], zerolinecolor=pal["grid"]),
    )
    return fig


def plot_ecg_waveform(
    signal: np.ndarray,
    fs: float,
    title: str = "ECG Waveform",
    r_peaks: Optional[np.ndarray] = None,
    dark_mode: bool = True,
    max_points: int = 4000,
    height: int = 330,
) -> go.Figure:
    """Plot a single ECG waveform with optional R-peak markers."""
    pal = _theme_palette(dark_mode)
    sig = np.asarray(signal, dtype=np.float64)
    step = max(1, len(sig) // max_points)
    idx = np.arange(0, len(sig), step)
    t = idx / float(fs)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t,
            y=sig[idx],
            mode="lines",
            name="ECG Signal",
            line=dict(color=pal["cyan"], width=1.8),
        )
    )

    if r_peaks is not None and len(r_peaks) > 0:
        rp = np.asarray(r_peaks, dtype=np.int64)
        rp = rp[(rp >= 0) & (rp < len(sig))]
        fig.add_trace(
            go.Scatter(
                x=rp / float(fs),
                y=sig[rp],
                mode="markers",
                name="Detected R-Peaks",
                marker=dict(color=pal["rose"], size=7, symbol="diamond"),
            )
        )

    return _apply_layout(
        fig,
        title=title,
        dark_mode=dark_mode,
        height=height,
        x_title="Time (seconds)",
        y_title="Amplitude",
    )


def plot_psd_analysis(
    freqs: np.ndarray,
    psd: np.ndarray,
    dark_mode: bool = True,
    height: int = 300,
) -> go.Figure:
    """Plot Welch Power Spectral Density highlighting baseline, ECG, and HF noise bands."""
    pal = _theme_palette(dark_mode)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=10.0 * np.log10(np.maximum(psd, 1e-12)),
            mode="lines",
            name="PSD (dB/Hz)",
            line=dict(color=pal["teal"], width=2.0),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.14)",
        )
    )
    fig.add_vrect(x0=0, x1=0.5, fillcolor=pal["amber"], opacity=0.10, line_width=0, annotation_text="Baseline")
    fig.add_vrect(x0=0.5, x1=40.0, fillcolor=pal["cyan"], opacity=0.06, line_width=0, annotation_text="ECG Band")
    return _apply_layout(
        fig,
        title="Spectral Noise Analysis (Welch PSD)",
        dark_mode=dark_mode,
        height=height,
        x_title="Frequency (Hz)",
        y_title="Power / Frequency (dB/Hz)",
    )


def plot_denoising_three_panels(
    noisy: np.ndarray,
    denoised: np.ndarray,
    removed_noise: np.ndarray,
    fs: float,
    dark_mode: bool = True,
    max_points: int = 3600,
) -> go.Figure:
    """Plot 3 synchronized waveforms: Original Noisy ECG, 1D U-Net Denoised ECG, Removed Noise."""
    pal = _theme_palette(dark_mode)
    step = max(1, len(noisy) // max_points)
    idx = np.arange(0, len(noisy), step)
    t = idx / float(fs)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "1. Original Noisy ECG Input",
            "2. 1D U-Net Denoised ECG Output",
            "3. Estimated Removed Noise (Noisy - Denoised)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=t, y=noisy[idx], name="Noisy ECG", line=dict(color=pal["amber"], width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=denoised[idx], name="Denoised ECG", line=dict(color=pal["cyan"], width=1.7)),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=removed_noise[idx], name="Removed Noise", line=dict(color=pal["purple"], width=1.2)),
        row=3,
        col=1,
    )

    fig.update_layout(
        height=620,
        paper_bgcolor=pal["paper"],
        plot_bgcolor=pal["bg"],
        font=dict(color=pal["text"], family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(l=54, r=24, t=54, b=44),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    for r in (1, 2, 3):
        fig.update_xaxes(gridcolor=pal["grid"], row=r, col=1)
        fig.update_yaxes(gridcolor=pal["grid"], row=r, col=1)
    fig.update_xaxes(title_text="Time (seconds)", row=3, col=1)
    return fig


def plot_denoising_overlay(
    noisy: np.ndarray,
    denoised: np.ndarray,
    fs: float,
    clean_ref: Optional[np.ndarray] = None,
    dark_mode: bool = True,
) -> go.Figure:
    """Overlay noisy vs denoised (and optional clean reference) ECG signals."""
    pal = _theme_palette(dark_mode)
    step = max(1, len(noisy) // 3600)
    idx = np.arange(0, len(noisy), step)
    t = idx / float(fs)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t,
            y=noisy[idx],
            name="Original Noisy",
            line=dict(color=pal["amber"], width=1.2),
            opacity=0.65,
        )
    )
    if clean_ref is not None and len(clean_ref) == len(noisy):
        fig.add_trace(
            go.Scatter(
                x=t,
                y=clean_ref[idx],
                name="Clean Reference",
                line=dict(color=pal["green"], width=1.4, dash="dot"),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=denoised[idx],
            name="1D U-Net Denoised",
            line=dict(color=pal["cyan"], width=2.0),
        )
    )
    return _apply_layout(
        fig,
        title="Before vs After 1D U-Net Denoising Overlay",
        dark_mode=dark_mode,
        height=350,
        x_title="Time (seconds)",
        y_title="Normalized Amplitude",
    )


def plot_beat_with_attention(
    beat_signal: np.ndarray,
    attention_weights: Optional[np.ndarray],
    fs: float,
    title: str = "Representative Heartbeat & Temporal Attention",
    dark_mode: bool = True,
) -> go.Figure:
    """Plot a single 256-sample heartbeat and overlay upsampled attention intensity."""
    pal = _theme_palette(dark_mode)
    t_ms = (np.arange(len(beat_signal)) / float(fs)) * 1000.0
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=t_ms, y=beat_signal, name="Beat Waveform", line=dict(color=pal["cyan"], width=2.2)),
        secondary_y=False,
    )
    if attention_weights is not None and len(attention_weights) > 0:
        x_attn = np.linspace(t_ms[0], t_ms[-1], len(attention_weights))
        attn_interp = np.interp(t_ms, x_attn, attention_weights)
        fig.add_trace(
            go.Scatter(
                x=t_ms,
                y=attn_interp,
                name="Attention Weight",
                line=dict(color=pal["purple"], width=1.6),
                fill="tozeroy",
                fillcolor="rgba(168, 85, 247, 0.20)",
            ),
            secondary_y=True,
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=pal["text"])),
        height=320,
        paper_bgcolor=pal["paper"],
        plot_bgcolor=pal["bg"],
        font=dict(color=pal["text"], family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(l=50, r=50, t=46, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(title_text="Beat Window Time (ms)", gridcolor=pal["grid"])
    fig.update_yaxes(title_text="Normalized Amplitude", gridcolor=pal["grid"], secondary_y=False)
    fig.update_yaxes(title_text="Attention Weight", showgrid=False, secondary_y=True)
    return fig


def plot_class_probabilities(
    class_names: Sequence[str],
    mean_probs: np.ndarray,
    std_probs: Optional[np.ndarray] = None,
    title: str = "AAMI 5-Class Arrhythmia Probability Distribution (MC Dropout)",
    dark_mode: bool = True,
) -> go.Figure:
    """Plot class probabilities with optional +/- 1 SD uncertainty error bars."""
    pal = _theme_palette(dark_mode)
    colors = [pal["cyan"], pal["teal"], pal["rose"], pal["amber"], pal["purple"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=list(class_names),
            y=np.asarray(mean_probs) * 100.0,
            error_y=dict(type="data", array=np.asarray(std_probs) * 100.0, visible=True)
            if std_probs is not None
            else None,
            marker_color=colors[: len(class_names)],
            text=[f"{p * 100:.1f}%" for p in mean_probs],
            textposition="outside",
        )
    )
    fig.update_yaxes(range=[0, 112])
    return _apply_layout(
        fig,
        title=title,
        dark_mode=dark_mode,
        height=350,
        x_title="AAMI Arrhythmia Class",
        y_title="Mean Probability (%)",
    )


def plot_training_history(
    history: Dict[str, List[float]],
    title: str = "Training & Validation Curves",
    dark_mode: bool = True,
) -> go.Figure:
    """Plot training/validation loss (and accuracy if present) across epochs."""
    pal = _theme_palette(dark_mode)
    has_acc = "train_acc" in history and "val_acc" in history
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))

    if has_acc:
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Loss Curve", "Accuracy Curve"),
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=history["train_loss"], name="Train Loss", line=dict(color=pal["cyan"], width=2)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=epochs, y=history["val_loss"], name="Val Loss", line=dict(color=pal["amber"], width=2)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100 for v in history["train_acc"]],
                name="Train Acc (%)",
                line=dict(color=pal["teal"], width=2),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v * 100 for v in history["val_acc"]],
                name="Val Acc (%)",
                line=dict(color=pal["purple"], width=2),
            ),
            row=1,
            col=2,
        )
        fig.update_layout(
            title=dict(text=title, font=dict(size=15, color=pal["text"])),
            height=360,
            paper_bgcolor=pal["paper"],
            plot_bgcolor=pal["bg"],
            font=dict(color=pal["text"], family="Inter, Segoe UI, sans-serif", size=12),
            margin=dict(l=48, r=24, t=54, b=42),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
        )
        fig.update_xaxes(title_text="Epoch", gridcolor=pal["grid"])
        fig.update_yaxes(gridcolor=pal["grid"])
        return fig

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("train_loss", []), name="Train Loss", line=dict(color=pal["cyan"], width=2))
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("val_loss", []), name="Val Loss", line=dict(color=pal["amber"], width=2))
    )
    return _apply_layout(fig, title=title, dark_mode=dark_mode, height=340, x_title="Epoch", y_title="Loss")


def plot_confusion_matrix(
    cm: np.ndarray | List[List[int]],
    class_names: Sequence[str],
    dark_mode: bool = True,
) -> go.Figure:
    """Plot interactive confusion matrix heatmap."""
    pal = _theme_palette(dark_mode)
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    cm_norm = cm_arr / row_sums
    text_labels = [
        [f"{cm_arr[i, j]}\n({cm_norm[i, j]*100:.1f}%)" for j in range(len(class_names))]
        for i in range(len(class_names))
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_norm,
            x=list(class_names),
            y=list(class_names),
            text=text_labels,
            texttemplate="%{text}",
            colorscale="Teal",
            zmin=0.0,
            zmax=1.0,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_layout(
        fig,
        title="Test Set Confusion Matrix (Row-Normalized)",
        dark_mode=dark_mode,
        height=400,
        x_title="Predicted AAMI Class",
        y_title="True AAMI Class",
    )


def plot_reliability_diagram(
    calibration: Dict[str, Any],
    dark_mode: bool = True,
) -> go.Figure:
    """Plot calibration reliability diagram vs ideal diagonal."""
    pal = _theme_palette(dark_mode)
    centers = calibration["bin_centers"]
    accs = calibration["bin_accuracies"]
    counts = calibration["bin_counts"]
    valid = [i for i, c in enumerate(counts) if c > 0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Ideal Calibration",
            line=dict(color=pal["muted"], dash="dash"),
        )
    )
    fig.add_trace(
        go.Bar(
            x=[centers[i] for i in valid],
            y=[accs[i] for i in valid],
            name="Observed Accuracy",
            marker_color=pal["cyan"],
            width=0.08,
            opacity=0.82,
        )
    )
    ece = calibration.get("ece", 0.0)
    return _apply_layout(
        fig,
        title=f"Reliability Diagram (ECE = {ece:.4f})",
        dark_mode=dark_mode,
        height=340,
        x_title="Confidence Bin",
        y_title="Empirical Accuracy",
    )

