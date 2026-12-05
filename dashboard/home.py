"""Home Dashboard page for ECG Intelligence."""

from __future__ import annotations

import streamlit as st

from dashboard.theme import check_models_status
from preprocessing.noise_generation import generate_synthetic_ecg_demo
from utils.helpers import get_device_summary
from utils.plotting import plot_ecg_waveform


def render_home_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]
    status = check_models_status(cfg)
    dev_info = get_device_summary()

    st.markdown(
        """
        <div class="ecg-card">
            <h3 style="margin-top:0;">Noise-Aware ECG Denoising & Multi-Class Arrhythmia Detection</h3>
            <p style="margin-bottom:8px;">
                An end-to-end biomedical deep learning system combining a <strong>1D U-Net</strong> waveform denoiser,
                a <strong>CNN-BiLSTM-Attention</strong> 5-class AAMI arrhythmia classifier, and
                <strong>Monte Carlo Dropout</strong> uncertainty estimation.
            </p>
            <span class="ecg-badge badge-warn">ACADEMIC RESEARCH PROTOTYPE — NOT A CLINICAL DIAGNOSTIC DEVICE</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top 4 KPI metric cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="ecg-metric-card">
                <div class="ecg-metric-label">ECG Signals Analyzed</div>
                <div class="ecg-metric-value">{st.session_state['analyses_count']}</div>
                <div class="ecg-metric-sub">Session Pipeline Runs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ecg-metric-card">
                <div class="ecg-metric-label">Total Arrhythmia Classes</div>
                <div class="ecg-metric-value">5 Classes</div>
                <div class="ecg-metric-sub">AAMI EC57: N, S, V, F, Q</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        u_stat = status["unet_status"]
        u_cls = "badge-ok" if u_stat == "Model Loaded" else "badge-warn"
        u_sub = (
            f"Epoch {status['unet_meta'].get('epoch', '-')}, Val SNR {status['unet_meta'].get('val_snr_db', 0):.1f} dB"
            if u_stat == "Model Loaded" and status["unet_meta"].get("val_snr_db") is not None
            else "Run training/train_unet.py"
        )
        st.markdown(
            f"""
            <div class="ecg-metric-card">
                <div class="ecg-metric-label">Denoising Model Status</div>
                <div class="ecg-metric-value"><span class="ecg-badge {u_cls}">{u_stat}</span></div>
                <div class="ecg-metric-sub">{u_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        c_stat = status["classifier_status"]
        c_cls = "badge-ok" if c_stat == "Model Loaded" else "badge-warn"
        c_sub = (
            f"Epoch {status['classifier_meta'].get('epoch', '-')}, Val F1 {status['classifier_meta'].get('val_macro_f1', 0):.3f}"
            if c_stat == "Model Loaded" and status["classifier_meta"].get("val_macro_f1") is not None
            else "Run training/train_classifier.py"
        )
        st.markdown(
            f"""
            <div class="ecg-metric-card">
                <div class="ecg-metric-label">Classification Model Status</div>
                <div class="ecg-metric-value"><span class="ecg-badge {c_cls}">{c_stat}</span></div>
                <div class="ecg-metric-sub">{c_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### End-to-End Deep Learning Workflow")
    w_cols = st.columns(6)
    steps = [
        ("1. ECG Input", "CSV / TXT / WFDB / Demo"),
        ("2. Preprocessing", "Interpolate, 360 Hz, Norm"),
        ("3. 1D U-Net", "Deep Signal Denoising"),
        ("4. Beat + CNN-BiLSTM", "Attention Classification"),
        ("5. MC Dropout", "Entropy & Confidence"),
        ("6. Final Analysis", "Dashboard & PDF Report"),
    ]
    for col, (title, sub) in zip(w_cols, steps):
        with col:
            st.markdown(
                f'<div class="workflow-step">{title}<small>{sub}</small></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Quick navigation buttons
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Upload ECG", type="primary", use_container_width=True):
            st.session_state["current_page"] = "ECG Upload"
            st.rerun()
    with b2:
        if st.button("Start Analysis", use_container_width=True):
            if st.session_state["raw_signal"] is not None:
                st.session_state["current_page"] = "Signal Preprocessing"
            else:
                st.session_state["current_page"] = "ECG Upload"
            st.rerun()
    with b3:
        if st.button("View Model Performance", use_container_width=True):
            st.session_state["current_page"] = "Model Performance"
            st.rerun()

    st.markdown("### ECG Signal Preview")
    if st.session_state["raw_signal"] is not None:
        sig = st.session_state["raw_signal"]
        fs = st.session_state["orig_fs"]
        label = (
            f"Loaded Signal: {st.session_state['source_name']} "
            f"({'SYNTHETIC DEMO' if st.session_state['is_synthetic'] else 'Uploaded Record'})"
        )
        fig = plot_ecg_waveform(sig[: int(min(len(sig), fs * 10))], fs=fs, title=label, dark_mode=dark_mode)
    else:
        demo = generate_synthetic_ecg_demo(duration_sec=8.0, fs=360.0, heart_rate=72, noise_intensity="medium", seed=42)
        fig = plot_ecg_waveform(
            demo["noisy_signal"],
            fs=360.0,
            title="Sample Synthetic ECG Preview (Demo Only — Not Real Patient Data)",
            dark_mode=dark_mode,
        )
    st.plotly_chart(fig, use_container_width=True)

    # System, Dataset, and Model Architecture overview cards
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(
            f"""
            <div class="ecg-card">
                <h4 style="margin-top:0;">Dataset & Patient-Wise Split</h4>
                <p style="margin-bottom:6px;">
                    <strong>Dataset:</strong> MIT-BIH Arrhythmia Database (PhysioNet <code>mitdb</code>, 360 Hz, 11-bit resolution).
                </p>
                <p style="margin-bottom:6px;">
                    <strong>Leakage Prevention:</strong> Strict patient-wise partitioning across Training
                    ({len(cfg['dataset']['train_records'])} records), Validation ({len(cfg['dataset']['val_records'])} records),
                    and untouched Test ({len(cfg['dataset']['test_records'])} records).
                </p>
                <p style="margin-bottom:0;">
                    <strong>Compute Backend:</strong> <code>{dev_info['device'].upper()}</code> ({dev_info['device_name']}) | PyTorch {dev_info['torch_version']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            """
            <div class="ecg-card">
                <h4 style="margin-top:0;">Deep Learning Architectures</h4>
                <p style="margin-bottom:6px;">
                    <strong>1D U-Net Denoiser:</strong> 4-level encoder-decoder with Conv1D, BatchNorm, ReLU, and skip connections trained with MSE + L1 + Cosine Waveform Similarity loss.
                </p>
                <p style="margin-bottom:0;">
                    <strong>CNN-BiLSTM-Attention + MC Dropout:</strong> 3-stage 1D CNN morphological extractor, 2-layer Bidirectional LSTM, additive temporal attention, and T-pass Monte Carlo Dropout uncertainty estimation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

