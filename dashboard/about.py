"""About Project page explaining biomedical concepts, deep learning architectures, and academic scope."""

from __future__ import annotations

import streamlit as st


def render_about_page() -> None:
    cfg = st.session_state["config"]

    st.markdown("## About ECG Intelligence")
    st.caption(
        "Noise-Aware ECG Denoising and Multi-Class Arrhythmia Detection Using 1D U-Net "
        "and CNN-BiLSTM-Attention with Uncertainty Estimation"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="ecg-card">
                <h4 style="margin-top:0;">Problem Statement</h4>
                <p>
                    Real-world Electrocardiogram (ECG) recordings acquired in ambulatory or wearable settings are
                    frequently corrupted by baseline wander, 50/60 Hz powerline interference, and high-frequency
                    muscle (EMG) noise. Classical rigid bandpass filters can distort clinically meaningful ST-segments
                    and QRS morphology, while standard classifiers output overconfident predictions without signaling
                    when a waveform is ambiguous or corrupted.
                </p>
                <h4>Proposed Solution</h4>
                <p>
                    A two-stage deep learning pipeline: (1) a <strong>1D U-Net</strong> reconstructs clean ECG waveforms
                    from multi-noise inputs while preserving P-QRS-T morphology; (2) a <strong>CNN-BiLSTM-Attention</strong>
                    network classifies individual heartbeats into 5 AAMI classes (N, S, V, F, Q) while
                    <strong>Monte Carlo Dropout</strong> quantifies predictive uncertainty.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ecg-card">
                <h4 style="margin-top:0;">Project Objectives & Expected Outcomes</h4>
                <ul>
                    <li>Perform non-destructive ECG validation, resampling (360 Hz), normalization, and spectral noise analysis.</li>
                    <li>Train and evaluate a PyTorch 1D U-Net on paired noisy-clean MIT-BIH ECG segments.</li>
                    <li>Implement strict patient-wise train/validation/test partitioning to prevent data leakage.</li>
                    <li>Classify heartbeats into the 5 AAMI EC57 categories using CNN-BiLSTM-Attention.</li>
                    <li>Quantify predictive entropy, variance, confidence, and stability via Monte Carlo Dropout.</li>
                    <li>Deliver an interactive biomedical dashboard with ReportLab PDF export.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Core Biomedical & Deep Learning Concepts")
    concepts = [
        ("What is ECG?", "An electrocardiogram records the heart's electrical depolarization and repolarization cycles (P wave, QRS complex, T wave). Morphological and rhythm variations indicate cardiac arrhythmias."),
        ("What is ECG Noise & Why Denoise?", "Baseline wander (<0.5 Hz from respiration/electrode motion), 50/60 Hz powerline hum, and >20 Hz muscle (EMG) noise obscure P/T waves and trigger false arrhythmia detections."),
        ("What is 1D U-Net?", "A symmetric 1D convolutional encoder-decoder with skip connections. Downsampling captures global rhythm context while skip connections preserve fine QRS peak timing and waveform amplitude."),
        ("Why CNN + BiLSTM + Attention?", "1D CNN layers extract local QRS/P/T morphological features; Bidirectional LSTM captures forward/backward temporal sequence patterns; trainable Attention focuses on the most diagnostic beat segments."),
        ("What is Monte Carlo Dropout?", "Keeping Dropout active during inference across T stochastic forward passes approximates Bayesian posterior sampling, revealing prediction variance and predictive entropy H(p) = -Σ p(c) log p(c)."),
        ("Why 5-Class AAMI Classification?", "AAMI EC57 standardizes MIT-BIH beat annotations into N (Normal), S (Supraventricular), V (Ventricular), F (Fusion), and Q (Unknown/Paced) for clinically consistent benchmarking."),
    ]
    cols = st.columns(2)
    for idx, (title, desc) in enumerate(concepts):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="ecg-card">
                    <h4 style="margin-top:0;">{title}</h4>
                    <p style="margin-bottom:0;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    col_t, col_l = st.columns(2)
    with col_t:
        st.markdown(
            """
            <div class="ecg-card">
                <h4 style="margin-top:0;">Technology Stack & Dataset</h4>
                <ul>
                    <li><strong>Deep Learning:</strong> PyTorch (CUDA auto-detection, CPU fallback)</li>
                    <li><strong>Signal Processing:</strong> NumPy, SciPy, NeuroKit2, WFDB</li>
                    <li><strong>Evaluation & ML:</strong> Scikit-learn, Pandas, Joblib</li>
                    <li><strong>Visualization & UI:</strong> Streamlit, Plotly, Matplotlib</li>
                    <li><strong>Reporting:</strong> ReportLab PDF</li>
                    <li><strong>Dataset:</strong> MIT-BIH Arrhythmia Database (PhysioNet <code>mitdb</code> v1.0.0)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_l:
        st.markdown(
            """
            <div class="ecg-card">
                <h4 style="margin-top:0;">Limitations & Future Enhancements</h4>
                <ul>
                    <li><strong>Limitations:</strong> Academic research prototype trained on single-lead MIT-BIH 360 Hz data; automated R-peak detection may degrade on extreme artifacts; MC Dropout is an approximate uncertainty method.</li>
                    <li><strong>Future Enhancements:</strong> Multi-lead (12-lead) fusion, rhythm-level sequence transformers for AFib/VT episodes, temperature-scaling calibration, and edge ONNX deployment.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.error(cfg["app"]["disclaimer"])

