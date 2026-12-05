"""Signal Preprocessing & Spectral Noise Analysis page."""

from __future__ import annotations

import streamlit as st

from preprocessing.signal_preprocessing import preprocess_ecg
from utils.plotting import plot_ecg_waveform, plot_psd_analysis


def render_preprocessing_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]
    sig_cfg = cfg["signal"]

    st.markdown("## ECG Signal Preprocessing")
    st.caption("Non-destructive preprocessing: original uploaded signal is preserved while resampling, normalizing, segmenting, and analyzing spectral noise.")

    if st.session_state["raw_signal"] is None:
        st.warning("No ECG signal is currently loaded. Please upload a recording or load the synthetic demo first.")
        if st.button("Go to ECG Upload", type="primary"):
            st.session_state["current_page"] = "ECG Upload"
            st.rerun()
        return

    with st.expander("Preprocessing Configuration", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            target_fs = st.number_input(
                "Target Sampling Frequency (Hz)",
                min_value=100.0,
                max_value=1000.0,
                value=float(sig_cfg.get("target_fs", 360.0)),
                step=10.0,
            )
            seg_sec = st.slider(
                "Denoiser Segment Duration (s)",
                min_value=2.0,
                max_value=10.0,
                value=float(sig_cfg.get("denoiser_segment_seconds", 5.0)),
                step=0.5,
            )
        with c2:
            norm_method = st.selectbox(
                "Normalization Method",
                options=["zscore", "minmax", "robust", "none"],
                index=0,
            )
            baseline_cutoff = st.slider("Baseline Wander Cutoff (Hz)", 0.2, 1.0, float(sig_cfg.get("baseline_cutoff_hz", 0.5)), 0.05)
        with c3:
            powerline_hz = st.selectbox("Powerline Notch Target (Hz)", [60.0, 50.0], index=0)
            hf_cutoff = st.slider("High-Frequency Noise Cutoff (Hz)", 30.0, 60.0, float(sig_cfg.get("high_freq_cutoff_hz", 40.0)), 5.0)

    if st.button("Run Signal Preprocessing", type="primary"):
        with st.spinner("Running validation, interpolation, resampling, normalization, and spectral noise analysis..."):
            prep_res = preprocess_ecg(
                raw_signal=st.session_state["raw_signal"],
                orig_fs=st.session_state["orig_fs"],
                target_fs=target_fs,
                normalization=norm_method,
                segment_seconds=seg_sec,
                baseline_cutoff_hz=baseline_cutoff,
                powerline_hz=powerline_hz,
                high_freq_cutoff_hz=hf_cutoff,
            )
            st.session_state["preprocessing_result"] = prep_res
            st.session_state["denoising_result"] = None
            st.session_state["classification_result"] = None
            st.success("Preprocessing completed while preserving the original uploaded ECG.")

    prep = st.session_state.get("preprocessing_result")
    if prep is None:
        st.info("Click **Run Signal Preprocessing** above to inspect processed waveforms and noise spectrum.")
        return

    na = prep["noise_analysis"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Missing Interpolated", f"{prep['n_missing_interpolated']}")
    m2.metric("Processed Samples", f"{prep['processed_length']:,}")
    m3.metric("U-Net Windows", f"{len(prep['segments'])} × {prep['segment_length']}")
    m4.metric("Baseline Wander Ratio", f"{na['baseline_wander_power_ratio']*100:.2f}%")
    m5.metric("HF Noise (>40Hz) Ratio", f"{na['high_freq_noise_ratio']*100:.2f}%")

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            plot_ecg_waveform(
                prep["original_signal"],
                fs=prep["orig_fs"],
                title="Original Preserved Signal",
                dark_mode=dark_mode,
                height=310,
            ),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            plot_ecg_waveform(
                prep["processed_signal"],
                fs=prep["target_fs"],
                title=f"Preprocessed Signal ({prep['target_fs']:.0f} Hz, {prep['normalization']})",
                dark_mode=dark_mode,
                height=310,
            ),
            use_container_width=True,
        )

    st.plotly_chart(
        plot_psd_analysis(na["psd_freqs"], na["psd_values"], dark_mode=dark_mode),
        use_container_width=True,
    )

    st.markdown(
        f"""
        <div class="ecg-card">
            <strong>Spectral Noise Diagnostics:</strong>
            50 Hz Powerline Ratio: <code>{na['powerline_50hz_ratio']*100:.2f}%</code> |
            60 Hz Powerline Ratio: <code>{na['powerline_60hz_ratio']*100:.2f}%</code> |
            Diagnostic ECG Band (0.5–40 Hz) Power: <code>{na['ecg_inband_power_ratio']*100:.2f}%</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Proceed to AI Denoising (1D U-Net) →", type="primary"):
        st.session_state["current_page"] = "AI Denoising"
        st.rerun()

