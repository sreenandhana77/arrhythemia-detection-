"""AI Denoising page powered by the trained PyTorch 1D U-Net."""

from __future__ import annotations

import streamlit as st

from dashboard.theme import check_models_status, get_cached_unet
from inference.denoise import ModelNotTrainedError, denoise_ecg_signal
from preprocessing.signal_preprocessing import normalize_signal, preprocess_ecg, resample_signal
from utils.helpers import resolve_path
from utils.plotting import plot_denoising_overlay, plot_denoising_three_panels


def render_denoising_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]
    status = check_models_status(cfg)

    st.markdown("## Noise-Aware ECG Denoising (1D U-Net)")
    st.caption("Deep convolutional encoder-decoder with skip connections trained to reconstruct clean ECG morphology from noisy inputs.")

    if st.session_state["raw_signal"] is None:
        st.warning("No ECG signal loaded. Please upload a recording or load the synthetic demo first.")
        if st.button("Go to ECG Upload", type="primary"):
            st.session_state["current_page"] = "ECG Upload"
            st.rerun()
        return

    if status["unet_status"] != "Model Loaded":
        st.error(
            "1D U-Net model checkpoint is not trained yet (**Training Required**). "
            "The system will not substitute classical filters or random weights."
        )
        st.code("python -m training.train_unet --profile quick", language="powershell")
        return

    if st.button("Run AI Denoising", type="primary"):
        with st.spinner("Running PyTorch 1D U-Net denoising inference..."):
            try:
                if st.session_state["preprocessing_result"] is None:
                    sig_cfg = cfg["signal"]
                    st.session_state["preprocessing_result"] = preprocess_ecg(
                        raw_signal=st.session_state["raw_signal"],
                        orig_fs=st.session_state["orig_fs"],
                        target_fs=float(sig_cfg["target_fs"]),
                        normalization=sig_cfg["default_normalization"],
                        segment_seconds=float(sig_cfg["denoiser_segment_seconds"]),
                    )

                prep = st.session_state["preprocessing_result"]
                aligned_clean = None
                if st.session_state["clean_reference"] is not None:
                    c_resamp = resample_signal(
                        st.session_state["clean_reference"],
                        orig_fs=prep["orig_fs"],
                        target_fs=prep["target_fs"],
                    )
                    aligned_clean = normalize_signal(c_resamp, method=prep["normalization"])
                    aligned_clean = aligned_clean[: len(prep["processed_signal"])]

                unet_path = resolve_path(cfg["paths"]["unet_checkpoint"])
                model, _ = get_cached_unet(unet_path.stat().st_mtime)
                den_res = denoise_ecg_signal(
                    preprocessed_signal=prep["processed_signal"],
                    fs=prep["target_fs"],
                    model=model,
                    config=cfg,
                    clean_reference=aligned_clean,
                )
                den_res["aligned_clean_ref"] = aligned_clean
                st.session_state["denoising_result"] = den_res
                st.session_state["classification_result"] = None
                st.success("1D U-Net denoising completed successfully.")
            except ModelNotTrainedError as err:
                st.error(str(err))
            except Exception as exc:
                st.error(f"Denoising failed: {exc}")

    den = st.session_state.get("denoising_result")
    prep = st.session_state.get("preprocessing_result")
    if den is None or prep is None:
        st.info("Click **Run AI Denoising** to process the ECG through the trained 1D U-Net.")
        return

    metrics = den["metrics"]
    if metrics["has_clean_reference"]:
        st.success("Clean ground-truth reference available — exact SNR, RMSE, and MAE metrics computed.")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("SNR Before", f"{metrics['snr_before_db']:.2f} dB")
        c2.metric("SNR After", f"{metrics['snr_after_db']:.2f} dB")
        c3.metric("SNR Improvement", f"{metrics['snr_improvement_db']:+.2f} dB")
        c4.metric("RMSE", f"{metrics['rmse']:.4f}")
        c5.metric("MAE", f"{metrics['mae']:.4f}")
    else:
        st.info(
            "**No clean ground-truth reference exists for this user recording**, so exact SNR improvement cannot be claimed. "
            "Reference-free spectral quality indicators are reported below:"
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ECG Band Power Before", f"{metrics['inband_power_before']*100:.1f}%")
        c2.metric("ECG Band Power After", f"{metrics['inband_power_after']*100:.1f}%")
        c3.metric("HF Noise Before → After", f"{metrics['hf_noise_before']*100:.1f}% → {metrics['hf_noise_after']*100:.1f}%")
        c4.metric("Removed Noise RMS", f"{metrics['removed_noise_rms']:.4f}")

    st.plotly_chart(
        plot_denoising_three_panels(
            noisy=prep["processed_signal"],
            denoised=den["denoised_signal"],
            removed_noise=den["removed_noise"],
            fs=prep["target_fs"],
            dark_mode=dark_mode,
        ),
        use_container_width=True,
    )

    st.plotly_chart(
        plot_denoising_overlay(
            noisy=prep["processed_signal"],
            denoised=den["denoised_signal"],
            fs=prep["target_fs"],
            clean_ref=den.get("aligned_clean_ref"),
            dark_mode=dark_mode,
        ),
        use_container_width=True,
    )

    if st.button("Proceed to Arrhythmia Detection (CNN-BiLSTM-Attention) →", type="primary"):
        st.session_state["current_page"] = "Arrhythmia Detection"
        st.rerun()

