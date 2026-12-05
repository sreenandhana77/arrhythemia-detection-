"""Multi-Class Arrhythmia Detection page using CNN-BiLSTM-Attention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.theme import check_models_status, get_cached_classifier, get_cached_unet
from inference.classify import classify_denoised_ecg
from inference.denoise import ModelNotTrainedError, denoise_ecg_signal
from preprocessing.label_mapping import AAMI_CLASSES, AAMI_FULL_NAMES, get_mapping_table
from preprocessing.signal_preprocessing import normalize_signal, preprocess_ecg, resample_signal
from utils.helpers import resolve_path
from utils.plotting import plot_beat_with_attention, plot_class_probabilities, plot_ecg_waveform


def render_classification_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]
    status = check_models_status(cfg)

    st.markdown("## Multi-Class Arrhythmia Detection (CNN-BiLSTM-Attention)")
    st.caption("Beat-level R-peak segmentation followed by 5-class AAMI classification with temporal attention and Monte Carlo Dropout.")

    if st.session_state["raw_signal"] is None:
        st.warning("No ECG signal loaded. Please upload a recording or load the synthetic demo first.")
        if st.button("Go to ECG Upload", type="primary"):
            st.session_state["current_page"] = "ECG Upload"
            st.rerun()
        return

    if status["classifier_status"] != "Model Loaded" or status["unet_status"] != "Model Loaded":
        st.error(
            "Trained checkpoints are required before running arrhythmia detection. "
            f"Denoiser: **{status['unet_status']}**, Classifier: **{status['classifier_status']}**."
        )
        st.code(
            "python -m training.train_unet --profile quick\npython -m training.train_classifier --profile quick",
            language="powershell",
        )
        return

    with st.expander("Inference & R-Peak Segmentation Settings", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            mc_passes = st.slider(
                "Monte Carlo Dropout Forward Passes",
                min_value=int(cfg["uncertainty"].get("min_mc_passes", 10)),
                max_value=int(cfg["uncertainty"].get("max_mc_passes", 100)),
                value=int(cfg["uncertainty"].get("default_mc_passes", 25)),
                step=5,
            )
        with c2:
            st.info(
                "On unannotated recordings, R-peaks are localized automatically via NeuroKit2 (Pan-Tompkins fallback). "
                "Severe motion artifacts or paced/bizarre QRS complexes can cause missed or spurious R-peaks."
            )

    if st.button("Run Arrhythmia Classification", type="primary"):
        with st.spinner("Segmenting heartbeats and running CNN-BiLSTM-Attention with MC Dropout..."):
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

                if st.session_state["denoising_result"] is None:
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
                    u_model, _ = get_cached_unet(unet_path.stat().st_mtime)
                    den_res = denoise_ecg_signal(
                        preprocessed_signal=prep["processed_signal"],
                        fs=prep["target_fs"],
                        model=u_model,
                        config=cfg,
                        clean_reference=aligned_clean,
                    )
                    den_res["aligned_clean_ref"] = aligned_clean
                    st.session_state["denoising_result"] = den_res

                den = st.session_state["denoising_result"]
                clf_path = resolve_path(cfg["paths"]["classifier_checkpoint"])
                c_model, _ = get_cached_classifier(clf_path.stat().st_mtime)

                ref_peaks = st.session_state.get("reference_r_peaks")
                if ref_peaks is not None and abs(prep["orig_fs"] - prep["target_fs"]) > 1e-6:
                    ref_peaks = np.round(ref_peaks * (prep["target_fs"] / prep["orig_fs"])).astype(np.int64)

                cls_res = classify_denoised_ecg(
                    denoised_signal=den["denoised_signal"],
                    fs=prep["target_fs"],
                    model=c_model,
                    config=cfg,
                    mc_passes=mc_passes,
                    reference_r_peaks=ref_peaks,
                )
                st.session_state["classification_result"] = cls_res
                st.session_state["analyses_count"] += 1
                st.success("Beat-level and recording-level arrhythmia classification completed.")
            except ModelNotTrainedError as err:
                st.error(str(err))
            except Exception as exc:
                st.error(f"Classification failed: {exc}")

    cls_res = st.session_state.get("classification_result")
    den = st.session_state.get("denoising_result")
    prep = st.session_state.get("preprocessing_result")
    if cls_res is None or den is None or prep is None:
        st.info("Click **Run Arrhythmia Classification** to detect R-peaks and classify every heartbeat.")
        return

    if not cls_res.get("success", False):
        st.warning(cls_res.get("warning", "Unable to classify signal."))
        return

    for w in cls_res.get("warnings", []):
        st.warning(w)

    rec = cls_res["recording_summary"]
    hr = cls_res.get("heart_rate_bpm")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recording Dominant Class", f"{rec['dominant_class']} ({rec['dominant_name']})")
    c2.metric("Detected Beats", f"{rec['num_beats']}")
    c3.metric("Estimated Heart Rate", f"{hr:.1f} BPM" if hr is not None else "N/A")
    c4.metric("Recording Confidence", f"{rec['confidence']*100:.1f}%")

    st.caption(
        f"**Aggregation Method:** {rec['aggregation_method']} | "
        f"**R-Peak Method:** `{cls_res['peak_detection_method']}`"
    )

    st.plotly_chart(
        plot_ecg_waveform(
            den["denoised_signal"],
            fs=prep["target_fs"],
            title="Denoised ECG with Detected R-Peaks",
            r_peaks=cls_res["valid_peaks"],
            dark_mode=dark_mode,
        ),
        use_container_width=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            plot_class_probabilities(
                AAMI_CLASSES,
                mean_probs=np.asarray(rec["mean_probs"]),
                std_probs=np.asarray(rec["std_probs"]),
                title="Recording-Level Mean Class Probabilities",
                dark_mode=dark_mode,
            ),
            use_container_width=True,
        )
    with col_b:
        rep_idx = st.number_input(
            "Inspect Individual Heartbeat #",
            min_value=1,
            max_value=len(cls_res["beat_results"]),
            value=int(cls_res["representative_beat_index"]) + 1,
            step=1,
        ) - 1
        beat_info = cls_res["beat_results"][rep_idx]
        attn = cls_res["mc_results"].get("mean_attention")
        attn_vec = attn[rep_idx] if attn is not None else None
        st.plotly_chart(
            plot_beat_with_attention(
                cls_res["beats"][rep_idx],
                attention_weights=attn_vec,
                fs=prep["target_fs"],
                title=f"Beat #{rep_idx+1} (t={beat_info['time_sec']:.2f}s) — Pred: {beat_info['predicted_class']} ({beat_info['confidence']*100:.1f}%)",
                dark_mode=dark_mode,
            ),
            use_container_width=True,
        )

    st.markdown("### Beat-by-Beat Classification Table")
    beat_rows = []
    for b in cls_res["beat_results"]:
        beat_rows.append(
            {
                "Beat #": b["beat_index"],
                "Time (s)": round(b["time_sec"], 3),
                "Predicted Class": f"{b['predicted_class']} - {b['predicted_name']}",
                "Confidence (%)": round(b["confidence"] * 100.0, 2),
                "Uncertainty (%)": round(b["uncertainty_score"] * 100.0, 2),
                "Stability (%)": round(b["prediction_stability"] * 100.0, 1),
                "Uncertainty Level": b["uncertainty_level"],
            }
        )
    st.dataframe(pd.DataFrame(beat_rows), use_container_width=True)

    with st.expander("Documented MIT-BIH → AAMI EC57 Class Mapping"):
        st.dataframe(pd.DataFrame(get_mapping_table()), use_container_width=True)

    if st.button("Inspect Uncertainty Analysis →", type="primary"):
        st.session_state["current_page"] = "Uncertainty Analysis"
        st.rerun()

