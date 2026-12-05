"""ECG Analysis Report page and ReportLab PDF export."""

from __future__ import annotations

import uuid
from datetime import datetime

import streamlit as st

from dashboard.theme import check_models_status
from inference.analysis_pipeline import run_complete_ecg_analysis
from preprocessing.label_mapping import AAMI_FULL_NAMES
from utils.helpers import resolve_path
from utils.pdf_generator import generate_ecg_pdf_report


def render_reports_page() -> None:
    cfg = st.session_state["config"]
    status = check_models_status(cfg)

    st.markdown("## ECG Analysis Report (PDF Export)")
    st.caption("Generate a complete downloadable ReportLab PDF report containing waveform visuals, denoising metrics, arrhythmia classification, MC Dropout uncertainty, and disclaimer.")

    if st.session_state["raw_signal"] is None:
        st.warning("No ECG signal loaded. Please upload a recording or load the synthetic demo first.")
        if st.button("Go to ECG Upload", type="primary"):
            st.session_state["current_page"] = "ECG Upload"
            st.rerun()
        return

    if status["unet_status"] != "Model Loaded" or status["classifier_status"] != "Model Loaded":
        st.error("Both trained models are required to generate a full analysis report.")
        return

    # Allow one-click full pipeline execution if user jumped directly to Report page
    if st.session_state.get("classification_result") is None or st.session_state.get("denoising_result") is None:
        st.info("Full pipeline results are not in session yet. Run the complete pipeline below to build your report.")
        if st.button("Run Complete End-to-End Pipeline & Prepare Report", type="primary"):
            with st.spinner("Running full ECG pipeline (Preprocessing → 1D U-Net → CNN-BiLSTM-Attention → MC Dropout → PDF)..."):
                full_res = run_complete_ecg_analysis(
                    raw_signal=st.session_state["raw_signal"],
                    orig_fs=st.session_state["orig_fs"],
                    source_name=st.session_state["source_name"] or "Uploaded ECG",
                    is_synthetic=st.session_state["is_synthetic"],
                    clean_reference=st.session_state.get("clean_reference"),
                    reference_r_peaks=st.session_state.get("reference_r_peaks"),
                    generate_pdf=True,
                    config=cfg,
                )
                st.session_state["preprocessing_result"] = full_res["preprocessing"]
                st.session_state["denoising_result"] = full_res["denoising"]
                st.session_state["classification_result"] = full_res["classification"]
                st.session_state["analysis_id"] = full_res["analysis_id"]
                st.session_state["analysis_timestamp"] = full_res["timestamp"]
                st.session_state["pdf_bytes"] = full_res["pdf_bytes"]
                st.session_state["analyses_count"] += 1
                st.rerun()
        return

    prep = st.session_state["preprocessing_result"]
    den = st.session_state["denoising_result"]
    cls_res = st.session_state["classification_result"]

    if not cls_res.get("success", False):
        st.error(cls_res.get("warning", "Cannot generate report because beat classification did not succeed."))
        return

    if not st.session_state.get("analysis_id"):
        st.session_state["analysis_id"] = f"ECG-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
        st.session_state["analysis_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    analysis_payload = {
        "analysis_id": st.session_state["analysis_id"],
        "timestamp": st.session_state["analysis_timestamp"],
        "input_metadata": {
            "source_name": st.session_state["source_name"],
            "is_synthetic": st.session_state["is_synthetic"],
            "orig_fs": st.session_state["orig_fs"],
        },
        "preprocessing": prep,
        "denoising": den,
        "classification": cls_res,
    }

    rec = cls_res["recording_summary"]
    den_m = den["metrics"]
    st.markdown(
        f"""
        <div class="ecg-card">
            <h4 style="margin-top:0;">Report Summary Preview — {st.session_state['analysis_id']}</h4>
            <p><strong>Source:</strong> {st.session_state['source_name']} ({'SYNTHETIC DEMO' if st.session_state['is_synthetic'] else 'Uploaded Record'})</p>
            <p><strong>Duration:</strong> {prep['duration_sec']:.2f} s @ {prep['target_fs']:.0f} Hz | <strong>Beats Analyzed:</strong> {rec['num_beats']}</p>
            <p><strong>Denoising:</strong> 1D U-Net | {f"SNR {den_m['snr_before_db']:.2f} → {den_m['snr_after_db']:.2f} dB ({den_m['snr_improvement_db']:+.2f} dB)" if den_m['has_clean_reference'] else f"ECG In-Band Power {den_m['inband_power_before']*100:.1f}% → {den_m['inband_power_after']*100:.1f}% (Reference-Free)"}</p>
            <p><strong>Dominant Class:</strong> {rec['dominant_class']} ({AAMI_FULL_NAMES[rec['dominant_class']]}) | <strong>Confidence:</strong> {rec['confidence']*100:.1f}% | <strong>Uncertainty:</strong> {rec['uncertainty_level']} ({rec['uncertainty_score']*100:.1f}%)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("pdf_bytes") is None:
        out_path = resolve_path(cfg["paths"]["reports_dir"]) / f"{st.session_state['analysis_id']}.pdf"
        st.session_state["pdf_bytes"] = generate_ecg_pdf_report(analysis_payload, config=cfg, output_path=out_path)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.download_button(
            label="Download ECG Analysis Report",
            data=st.session_state["pdf_bytes"],
            file_name=f"{st.session_state['analysis_id']}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with col2:
        if st.button("Regenerate Fresh PDF", use_container_width=False):
            out_path = resolve_path(cfg["paths"]["reports_dir"]) / f"{st.session_state['analysis_id']}.pdf"
            st.session_state["pdf_bytes"] = generate_ecg_pdf_report(analysis_payload, config=cfg, output_path=out_path)
            st.success("PDF regenerated.")

    st.warning(cfg["app"]["disclaimer"])

