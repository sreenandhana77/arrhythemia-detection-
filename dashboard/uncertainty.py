"""Monte Carlo Dropout Uncertainty Analysis page."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import load_evaluation_json
from models.uncertainty import classify_uncertainty_level
from preprocessing.label_mapping import AAMI_CLASSES, AAMI_FULL_NAMES
from utils.plotting import plot_class_probabilities, plot_reliability_diagram


def render_uncertainty_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]
    cls_res = st.session_state.get("classification_result")

    st.markdown("## Monte Carlo Dropout Uncertainty Analysis")
    st.caption(
        "Approximate Bayesian uncertainty estimation via T stochastic forward passes with Dropout active. "
        "Note: MC Dropout is an approximate uncertainty method and is not a guarantee of clinical reliability."
    )

    if cls_res is None or not cls_res.get("success", False):
        st.warning("No classification results available yet. Run Arrhythmia Detection first.")
        if st.button("Go to Arrhythmia Detection", type="primary"):
            st.session_state["current_page"] = "Arrhythmia Detection"
            st.rerun()
        return

    with st.expander("Configurable Uncertainty Thresholds", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            low_max = st.slider(
                "LOW UNCERTAINTY Upper Threshold (Normalized Entropy)",
                0.10,
                0.50,
                float(cfg["uncertainty"].get("low_uncertainty_max", 0.30)),
                0.05,
            )
        with c2:
            mod_max = st.slider(
                "MODERATE UNCERTAINTY Upper Threshold (Normalized Entropy)",
                low_max + 0.05,
                0.90,
                max(low_max + 0.10, float(cfg["uncertainty"].get("moderate_uncertainty_max", 0.60))),
                0.05,
            )

    rec = cls_res["recording_summary"]
    mc = cls_res["mc_results"]
    norm_ent = float(rec["normalized_entropy"])
    level = classify_uncertainty_level(norm_ent, low_max=low_max, moderate_max=mod_max)

    badge_cls = "badge-ok" if level == "LOW UNCERTAINTY" else ("badge-warn" if level == "MODERATE UNCERTAINTY" else "badge-high")
    st.markdown(
        f"""
        <div class="ecg-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <div class="ecg-metric-label">Predicted Recording Arrhythmia</div>
                    <div class="ecg-metric-value">{rec['dominant_class']} — {AAMI_FULL_NAMES[rec['dominant_class']]}</div>
                </div>
                <div><span class="ecg-badge {badge_cls}" style="font-size:0.95rem; padding:8px 16px;">{level}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if level == "HIGH UNCERTAINTY":
        st.error("Model prediction has high uncertainty. Further clinical evaluation is recommended.")
    elif level == "MODERATE UNCERTAINTY":
        st.warning("Model prediction exhibits moderate uncertainty across stochastic passes. Review individual beats carefully.")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Confidence (Mean Softmax)", f"{rec['confidence']*100:.1f}%")
    k2.metric("Uncertainty Score", f"{norm_ent*100:.1f}%")
    k3.metric("Predictive Entropy H(p)", f"{rec['predictive_entropy']:.4f} nats")
    k4.metric("Epistemic Mutual Info", f"{rec['mutual_information']:.4f} nats")
    k5.metric("Prediction Stability", f"{rec['prediction_stability']*100:.1f}%")

    st.info(
        "**Interpretation Disclaimer:** Confidence represents the model's average softmax probability mass across "
        f"{rec['mc_passes']} Monte Carlo Dropout passes—it is **not** a calibrated probability of clinical correctness."
    )

    st.plotly_chart(
        plot_class_probabilities(
            AAMI_CLASSES,
            mean_probs=np.asarray(rec["mean_probs"]),
            std_probs=np.asarray(rec["std_probs"]),
            title=f"5-Class Probability Distribution ± 1 SD ({rec['mc_passes']} MC Passes)",
            dark_mode=dark_mode,
        ),
        use_container_width=True,
    )

    # Per-beat uncertainty trajectory & MC sample dispersion
    c_left, c_right = st.columns(2)
    with c_left:
        beat_times = [b["time_sec"] for b in cls_res["beat_results"]]
        beat_unc = [b["uncertainty_score"] * 100.0 for b in cls_res["beat_results"]]
        fig_traj = go.Figure()
        fig_traj.add_trace(
            go.Scatter(
                x=beat_times,
                y=beat_unc,
                mode="lines+markers",
                name="Beat Uncertainty (%)",
                line=dict(color="#A855F7", width=2),
            )
        )
        fig_traj.add_hline(y=low_max * 100, line_dash="dot", line_color="#10B981", annotation_text="Low Max")
        fig_traj.add_hline(y=mod_max * 100, line_dash="dot", line_color="#F43F5E", annotation_text="High Min")
        fig_traj.update_layout(
            title="Beat-by-Beat Uncertainty Trajectory",
            xaxis_title="Beat Time (s)",
            yaxis_title="Uncertainty Score (%)",
            yaxis_range=[0, 105],
            height=340,
            paper_bgcolor="rgba(15,23,42,0.72)" if dark_mode else "rgba(248,250,252,0.95)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0" if dark_mode else "#0F172A"),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with c_right:
        sel_beat = st.number_input(
            "Inspect MC Dropout Pass Dispersion for Beat #",
            min_value=1,
            max_value=len(cls_res["beat_results"]),
            value=int(cls_res["representative_beat_index"]) + 1,
            step=1,
        ) - 1
        pass_probs_beat = mc["pass_probs"][:, sel_beat, :] * 100.0  # [T, 5]
        fig_box = go.Figure()
        colors = ["#22D3EE", "#14B8A6", "#F43F5E", "#F59E0B", "#A855F7"]
        for idx, cls_name in enumerate(AAMI_CLASSES):
            fig_box.add_trace(
                go.Box(y=pass_probs_beat[:, idx], name=cls_name, marker_color=colors[idx], boxmean=True)
            )
        fig_box.update_layout(
            title=f"MC Pass Softmax Dispersion — Beat #{sel_beat+1}",
            yaxis_title="Pass Probability (%)",
            yaxis_range=[0, 105],
            height=300,
            paper_bgcolor="rgba(15,23,42,0.72)" if dark_mode else "rgba(248,250,252,0.95)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0" if dark_mode else "#0F172A"),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    eval_data = load_evaluation_json(cfg)
    if eval_data and "calibration" in eval_data:
        st.markdown("### Model Calibration on Held-Out MIT-BIH Test Set")
        st.plotly_chart(
            plot_reliability_diagram(eval_data["calibration"], dark_mode=dark_mode),
            use_container_width=True,
        )

    if st.button("Proceed to ECG Analysis Report (PDF) →", type="primary"):
        st.session_state["current_page"] = "ECG Analysis Report"
        st.rerun()

