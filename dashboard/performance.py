"""Model Performance Dashboard displaying real held-out test evaluation metrics."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import load_evaluation_json
from preprocessing.label_mapping import AAMI_CLASSES
from utils.helpers import resolve_path
from utils.plotting import (
    plot_confusion_matrix,
    plot_reliability_diagram,
    plot_training_history,
)


def render_performance_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]

    st.markdown("## Model Performance & Test Evaluation")
    st.caption("Actual metrics measured strictly on the untouched patient-wise MIT-BIH test partition. No fabricated numbers.")

    eval_data = load_evaluation_json(cfg)
    unet_hist_path = resolve_path(cfg["paths"]["saved_models_dir"]) / "unet_training_history.json"
    clf_hist_path = resolve_path(cfg["paths"]["saved_models_dir"]) / "classifier_training_history.json"

    if eval_data is None:
        st.warning(
            "Model evaluation results were not found yet (`outputs/plots/evaluation_results.json`). "
            "Train both models and run the evaluation script to populate real test metrics."
        )
        st.code(
            "python -m training.download_dataset\n"
            "python -m training.prepare_dataset --profile quick\n"
            "python -m training.train_unet --profile quick\n"
            "python -m training.train_classifier --profile quick\n"
            "python -m training.evaluate --profile quick",
            language="powershell",
        )
        return

    den_eval = eval_data.get("denoising_test", {})
    cls_eval = eval_data.get("classification_test", {})
    cal_eval = eval_data.get("calibration", {})
    ds_summary = eval_data.get("dataset_summary", {})

    st.markdown(f"**Evaluation Profile:** `{eval_data.get('profile', 'unknown')}` | **MC Dropout Passes:** `{eval_data.get('mc_passes', '-')}` | **Test Beats:** `{cls_eval.get('total_samples', 0):,}`")

    # 1. Classifier Test KPIs
    st.markdown("### CNN-BiLSTM-Attention Classification Metrics (Untouched Test Set)")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Test Accuracy", f"{cls_eval.get('accuracy', 0)*100:.2f}%")
    k2.metric("Macro Precision", f"{cls_eval.get('macro_precision', 0)*100:.2f}%")
    k3.metric("Macro Recall", f"{cls_eval.get('macro_recall', 0)*100:.2f}%")
    k4.metric("Macro F1-Score", f"{cls_eval.get('macro_f1', 0)*100:.2f}%")
    auc_val = cls_eval.get("roc_auc_macro_ovr")
    k5.metric("Macro ROC-AUC", f"{auc_val:.4f}" if auc_val is not None else "N/A")
    k6.metric("Calibration ECE", f"{cal_eval.get('ece', 0):.4f}")

    # 2. Denoising Test KPIs
    st.markdown("### 1D U-Net Denoising Metrics (Test Segments)")
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Mean Input SNR", f"{den_eval.get('mean_snr_before_db', 0):.2f} dB")
    d2.metric("Mean Denoised SNR", f"{den_eval.get('mean_snr_after_db', 0):.2f} dB")
    d3.metric("Mean SNR Gain", f"{den_eval.get('mean_snr_improvement_db', 0):+.2f} dB")
    d4.metric("Mean RMSE", f"{den_eval.get('mean_rmse', 0):.4f}")
    d5.metric("Mean Pearson r", f"{den_eval.get('mean_pearson_r', 0):.4f}")

    # 3. Training & Validation Curves
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        if unet_hist_path.exists():
            u_hist = json.loads(unet_hist_path.read_text(encoding="utf-8"))
            st.plotly_chart(
                plot_training_history(u_hist, title="1D U-Net Training & Validation Loss", dark_mode=dark_mode),
                use_container_width=True,
            )
    with col_h2:
        if clf_hist_path.exists():
            c_hist = json.loads(clf_hist_path.read_text(encoding="utf-8"))
            st.plotly_chart(
                plot_training_history(c_hist, title="Classifier Training & Validation Curves", dark_mode=dark_mode),
                use_container_width=True,
            )

    # 4. Confusion Matrix & Per-Class F1-Score
    c_cm, c_f1 = st.columns(2)
    with c_cm:
        st.plotly_chart(
            plot_confusion_matrix(cls_eval["confusion_matrix"], class_names=AAMI_CLASSES, dark_mode=dark_mode),
            use_container_width=True,
        )
    with c_f1:
        per_cls = cls_eval.get("per_class", {})
        f1_vals = [per_cls.get(c, {}).get("f1", 0.0) * 100.0 for c in AAMI_CLASSES]
        fig_f1 = go.Figure(
            data=[
                go.Bar(
                    x=AAMI_CLASSES,
                    y=f1_vals,
                    marker_color=["#22D3EE", "#14B8A6", "#F43F5E", "#F59E0B", "#A855F7"],
                    text=[f"{v:.1f}%" for v in f1_vals],
                    textposition="outside",
                )
            ]
        )
        fig_f1.update_layout(
            title="Per-Class Test F1-Score (%)",
            yaxis_title="F1-Score (%)",
            yaxis_range=[0, 112],
            height=400,
            paper_bgcolor="rgba(15,23,42,0.72)" if dark_mode else "rgba(248,250,252,0.95)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0" if dark_mode else "#0F172A"),
        )
        st.plotly_chart(fig_f1, use_container_width=True)

    # Per-class detailed table
    per_cls_rows = []
    per_auc = cls_eval.get("per_class_roc_auc", {})
    for cls in AAMI_CLASSES:
        m = per_cls.get(cls, {})
        auc_c = per_auc.get(cls)
        per_cls_rows.append(
            {
                "AAMI Class": cls,
                "Support (Test Beats)": m.get("support", 0),
                "Precision (%)": round(m.get("precision", 0.0) * 100.0, 2),
                "Recall (%)": round(m.get("recall", 0.0) * 100.0, 2),
                "F1-Score (%)": round(m.get("f1", 0.0) * 100.0, 2),
                "ROC-AUC (OvR)": round(auc_c, 4) if auc_c is not None else "N/A",
            }
        )
    st.markdown("### Per-Class Evaluation Breakdown")
    st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True)

    # 5. Reliability & Dataset Class Distribution
    c_rel, c_dist = st.columns(2)
    with c_rel:
        if cal_eval:
            st.plotly_chart(plot_reliability_diagram(cal_eval, dark_mode=dark_mode), use_container_width=True)
    with c_dist:
        parts = ds_summary.get("partitions", {})
        if parts:
            fig_dist = go.Figure()
            for part_name, color in [("train", "#22D3EE"), ("val", "#14B8A6"), ("test", "#A855F7")]:
                counts = parts.get(part_name, {}).get("class_counts", {})
                fig_dist.add_trace(
                    go.Bar(
                        name=part_name.capitalize(),
                        x=AAMI_CLASSES,
                        y=[counts.get(c, 0) for c in AAMI_CLASSES],
                        marker_color=color,
                    )
                )
            fig_dist.update_layout(
                title="Patient-Wise Partition Class Distribution (Beats)",
                barmode="group",
                height=340,
                paper_bgcolor="rgba(15,23,42,0.72)" if dark_mode else "rgba(248,250,252,0.95)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0" if dark_mode else "#0F172A"),
            )
            st.plotly_chart(fig_dist, use_container_width=True)

    if parts:
        with st.expander("Patient-Wise Partition Record IDs (Zero Patient Leakage)"):
            for part_name in ("train", "val", "test"):
                p = parts.get(part_name, {})
                st.write(
                    f"**{part_name.upper()}** ({p.get('num_records', 0)} records, {p.get('num_beats', 0)} beats): "
                    f"`{', '.join(p.get('records', []))}`"
                )

