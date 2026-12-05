"""ECG Intelligence — Main Streamlit Application Entry Point."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure ecg_intelligence root is on sys.path when launched via `streamlit run app.py`
APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import streamlit as st

from dashboard.about import render_about_page
from dashboard.classification import render_classification_page
from dashboard.denoising import render_denoising_page
from dashboard.home import render_home_page
from dashboard.performance import render_performance_page
from dashboard.preprocessing import render_preprocessing_page
from dashboard.reports import render_reports_page
from dashboard.theme import (
    ECG_LOGO_SVG,
    check_models_status,
    init_session_state,
    inject_custom_css,
    render_brand_header,
)
from dashboard.uncertainty import render_uncertainty_page
from dashboard.upload import render_upload_page

PAGES = [
    ("Home Dashboard", "🏠"),
    ("ECG Upload", "📤"),
    ("Signal Preprocessing", "⚙️"),
    ("AI Denoising", "✨"),
    ("Arrhythmia Detection", "💓"),
    ("Uncertainty Analysis", "📊"),
    ("Model Performance", "📈"),
    ("ECG Analysis Report", "📄"),
    ("About Project", "ℹ️"),
]


def main() -> None:
    st.set_page_config(
        page_title="ECG Intelligence | Deep Learning Cardiac Signal Analysis",
        page_icon="💓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    cfg = st.session_state["config"]

    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:10px; padding:6px 0 12px 0;">
                <div>{ECG_LOGO_SVG}</div>
                <div>
                    <div style="font-weight:800; font-size:1.08rem; letter-spacing:0.03em;">ECG INTELLIGENCE</div>
                    <div style="font-size:0.74rem; opacity:0.78;">AI Cardiac Analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dark_toggle = st.toggle("Dark Mode", value=st.session_state["dark_mode"], key="theme_toggle")
        st.session_state["dark_mode"] = dark_toggle

        st.markdown("---")
        st.markdown("**Navigation**")
        for page_name, icon in PAGES:
            is_active = st.session_state["current_page"] == page_name
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["current_page"] = page_name
                st.rerun()

        st.markdown("---")
        status = check_models_status(cfg)
        st.caption(f"1D U-Net: **{status['unet_status']}**")
        st.caption(f"Classifier: **{status['classifier_status']}**")
        if st.session_state["raw_signal"] is not None:
            st.caption(f"Loaded: `{st.session_state['source_name']}`")

    inject_custom_css(dark_mode=st.session_state["dark_mode"])
    render_brand_header()

    page = st.session_state["current_page"]
    if page == "Home Dashboard":
        render_home_page()
    elif page == "ECG Upload":
        render_upload_page()
    elif page == "Signal Preprocessing":
        render_preprocessing_page()
    elif page == "AI Denoising":
        render_denoising_page()
    elif page == "Arrhythmia Detection":
        render_classification_page()
    elif page == "Uncertainty Analysis":
        render_uncertainty_page()
    elif page == "Model Performance":
        render_performance_page()
    elif page == "ECG Analysis Report":
        render_reports_page()
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()

