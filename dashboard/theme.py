"""Shared UI styling, custom CSS, SVG branding, session state, and cached model helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from inference.classify import load_classifier_model
from inference.denoise import ModelNotTrainedError, load_unet_model
from utils.helpers import load_config, resolve_path


ECG_LOGO_SVG = """
<svg width="44" height="44" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="2" y="2" width="44" height="44" rx="12" fill="url(#ecgGrad)" fill-opacity="0.18" stroke="#22D3EE" stroke-width="1.8"/>
  <path d="M6 25H13L16.5 16L21 34L26 11L30.5 29L34 23H42" stroke="#22D3EE" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="26" cy="11" r="2.2" fill="#A855F7"/>
  <defs>
    <linearGradient id="ecgGrad" x1="2" y1="2" x2="46" y2="46" gradientUnits="userSpaceOnUse">
      <stop stop-color="#22D3EE"/>
      <stop offset="1" stop-color="#A855F7"/>
    </linearGradient>
  </defs>
</svg>
"""


def inject_custom_css(dark_mode: bool = True) -> None:
    """Apply premium biomedical AI dashboard styling (dark default + optional light mode)."""
    if dark_mode:
        bg_main = "#060B16"
        bg_sidebar = "#0B1324"
        bg_card = "rgba(15, 23, 42, 0.88)"
        border_card = "rgba(34, 211, 238, 0.18)"
        text_primary = "#F1F5F9"
        text_secondary = "#94A3B8"
        accent_cyan = "#22D3EE"
        accent_teal = "#14B8A6"
        accent_purple = "#A855F7"
        shadow = "0 8px 28px rgba(0, 0, 0, 0.35)"
    else:
        bg_main = "#F1F5F9"
        bg_sidebar = "#FFFFFF"
        bg_card = "rgba(255, 255, 255, 0.96)"
        border_card = "rgba(2, 132, 199, 0.20)"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        accent_cyan = "#0284C7"
        accent_teal = "#0D9488"
        accent_purple = "#7C3AED"
        shadow = "0 6px 20px rgba(15, 23, 42, 0.08)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at 12% 8%, rgba(34, 211, 238, 0.08), transparent 36%),
                        radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.08), transparent 34%),
                        {bg_main};
            color: {text_primary};
            font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_card};
        }}
        section[data-testid="stSidebar"] * {{
            color: {text_primary};
        }}
        .ecg-card {{
            background: {bg_card};
            border: 1px solid {border_card};
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: {shadow};
            margin-bottom: 14px;
        }}
        .ecg-metric-card {{
            background: {bg_card};
            border: 1px solid {border_card};
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: {shadow};
            min-height: 112px;
        }}
        .ecg-metric-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_secondary};
            margin-bottom: 6px;
            font-weight: 600;
        }}
        .ecg-metric-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {text_primary};
            line-height: 1.2;
        }}
        .ecg-metric-sub {{
            font-size: 0.80rem;
            color: {accent_cyan};
            margin-top: 6px;
        }}
        .ecg-badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }}
        .badge-ok {{
            background: rgba(16, 185, 129, 0.18);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.40);
        }}
        .badge-warn {{
            background: rgba(245, 158, 11, 0.18);
            color: #F59E0B;
            border: 1px solid rgba(245, 158, 11, 0.40);
        }}
        .badge-high {{
            background: rgba(244, 63, 94, 0.18);
            color: #F43F5E;
            border: 1px solid rgba(244, 63, 94, 0.45);
        }}
        .badge-synth {{
            background: rgba(168, 85, 247, 0.18);
            color: {accent_purple};
            border: 1px solid rgba(168, 85, 247, 0.45);
        }}
        .workflow-step {{
            background: {bg_card};
            border: 1px solid {border_card};
            border-top: 3px solid {accent_cyan};
            border-radius: 12px;
            padding: 12px 10px;
            text-align: center;
            font-size: 0.84rem;
            font-weight: 600;
            color: {text_primary};
        }}
        .workflow-step small {{
            display: block;
            margin-top: 4px;
            font-weight: 400;
            font-size: 0.72rem;
            color: {text_secondary};
        }}
        div.stButton > button {{
            border-radius: 10px;
            border: 1px solid {border_card};
            font-weight: 600;
            transition: all 0.18s ease;
        }}
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {accent_cyan}, {accent_teal});
            color: #06101E;
            border: none;
        }}
        .ecg-hero-title {{
            font-size: 1.9rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            background: linear-gradient(90deg, {accent_cyan}, {accent_teal}, {accent_purple});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }}
        .ecg-hero-sub {{
            font-size: 0.98rem;
            color: {text_secondary};
            margin-top: 2px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header() -> None:
    """Render ECG Intelligence logo and subtitle banner."""
    cfg = st.session_state.get("config") or load_config()
    app_cfg = cfg["app"]
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:14px; margin-bottom:14px;">
            <div>{ECG_LOGO_SVG}</div>
            <div>
                <div class="ecg-hero-title">{app_cfg['name']}</div>
                <div class="ecg-hero-sub">{app_cfg['subtitle']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize all persistent Streamlit session state keys."""
    if "config" not in st.session_state:
        st.session_state["config"] = load_config()

    defaults: Dict[str, Any] = {
        "dark_mode": True,
        "current_page": "Home Dashboard",
        "analyses_count": 0,
        "raw_signal": None,
        "orig_fs": 360.0,
        "source_name": None,
        "is_synthetic": False,
        "clean_reference": None,
        "reference_r_peaks": None,
        "signal_meta": {},
        "preprocessing_result": None,
        "denoising_result": None,
        "classification_result": None,
        "analysis_id": None,
        "analysis_timestamp": None,
        "pdf_bytes": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_resource(show_spinner=False)
def get_cached_unet(ckpt_mtime: float):
    """Cache loaded 1D U-Net model keyed by checkpoint modification timestamp."""
    _ = ckpt_mtime
    return load_unet_model()


@st.cache_resource(show_spinner=False)
def get_cached_classifier(ckpt_mtime: float):
    """Cache loaded CNN-BiLSTM-Attention model keyed by checkpoint modification timestamp."""
    _ = ckpt_mtime
    return load_classifier_model()


def check_models_status(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Check whether trained checkpoints exist and are loadable without fabricating status."""
    unet_path = resolve_path(cfg["paths"]["unet_checkpoint"])
    clf_path = resolve_path(cfg["paths"]["classifier_checkpoint"])

    unet_status = "Training Required"
    clf_status = "Training Required"
    unet_meta: Dict[str, Any] = {}
    clf_meta: Dict[str, Any] = {}

    if unet_path.exists():
        try:
            _, ckpt = get_cached_unet(unet_path.stat().st_mtime)
            unet_status = "Model Loaded"
            unet_meta = {
                "epoch": ckpt.get("epoch"),
                "val_loss": ckpt.get("best_val_loss"),
                "val_snr_db": ckpt.get("val_snr_db"),
                "profile": ckpt.get("profile"),
            }
        except (ModelNotTrainedError, Exception):
            unet_status = "Training Required"

    if clf_path.exists():
        try:
            _, ckpt = get_cached_classifier(clf_path.stat().st_mtime)
            clf_status = "Model Loaded"
            clf_meta = {
                "epoch": ckpt.get("epoch"),
                "val_macro_f1": ckpt.get("best_val_f1"),
                "val_acc": ckpt.get("val_acc"),
                "profile": ckpt.get("profile"),
            }
        except (ModelNotTrainedError, Exception):
            clf_status = "Training Required"

    return {
        "unet_status": unet_status,
        "classifier_status": clf_status,
        "unet_meta": unet_meta,
        "classifier_meta": clf_meta,
        "unet_path": str(unet_path),
        "classifier_path": str(clf_path),
    }


def load_evaluation_json(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load real held-out test evaluation results if present."""
    eval_path = resolve_path(cfg["paths"]["evaluation_dir"]) / "evaluation_results.json"
    if not eval_path.exists():
        return None
    try:
        return json.loads(eval_path.read_text(encoding="utf-8"))
    except Exception:
        return None

