"""ECG Upload and Synthetic Demonstration Module."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from preprocessing.noise_generation import generate_synthetic_ecg_demo
from preprocessing.signal_preprocessing import (
    ECGValidationError,
    extract_signal_column,
    load_tabular_ecg_dataframe,
    load_wfdb_from_uploaded_files,
    validate_sampling_frequency,
    validate_signal_array,
)
from utils.helpers import resolve_path
from utils.plotting import plot_ecg_waveform


def _store_loaded_signal(
    signal: np.ndarray,
    fs: float,
    source_name: str,
    is_synthetic: bool = False,
    clean_reference: np.ndarray | None = None,
    reference_r_peaks: np.ndarray | None = None,
    n_channels: int = 1,
) -> None:
    """Persist validated signal in session state and reset downstream analysis results."""
    val = validate_signal_array(signal, fs)
    st.session_state["raw_signal"] = np.asarray(signal, dtype=np.float64)
    st.session_state["orig_fs"] = float(val["fs"])
    st.session_state["source_name"] = source_name
    st.session_state["is_synthetic"] = bool(is_synthetic)
    st.session_state["clean_reference"] = clean_reference
    st.session_state["reference_r_peaks"] = reference_r_peaks
    st.session_state["signal_meta"] = {**val, "n_channels": n_channels}
    st.session_state["preprocessing_result"] = None
    st.session_state["denoising_result"] = None
    st.session_state["classification_result"] = None
    st.session_state["pdf_bytes"] = None


def render_upload_page() -> None:
    cfg = st.session_state["config"]
    dark_mode = st.session_state["dark_mode"]

    st.markdown("## ECG Dataset & Signal Upload")
    st.caption("Upload real ECG recordings (.csv, .txt, or WFDB .hea + .dat + optional .atr) or load a clearly labeled synthetic demo.")

    tab_file, tab_wfdb, tab_synth = st.tabs(
        ["CSV / TXT Upload", "WFDB Record Upload (.hea + .dat)", "Synthetic ECG Demo"]
    )

    with tab_file:
        uploaded = st.file_uploader(
            "Select a CSV or TXT ECG file",
            type=["csv", "txt"],
            key="tabular_ecg_uploader",
        )
        if uploaded is not None:
            try:
                raw_bytes = uploaded.getvalue()
                df = load_tabular_ecg_dataframe(raw_bytes, uploaded.name)
                st.success(f"Parsed `{uploaded.name}` ({df.shape[0]} rows × {df.shape[1]} columns).")

                c1, c2 = st.columns(2)
                with c1:
                    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                    selected_col = st.selectbox("Select ECG Signal Column", options=numeric_cols)
                with c2:
                    fs_input = st.number_input(
                        "Sampling Frequency (Hz)",
                        min_value=50.0,
                        max_value=5000.0,
                        value=float(cfg["signal"]["target_fs"]),
                        step=10.0,
                        key="csv_fs_input",
                    )

                with st.expander("Preview Uploaded Dataset (First 100 Rows)"):
                    st.dataframe(df.head(100), use_container_width=True)

                sig_full = extract_signal_column(df, selected_col)
                val_full = validate_signal_array(sig_full, fs_input)
                max_dur = float(val_full["duration_sec"])

                seg_range = st.slider(
                    "Select Signal Segment (seconds)",
                    min_value=0.0,
                    max_value=max(0.5, max_dur),
                    value=(0.0, min(max_dur, 15.0)),
                    step=0.5,
                    key="csv_seg_slider",
                )

                if st.button("Load Selected CSV/TXT Segment", type="primary", key="load_csv_btn"):
                    s_idx = int(round(seg_range[0] * fs_input))
                    e_idx = int(round(seg_range[1] * fs_input))
                    if e_idx <= s_idx:
                        st.error("Segment end time must be greater than start time.")
                    else:
                        segment = sig_full[s_idx:e_idx]
                        _store_loaded_signal(
                            signal=segment,
                            fs=validate_sampling_frequency(fs_input),
                            source_name=f"{uploaded.name} [{selected_col}]",
                            is_synthetic=False,
                            n_channels=len(numeric_cols),
                        )
                        st.success("ECG signal validated and loaded into session.")
                        st.rerun()

            except ECGValidationError as err:
                st.error(f"Validation Error: {err}")
            except Exception as exc:
                st.error(f"Unexpected file loading error: {exc}")

    with tab_wfdb:
        st.info(
            "WFDB records require BOTH the header (`.hea`) and signal data (`.dat`) files with matching names, "
            "plus an optional annotation (`.atr`) file."
        )
        wfdb_files = st.file_uploader(
            "Select WFDB files (.hea, .dat, optional .atr)",
            type=["hea", "dat", "atr"],
            accept_multiple_files=True,
            key="wfdb_uploader",
        )
        if wfdb_files:
            try:
                file_tuples: List[Tuple[str, bytes]] = [(f.name, f.getvalue()) for f in wfdb_files]
                wfdb_data = load_wfdb_from_uploaded_files(file_tuples, channel_index=0)
                ch_names = wfdb_data["channel_names"]
                selected_ch = st.selectbox("Select ECG Channel / Lead", options=ch_names, key="wfdb_ch_select")
                ch_idx = ch_names.index(selected_ch)
                sig_full = wfdb_data["signals"][:, ch_idx]
                fs_wfdb = float(wfdb_data["fs"])
                max_dur = len(sig_full) / fs_wfdb

                seg_range = st.slider(
                    "Select WFDB Segment (seconds)",
                    min_value=0.0,
                    max_value=max(1.0, max_dur),
                    value=(0.0, min(max_dur, 20.0)),
                    step=0.5,
                    key="wfdb_seg_slider",
                )

                if st.button("Load WFDB Record Segment", type="primary", key="load_wfdb_btn"):
                    s_idx = int(round(seg_range[0] * fs_wfdb))
                    e_idx = int(round(seg_range[1] * fs_wfdb))
                    segment = sig_full[s_idx:e_idx]
                    ref_peaks = None
                    if wfdb_data.get("annotations") is not None:
                        raw_pks = np.asarray(wfdb_data["annotations"]["samples"], dtype=np.int64)
                        in_win = raw_pks[(raw_pks >= s_idx) & (raw_pks < e_idx)] - s_idx
                        if len(in_win) > 0:
                            ref_peaks = in_win

                    _store_loaded_signal(
                        signal=segment,
                        fs=fs_wfdb,
                        source_name=f"WFDB:{wfdb_data['record_name']} ({selected_ch})",
                        is_synthetic=False,
                        reference_r_peaks=ref_peaks,
                        n_channels=wfdb_data["n_channels"],
                    )
                    st.success(f"Loaded WFDB record `{wfdb_data['record_name']}` ({fs_wfdb} Hz).")
                    st.rerun()

            except ECGValidationError as err:
                st.error(f"WFDB Validation Error: {err}")
            except Exception as exc:
                st.error(f"Failed to parse WFDB files: {exc}")

    with tab_synth:
        st.markdown(
            '<span class="ecg-badge badge-synth">SYNTHETIC DEMO DATA — NEVER PRESENTED AS REAL PATIENT DATA</span>',
            unsafe_allow_html=True,
        )
        st.write("Generate a controlled noisy synthetic ECG (with known clean reference for exact SNR verification) or load the bundled sample CSV.")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            synth_dur = st.slider("Duration (s)", 5.0, 25.0, 10.0, step=1.0)
        with c2:
            synth_hr = st.slider("Heart Rate (BPM)", 50, 130, 75, step=5)
        with c3:
            synth_noise = st.selectbox("Noise Intensity", ["low", "medium", "high"], index=1)
        with c4:
            synth_seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Generate & Load Synthetic Demo ECG", type="primary", use_container_width=True):
                demo = generate_synthetic_ecg_demo(
                    duration_sec=synth_dur,
                    fs=360.0,
                    heart_rate=int(synth_hr),
                    noise_intensity=synth_noise,
                    seed=int(synth_seed),
                )
                _store_loaded_signal(
                    signal=demo["noisy_signal"],
                    fs=demo["fs"],
                    source_name=f"Synthetic ECG Demo ({synth_hr} BPM, {synth_noise} noise)",
                    is_synthetic=True,
                    clean_reference=demo["clean_signal"],
                )
                st.success("Synthetic demo ECG loaded (with clean reference for exact SNR calculation).")
                st.rerun()
        with b2:
            sample_csv = resolve_path(cfg["paths"]["samples_dir"]) / "synthetic_demo_ecg.csv"
            if st.button("Load Bundled Sample CSV File", use_container_width=True):
                if sample_csv.exists():
                    df_s = pd.read_csv(sample_csv)
                    _store_loaded_signal(
                        signal=df_s["noisy_ecg"].to_numpy(dtype=np.float64),
                        fs=360.0,
                        source_name="data/samples/synthetic_demo_ecg.csv",
                        is_synthetic=True,
                        clean_reference=df_s["clean_reference_ecg"].to_numpy(dtype=np.float64)
                        if "clean_reference_ecg" in df_s.columns
                        else None,
                    )
                    st.success("Loaded bundled synthetic sample CSV.")
                    st.rerun()
                else:
                    st.warning("Bundled sample CSV not found in data/samples/.")

    # Display active loaded signal summary
    if st.session_state["raw_signal"] is not None:
        meta = st.session_state["signal_meta"]
        st.markdown("---")
        st.markdown("### Active Loaded Signal Summary")
        if st.session_state["is_synthetic"]:
            st.warning("Active signal is **SYNTHETIC DEMO DATA** generated for testing and demonstration — not real patient data.")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Sampling Freq", f"{meta.get('fs', 0):.1f} Hz")
        m2.metric("Samples", f"{meta.get('n_samples', 0):,}")
        m3.metric("Duration", f"{meta.get('duration_sec', 0):.2f} s")
        m4.metric("Channels", f"{meta.get('n_channels', 1)}")
        m5.metric("Missing Values", f"{meta.get('n_missing', 0)}")
        m6.metric("Amplitude Range", f"[{meta.get('min_amp', 0):.2f}, {meta.get('max_amp', 0):.2f}]")

        for w in meta.get("warnings", []):
            st.warning(w)

        fig = plot_ecg_waveform(
            st.session_state["raw_signal"],
            fs=st.session_state["orig_fs"],
            title=f"Raw Loaded ECG — {st.session_state['source_name']}",
            dark_mode=dark_mode,
        )
        st.plotly_chart(fig, use_container_width=True)

        if st.button("Proceed to Signal Preprocessing →", type="primary"):
            st.session_state["current_page"] = "Signal Preprocessing"
            st.rerun()

