"""Tests for ECG file loading, validation, preprocessing, segmentation, and label mapping."""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.ecg_segmentation import detect_r_peaks, extract_beat_segments
from preprocessing.label_mapping import AAMI_CLASSES, map_mitbih_symbol
from preprocessing.noise_generation import generate_synthetic_ecg_demo
from preprocessing.signal_preprocessing import (
    ECGValidationError,
    extract_signal_column,
    load_tabular_ecg_dataframe,
    load_wfdb_from_uploaded_files,
    preprocess_ecg,
    validate_sampling_frequency,
)


def test_valid_csv_and_txt_upload() -> None:
    demo = generate_synthetic_ecg_demo(duration_sec=5.0, fs=360.0, seed=7)
    sig = demo["noisy_signal"]
    csv_text = "time_s,ecg_lead\n" + "\n".join(f"{i/360.0:.4f},{v:.6f}" for i, v in enumerate(sig))
    df_csv = load_tabular_ecg_dataframe(csv_text.encode("utf-8"), "sample.csv")
    arr_csv = extract_signal_column(df_csv, "ecg_lead")
    assert len(arr_csv) == len(sig)

    txt_text = "\n".join(f"{v:.6f}" for v in sig)
    df_txt = load_tabular_ecg_dataframe(txt_text.encode("utf-8"), "sample.txt")
    arr_txt = extract_signal_column(df_txt, "channel_0")
    assert len(arr_txt) == len(sig)


def test_missing_column_and_validation_errors() -> None:
    csv_bytes = b"col_a,col_b\n0.1,0.2\n0.3,0.4\n"
    df = load_tabular_ecg_dataframe(csv_bytes, "test.csv")
    with pytest.raises(ECGValidationError):
        extract_signal_column(df, "missing_ecg")

    with pytest.raises(ECGValidationError):
        load_tabular_ecg_dataframe(b"", "empty.csv")

    with pytest.raises(ECGValidationError):
        load_tabular_ecg_dataframe(b"0.1,0.2\n", "bad.xlsx")

    with pytest.raises(ECGValidationError):
        validate_sampling_frequency(-100)

    with pytest.raises(ECGValidationError):
        validate_sampling_frequency(0)


def test_wfdb_loading_and_incomplete_rejection() -> None:
    demo = generate_synthetic_ecg_demo(duration_sec=4.0, fs=360.0, seed=11)
    sig = demo["noisy_signal"][:, np.newaxis]
    with tempfile.TemporaryDirectory() as tmp:
        wfdb.wrsamp(
            record_name="demo_rec",
            fs=360,
            units=["mV"],
            sig_name=["MLII"],
            p_signal=sig,
            fmt=["16"],
            write_dir=tmp,
        )
        hea_bytes = (Path(tmp) / "demo_rec.hea").read_bytes()
        dat_bytes = (Path(tmp) / "demo_rec.dat").read_bytes()

        # Incomplete upload (only .dat without .hea) must raise ECGValidationError
        with pytest.raises(ECGValidationError):
            load_wfdb_from_uploaded_files([("demo_rec.dat", dat_bytes)])

        # Complete upload succeeds
        loaded = load_wfdb_from_uploaded_files(
            [("demo_rec.hea", hea_bytes), ("demo_rec.dat", dat_bytes)]
        )
        assert loaded["record_name"] == "demo_rec"
        assert loaded["fs"] == 360.0
        assert len(loaded["signal"]) == len(sig)


def test_preprocessing_preserves_original_and_segments_beats() -> None:
    demo = generate_synthetic_ecg_demo(duration_sec=6.0, fs=250.0, seed=19)
    raw = demo["noisy_signal"].copy()
    raw[10] = np.nan  # Inject missing value
    raw_before = raw.copy()

    prep = preprocess_ecg(raw, orig_fs=250.0, target_fs=360.0, normalization="zscore")
    # Original must not be mutated
    assert np.isnan(raw[10])
    assert np.allclose(np.nan_to_num(prep["original_signal"]), np.nan_to_num(raw_before))
    assert prep["n_missing_interpolated"] == 1
    assert prep["target_fs"] == 360.0
    assert np.isfinite(prep["processed_signal"]).all()

    peaks_info = detect_r_peaks(demo["clean_signal"], fs=250.0)
    assert len(peaks_info["r_peaks"]) >= 3
    beats, valid_peaks = extract_beat_segments(demo["clean_signal"], peaks_info["r_peaks"], fs=250.0, beat_length=256)
    assert beats.shape[1] == 256
    assert len(beats) == len(valid_peaks)


def test_aami_label_mapping() -> None:
    assert map_mitbih_symbol("N") == "N"
    assert map_mitbih_symbol("L") == "N"
    assert map_mitbih_symbol("A") == "S"
    assert map_mitbih_symbol("V") == "V"
    assert map_mitbih_symbol("F") == "F"
    assert map_mitbih_symbol("/") == "Q"
    assert map_mitbih_symbol("+") is None  # Rhythm annotation excluded
    assert len(AAMI_CLASSES) == 5

