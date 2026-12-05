"""Memory-efficient, patient-wise MIT-BIH dataset preparation for 1D U-Net and CNN-BiLSTM-Attention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import wfdb

from preprocessing.ecg_segmentation import extract_beat_segments
from preprocessing.label_mapping import AAMI_CLASSES, AAMI_TO_INDEX, map_mitbih_symbol
from preprocessing.noise_generation import add_composite_ecg_noise
from preprocessing.signal_preprocessing import normalize_signal, resample_signal
from utils.helpers import ensure_directories, get_logger, load_config, resolve_path, set_seed

logger = get_logger("prepare_dataset")


def _extract_record_data(
    record_id: str,
    raw_dir: Path,
    cfg: Dict[str, Any],
    max_segments: int,
    max_beats: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a single MIT-BIH record cleanly from disk without holding all records in RAM."""
    rec_base = str(raw_dir / record_id)
    rec = wfdb.rdrecord(rec_base)
    ann = wfdb.rdann(rec_base, "atr")

    # Prefer MLII lead if present, else channel 0
    sig_names = list(rec.sig_name) if rec.sig_name else []
    ch_idx = sig_names.index("MLII") if "MLII" in sig_names else 0
    raw_sig = rec.p_signal[:, ch_idx].astype(np.float64)
    orig_fs = float(rec.fs)
    target_fs = float(cfg["signal"]["target_fs"])

    if abs(orig_fs - target_fs) > 1e-6:
        raw_sig = resample_signal(raw_sig, orig_fs=orig_fs, target_fs=target_fs)
        scale = target_fs / orig_fs
        ann_samples = np.round(np.asarray(ann.sample, dtype=np.float64) * scale).astype(np.int64)
    else:
        ann_samples = np.asarray(ann.sample, dtype=np.int64)

    # Global per-record z-score normalization for denoiser segments
    norm_sig = normalize_signal(raw_sig, method=cfg["signal"].get("default_normalization", "zscore"))

    seg_len = int(cfg["signal"]["denoiser_segment_samples"])
    n_avail = len(norm_sig) // seg_len
    n_take = min(n_avail, max_segments) if max_segments > 0 else n_avail
    if n_take > 0:
        # Spread segments evenly across the 30-minute recording
        indices = np.linspace(0, n_avail - 1, num=n_take, dtype=int) if n_take < n_avail else np.arange(n_avail)
        segments = np.stack([norm_sig[i * seg_len : (i + 1) * seg_len] for i in indices], axis=0).astype(np.float32)
    else:
        segments = np.empty((0, seg_len), dtype=np.float32)

    # Beat extraction from verified MIT-BIH annotations only
    valid_peaks: List[int] = []
    valid_labels: List[int] = []
    for smp, sym in zip(ann_samples, ann.symbol):
        aami = map_mitbih_symbol(sym)
        if aami is not None:
            valid_peaks.append(int(smp))
            valid_labels.append(AAMI_TO_INDEX[aami])

    if not valid_peaks:
        return (
            segments,
            np.empty((0, int(cfg["signal"]["beat_length"])), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    peak_arr = np.asarray(valid_peaks, dtype=np.int64)
    label_arr = np.asarray(valid_labels, dtype=np.int64)
    beats, kept_peaks = extract_beat_segments(
        raw_sig,
        r_peaks=peak_arr,
        fs=target_fs,
        pre_r_sec=float(cfg["signal"]["beat_pre_r_seconds"]),
        post_r_sec=float(cfg["signal"]["beat_post_r_seconds"]),
        beat_length=int(cfg["signal"]["beat_length"]),
        normalize_beats=True,
        pad_edges=False,
    )

    # Align labels with kept_peaks (in case boundary beats were dropped)
    peak_to_label = {int(p): int(l) for p, l in zip(peak_arr, label_arr)}
    kept_labels = np.asarray([peak_to_label[int(p)] for p in kept_peaks], dtype=np.int64)

    if max_beats > 0 and len(beats) > max_beats:
        # Stratified-friendly uniform subsampling preserving rare arrhythmia beats
        rare_idx = np.where(kept_labels != AAMI_TO_INDEX["N"])[0]
        norm_idx = np.where(kept_labels == AAMI_TO_INDEX["N"])[0]
        if len(rare_idx) >= max_beats:
            sel = rare_idx[:max_beats]
        else:
            n_norm_take = max_beats - len(rare_idx)
            if len(norm_idx) > n_norm_take:
                step_idx = np.linspace(0, len(norm_idx) - 1, num=n_norm_take, dtype=int)
                norm_sel = norm_idx[step_idx]
            else:
                norm_sel = norm_idx
            sel = np.sort(np.concatenate([rare_idx, norm_sel]))
        beats = beats[sel]
        kept_labels = kept_labels[sel]

    return segments, beats, kept_labels


def prepare_partition(
    partition_name: str,
    record_ids: List[str],
    raw_dir: Path,
    out_dir: Path,
    cfg: Dict[str, Any],
    max_segments_per_rec: int,
    max_beats_per_rec: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Process all records in a patient-wise partition and write compressed .npz artifacts."""
    all_segments: List[np.ndarray] = []
    all_beats: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    used_records: List[str] = []

    for rec_id in record_ids:
        hea_path = raw_dir / f"{rec_id}.hea"
        dat_path = raw_dir / f"{rec_id}.dat"
        atr_path = raw_dir / f"{rec_id}.atr"
        if not (hea_path.exists() and dat_path.exists() and atr_path.exists()):
            logger.warning("Skipping record %s (missing .hea/.dat/.atr in %s).", rec_id, raw_dir)
            continue

        segs, beats, labels = _extract_record_data(
            rec_id,
            raw_dir=raw_dir,
            cfg=cfg,
            max_segments=max_segments_per_rec,
            max_beats=max_beats_per_rec,
        )
        if len(segs) > 0:
            all_segments.append(segs)
        if len(beats) > 0:
            all_beats.append(beats)
            all_labels.append(labels)
        used_records.append(rec_id)

    if not all_segments or not all_beats:
        raise RuntimeError(
            f"Partition '{partition_name}' yielded no usable data from {raw_dir}. "
            "Run python -m training.download_dataset first."
        )

    clean_segments = np.concatenate(all_segments, axis=0).astype(np.float32)
    X_beats = np.concatenate(all_beats, axis=0).astype(np.float32)
    y_beats = np.concatenate(all_labels, axis=0).astype(np.int64)

    # Generate deterministic noisy validation/test pairs for reproducible denoising benchmarks
    rng = np.random.default_rng(seed + hash(partition_name) % 1000)
    noisy_segments = np.zeros_like(clean_segments)
    fs = float(cfg["signal"]["target_fs"])
    for idx in range(len(clean_segments)):
        noisy_seg, _, _ = add_composite_ecg_noise(
            clean_segments[idx],
            fs=fs,
            intensity="random",
            noise_cfg=cfg.get("noise"),
            rng=rng,
        )
        noisy_segments[idx] = noisy_seg.astype(np.float32)

    np.savez_compressed(
        out_dir / f"denoiser_{partition_name}.npz",
        clean=clean_segments,
        noisy=noisy_segments,
    )
    np.savez_compressed(
        out_dir / f"classifier_{partition_name}.npz",
        X=X_beats,
        y=y_beats,
    )

    class_counts = {cls: int(np.sum(y_beats == AAMI_TO_INDEX[cls])) for cls in AAMI_CLASSES}
    logger.info(
        "Prepared %s: %d records, %d denoiser segments, %d beats %s",
        partition_name,
        len(used_records),
        len(clean_segments),
        len(X_beats),
        class_counts,
    )
    return {
        "records": used_records,
        "num_records": len(used_records),
        "num_denoiser_segments": int(len(clean_segments)),
        "num_beats": int(len(X_beats)),
        "class_counts": class_counts,
    }


def prepare_all_datasets(profile: str = "quick") -> Dict[str, Any]:
    """Prepare patient-wise train, validation, and test datasets for the chosen profile."""
    cfg = load_config()
    ensure_directories(cfg)
    seed = int(cfg["training"].get("seed", 42))
    set_seed(seed)

    prof_cfg = cfg["training"]["profiles"].get(profile)
    if prof_cfg is None:
        raise ValueError(f"Unknown training profile '{profile}'. Expected 'quick' or 'full'.")

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    out_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / profile
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = cfg["dataset"]
    train_set = set(ds_cfg["train_records"])
    val_set = set(ds_cfg["val_records"])
    test_set = set(ds_cfg["test_records"])
    assert not (train_set & val_set), "Patient overlap between train and val!"
    assert not (train_set & test_set), "Patient overlap between train and test!"
    assert not (val_set & test_set), "Patient overlap between val and test!"

    max_segs = int(prof_cfg["max_segments_per_record"])
    max_beats = int(prof_cfg["max_beats_per_record"])

    summary: Dict[str, Any] = {
        "profile": profile,
        "patient_wise_verified": True,
        "partitions": {},
    }
    for part_name, rec_key in [("train", "train_records"), ("val", "val_records"), ("test", "test_records")]:
        # Never truncate test evaluation beats unnecessarily if full, and keep quick test fast & clean
        part_info = prepare_partition(
            partition_name=part_name,
            record_ids=list(ds_cfg[rec_key]),
            raw_dir=raw_dir,
            out_dir=out_dir,
            cfg=cfg,
            max_segments_per_rec=max_segs,
            max_beats_per_rec=max_beats,
            seed=seed,
        )
        summary["partitions"][part_name] = part_info

    summary_path = out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved dataset summary to %s", summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare patient-wise MIT-BIH datasets.")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    args = parser.parse_args()
    prepare_all_datasets(profile=args.profile)


if __name__ == "__main__":
    main()

