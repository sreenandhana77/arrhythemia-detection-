"""Download MIT-BIH Arrhythmia Database records from PhysioNet using WFDB."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import wfdb

from utils.helpers import ensure_directories, get_logger, load_config, resolve_path

logger = get_logger("download_dataset")


def get_all_configured_records(cfg: dict) -> List[str]:
    """Return sorted unique list of MIT-BIH record IDs across train, val, and test partitions."""
    ds = cfg["dataset"]
    records = sorted(
        set(ds["train_records"]) | set(ds["val_records"]) | set(ds["test_records"])
    )
    return records


def download_mitdb_records(
    records: Optional[List[str]] = None,
    raw_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Download specified MIT-BIH records (.hea, .dat, .atr) from PhysioNet."""
    cfg = load_config()
    ensure_directories(cfg)
    target_dir = raw_dir or resolve_path(cfg["paths"]["raw_data_dir"])
    target_dir.mkdir(parents=True, exist_ok=True)

    rec_list = records or get_all_configured_records(cfg)
    missing_records = []
    for rec in rec_list:
        hea = target_dir / f"{rec}.hea"
        dat = target_dir / f"{rec}.dat"
        atr = target_dir / f"{rec}.atr"
        if force or not (hea.exists() and dat.exists() and atr.exists()):
            missing_records.append(rec)

    if not missing_records:
        logger.info("All %d MIT-BIH records already exist in %s.", len(rec_list), target_dir)
        return target_dir

    logger.info(
        "Downloading %d MIT-BIH records from PhysioNet (mitdb) into %s...",
        len(missing_records),
        target_dir,
    )
    wfdb.dl_database(
        "mitdb",
        dl_dir=str(target_dir),
        records=missing_records,
        keep_subdirs=False,
        overwrite=force,
    )
    logger.info("Finished downloading MIT-BIH records.")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MIT-BIH Arrhythmia Database via WFDB.")
    parser.add_argument("--records", nargs="*", default=None, help="Optional subset of record IDs (e.g. 100 101)")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()
    download_mitdb_records(records=args.records, force=args.force)


if __name__ == "__main__":
    main()

