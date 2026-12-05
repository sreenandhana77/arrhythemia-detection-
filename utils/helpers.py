"""Core configuration, logging, device, and path utilities for ECG Intelligence."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def get_logger(name: str = "ecg_intelligence", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted logger instance."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def load_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the ecg_intelligence project root."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def ensure_directories(cfg: Optional[Dict[str, Any]] = None) -> None:
    """Ensure required data, model, and output directories exist."""
    if cfg is None:
        cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    for key in [
        "raw_data_dir",
        "processed_data_dir",
        "samples_dir",
        "saved_models_dir",
        "evaluation_dir",
        "reports_dir",
    ]:
        if key in paths_cfg:
            resolve_path(paths_cfg[key]).mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    """Automatically select CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device_summary() -> Dict[str, Any]:
    """Return human-readable compute device metadata."""
    cuda_available = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "device": "cuda" if cuda_available else "cpu",
        "cuda_available": cuda_available,
        "torch_version": torch.__version__,
    }
    if cuda_available:
        info["device_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    else:
        info["device_name"] = "CPU"
        info["gpu_count"] = 0
    return info


def set_seed(seed: int = 42) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

