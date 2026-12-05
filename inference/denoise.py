"""1D U-Net ECG denoising inference module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from models.unet_1d import UNet1D
from preprocessing.signal_preprocessing import (
    reconstruct_from_windows,
    segment_signal_windows,
)
from utils.helpers import get_device, load_config, resolve_path
from utils.metrics import evaluate_denoising_metrics


class ModelNotTrainedError(RuntimeError):
    """Raised when a required trained model checkpoint is missing."""


def load_unet_model(
    checkpoint_path: Optional[Path | str] = None,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> tuple[UNet1D, Dict[str, Any]]:
    """Load the trained 1D U-Net denoiser checkpoint. Never returns random weights."""
    cfg = config or load_config()
    ckpt_path = resolve_path(
        checkpoint_path if checkpoint_path is not None else cfg["paths"]["unet_checkpoint"]
    )
    if not ckpt_path.exists():
        raise ModelNotTrainedError(
            f"Training Required: 1D U-Net checkpoint not found at {ckpt_path}. "
            "Run python -m training.train_unet first."
        )

    dev = device or get_device()
    checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model_cfg = checkpoint.get("model_config", cfg["models"]["unet"])
    model = UNet1D(
        in_channels=int(model_cfg.get("in_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        depth=int(model_cfg.get("depth", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(dev)
    model.eval()
    return model, checkpoint


def denoise_ecg_signal(
    preprocessed_signal: np.ndarray,
    fs: float = 360.0,
    model: Optional[UNet1D] = None,
    config: Optional[Dict[str, Any]] = None,
    clean_reference: Optional[np.ndarray] = None,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Run 1D U-Net denoising on a preprocessed ECG signal and compute metrics."""
    cfg = config or load_config()
    dev = get_device()
    if model is None:
        model, checkpoint = load_unet_model(config=cfg, device=dev)
    else:
        model = model.to(dev)
        model.eval()
        checkpoint = {}

    sig = np.asarray(preprocessed_signal, dtype=np.float32)
    win_len = int(cfg["signal"].get("denoiser_segment_samples", 1800))
    step_size = max(1, win_len // 2)  # 50% overlap-add for smooth boundary transitions
    windows, orig_len = segment_signal_windows(sig, window_length=win_len, step_size=step_size)

    denoised_windows = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            xb = torch.from_numpy(windows[start : start + batch_size]).unsqueeze(1).to(dev)
            yb = model(xb).squeeze(1).detach().cpu().numpy()
            denoised_windows.append(yb)

    denoised_stack = np.concatenate(denoised_windows, axis=0)
    denoised_sig = reconstruct_from_windows(denoised_stack, original_length=orig_len, step_size=step_size)
    removed_noise = sig.astype(np.float64) - denoised_sig

    metrics = evaluate_denoising_metrics(
        noisy=sig,
        denoised=denoised_sig,
        fs=fs,
        clean_reference=clean_reference,
    )

    return {
        "denoised_signal": denoised_sig,
        "removed_noise": removed_noise,
        "metrics": metrics,
        "num_windows": int(len(windows)),
        "window_length": int(win_len),
        "checkpoint_meta": {
            "epoch": checkpoint.get("epoch"),
            "val_loss": checkpoint.get("best_val_loss"),
            "profile": checkpoint.get("profile"),
        },
    }

