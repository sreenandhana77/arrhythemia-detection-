"""Train the 1D U-Net ECG denoiser on paired clean/noisy MIT-BIH segments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from models.unet_1d import CombinedDenoisingLoss, UNet1D
from preprocessing.noise_generation import add_composite_ecg_noise
from utils.helpers import ensure_directories, get_device, get_logger, load_config, resolve_path, set_seed
from utils.metrics import compute_snr_db

logger = get_logger("train_unet")


class DynamicNoisyECGDataset(Dataset):
    """Training dataset generating controlled composite noise on-the-fly per epoch."""

    def __init__(
        self,
        clean_segments: np.ndarray,
        fs: float,
        noise_cfg: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        self.clean = clean_segments.astype(np.float32)
        self.fs = float(fs)
        self.noise_cfg = noise_cfg
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean_sig = self.clean[idx]
        noisy_sig, _, _ = add_composite_ecg_noise(
            clean_sig,
            fs=self.fs,
            intensity="random",
            noise_cfg=self.noise_cfg,
            rng=self.rng,
        )
        x = torch.from_numpy(noisy_sig.astype(np.float32)).unsqueeze(0)
        y = torch.from_numpy(clean_sig).unsqueeze(0)
        return x, y


class FixedPairECGDataset(Dataset):
    """Validation/Test dataset with fixed deterministic noisy-clean pairs."""

    def __init__(self, noisy_segments: np.ndarray, clean_segments: np.ndarray) -> None:
        self.noisy = noisy_segments.astype(np.float32)
        self.clean = clean_segments.astype(np.float32)

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.noisy[idx]).unsqueeze(0),
            torch.from_numpy(self.clean[idx]).unsqueeze(0),
        )


def train_unet_model(
    profile: str = "quick",
    epochs: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train 1D U-Net denoiser with checkpointing, LR scheduler, and early stopping."""
    cfg = load_config()
    ensure_directories(cfg)
    set_seed(int(cfg["training"].get("seed", 42)))
    device = get_device()
    logger.info("Training 1D U-Net on device: %s (profile=%s)", device, profile)

    prof_cfg = cfg["training"]["profiles"][profile]
    data_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / profile
    train_npz = np.load(data_dir / "denoiser_train.npz")
    val_npz = np.load(data_dir / "denoiser_val.npz")

    fs = float(cfg["signal"]["target_fs"])
    train_ds = DynamicNoisyECGDataset(
        train_npz["clean"], fs=fs, noise_cfg=cfg.get("noise"), seed=int(cfg["training"].get("seed", 42))
    )
    val_ds = FixedPairECGDataset(val_npz["noisy"], val_npz["clean"])

    batch_size = int(prof_cfg["unet_batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model_cfg = cfg["models"]["unet"]
    model = UNet1D(
        in_channels=int(model_cfg["in_channels"]),
        base_channels=int(model_cfg["base_channels"]),
        depth=int(model_cfg["depth"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    criterion = CombinedDenoisingLoss()
    lr = float(prof_cfg["unet_lr"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    ckpt_path = resolve_path(cfg["paths"]["unet_checkpoint"])
    history_path = ckpt_path.parent / "unet_training_history.json"
    total_epochs = int(epochs if epochs is not None else prof_cfg["unet_epochs"])
    patience = int(prof_cfg["patience"])

    start_epoch = 1
    best_val_loss = float("inf")
    no_improve = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_snr_db": [], "lr": []}

    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        logger.info("Resumed U-Net training from epoch %d (best_val_loss=%.5f)", start_epoch, best_val_loss)

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        train_losses: List[float] = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses: List[float] = []
        val_snrs: List[float] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                vloss = criterion(preds, yb)
                val_losses.append(float(vloss.item()))
                p_np = preds.squeeze(1).cpu().numpy()
                y_np = yb.squeeze(1).cpu().numpy()
                for i in range(len(p_np)):
                    val_snrs.append(compute_snr_db(y_np[i], p_np[i]))

        mean_train = float(np.mean(train_losses))
        mean_val = float(np.mean(val_losses))
        mean_snr = float(np.mean(val_snrs))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(mean_val)

        history["train_loss"].append(mean_train)
        history["val_loss"].append(mean_val)
        history["val_snr_db"].append(mean_snr)
        history["lr"].append(cur_lr)

        logger.info(
            "Epoch %d/%d | train_loss=%.5f | val_loss=%.5f | val_snr=%.2f dB | lr=%.2e",
            epoch,
            total_epochs,
            mean_train,
            mean_val,
            mean_snr,
            cur_lr,
        )

        if mean_val < best_val_loss - 1e-5:
            best_val_loss = mean_val
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_snr_db": mean_snr,
                    "model_config": model_cfg,
                    "profile": profile,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", patience)
                break

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Saved best 1D U-Net checkpoint to %s (val_loss=%.5f)", ckpt_path, best_val_loss)
    return {"checkpoint": str(ckpt_path), "best_val_loss": best_val_loss, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D U-Net ECG denoiser.")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_unet_model(profile=args.profile, epochs=args.epochs, resume=args.resume)


if __name__ == "__main__":
    main()

