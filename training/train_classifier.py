"""Train the CNN-BiLSTM-Attention 5-class AAMI arrhythmia classifier with patient-wise splits."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from models.cnn_bilstm_attention import CNNBiLSTMAttention
from utils.helpers import ensure_directories, get_device, get_logger, load_config, resolve_path, set_seed

logger = get_logger("train_classifier")


def compute_smoothed_class_weights(y: np.ndarray, num_classes: int = 5) -> torch.Tensor:
    """Compute square-root inverse-frequency class weights to handle MIT-BIH imbalance stably."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = 1.0 / np.sqrt(counts)
    normalized = raw_weights / np.mean(raw_weights)
    normalized = np.clip(normalized, 0.25, 8.0)
    return torch.tensor(normalized, dtype=torch.float32)


def train_classifier_model(
    profile: str = "quick",
    epochs: Optional[int] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train CNN-BiLSTM-Attention with class-weighted cross-entropy, early stopping, and checkpointing."""
    cfg = load_config()
    ensure_directories(cfg)
    set_seed(int(cfg["training"].get("seed", 42)))
    device = get_device()
    logger.info("Training CNN-BiLSTM-Attention on device: %s (profile=%s)", device, profile)

    prof_cfg = cfg["training"]["profiles"][profile]
    data_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / profile
    train_npz = np.load(data_dir / "classifier_train.npz")
    val_npz = np.load(data_dir / "classifier_val.npz")

    X_train = torch.from_numpy(train_npz["X"].astype(np.float32)).unsqueeze(1)
    y_train = torch.from_numpy(train_npz["y"].astype(np.int64))
    X_val = torch.from_numpy(val_npz["X"].astype(np.float32)).unsqueeze(1)
    y_val = torch.from_numpy(val_npz["y"].astype(np.int64))

    batch_size = int(prof_cfg["classifier_batch_size"])
    num_workers = int(cfg["training"].get("num_workers", 0))
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model_cfg = cfg["models"]["classifier"]
    model = CNNBiLSTMAttention(
        in_channels=int(model_cfg["in_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        cnn_channels=tuple(model_cfg["cnn_channels"]),
        lstm_hidden=int(model_cfg["lstm_hidden"]),
        lstm_layers=int(model_cfg["lstm_layers"]),
        attention_dim=int(model_cfg["attention_dim"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    class_weights = compute_smoothed_class_weights(train_npz["y"], num_classes=int(model_cfg["num_classes"])).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    lr = float(prof_cfg["classifier_lr"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    ckpt_path = resolve_path(cfg["paths"]["classifier_checkpoint"])
    history_path = ckpt_path.parent / "classifier_training_history.json"
    total_epochs = int(epochs if epochs is not None else prof_cfg["classifier_epochs"])
    patience = int(prof_cfg["patience"])

    start_epoch = 1
    best_val_f1 = -1.0
    no_improve = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        logger.info("Resumed classifier training from epoch %d (best_val_f1=%.4f)", start_epoch, best_val_f1)

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        train_losses: List[float] = []
        tr_preds: List[int] = []
        tr_targets: List[int] = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
            tr_preds.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())
            tr_targets.extend(yb.detach().cpu().tolist())

        model.eval()
        val_losses: List[float] = []
        val_preds: List[int] = []
        val_targets: List[int] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vloss = criterion(logits, yb)
                val_losses.append(float(vloss.item()))
                val_preds.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())
                val_targets.extend(yb.detach().cpu().tolist())

        mean_tr_loss = float(np.mean(train_losses))
        mean_val_loss = float(np.mean(val_losses))
        tr_acc = float(accuracy_score(tr_targets, tr_preds))
        val_acc = float(accuracy_score(val_targets, val_preds))
        val_f1 = float(f1_score(val_targets, val_preds, average="macro", zero_division=0))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_f1)

        history["train_loss"].append(mean_tr_loss)
        history["val_loss"].append(mean_val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(cur_lr)

        logger.info(
            "Epoch %d/%d | tr_loss=%.4f | val_loss=%.4f | tr_acc=%.3f | val_acc=%.3f | val_macro_f1=%.4f",
            epoch,
            total_epochs,
            mean_tr_loss,
            mean_val_loss,
            tr_acc,
            val_acc,
            val_f1,
        )

        # Save checkpoint on macro F1 improvement (or first epoch)
        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_f1": best_val_f1,
                    "val_acc": val_acc,
                    "class_weights": class_weights.detach().cpu().tolist(),
                    "model_config": model_cfg,
                    "profile": profile,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping triggered after %d epochs without macro F1 gain.", patience)
                break

        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Saved best classifier checkpoint to %s (val_macro_f1=%.4f)", ckpt_path, best_val_f1)
    return {"checkpoint": str(ckpt_path), "best_val_f1": best_val_f1, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM-Attention classifier.")
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_classifier_model(profile=args.profile, epochs=args.epochs, resume=args.resume)


if __name__ == "__main__":
    main()

