"""
PRESSWISE — Risk Prediction Model Training Pipeline
=====================================================
Trains the CNN-LSTM temporal risk prediction model.

Usage:
    python training/train_risk_model.py \
        --data_path ../../datasets/synthetic \
        --sequence_length 12 \
        --epochs 30 \
        --batch_size 8 \
        --output_dir ../../checkpoints/risk
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.risk_predictor import RiskPredictor, RiskLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HIGH_RISK_THRESHOLD = 0.60


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RiskDataset(Dataset):
    """
    Dataset for temporal risk prediction training.

    Loads dense pressure sequences and extracts rolling windows of length T.
    Labels are risk scores at the final frame of each window.
    """

    def __init__(
        self,
        data_dir: Path,
        sequence_length: int = 12,
        stride: int = 4,
    ) -> None:
        self.sequence_length = sequence_length
        self.windows: List[np.ndarray] = []
        self.labels: List[float] = []

        dense_dir = data_dir / "dense"
        labels_dir = data_dir / "labels"

        for dense_path in sorted(dense_dir.glob("*.npy")):
            label_path = labels_dir / dense_path.name
            if not label_path.exists():
                continue

            dense_seq = np.load(str(dense_path))   # (T, 128, 128)
            risk_labels = np.load(str(label_path)) # (T,)
            T = dense_seq.shape[0]

            # Extract rolling windows
            for start in range(0, T - sequence_length + 1, stride):
                end = start + sequence_length
                window = dense_seq[start:end]           # (seq_len, 128, 128)
                label = float(risk_labels[end - 1])     # risk at last frame
                self.windows.append(window)
                self.labels.append(label)

        logger.info(
            "RiskDataset: %d windows (seq_len=%d, stride=%d) from %s",
            len(self.windows), sequence_length, stride, data_dir,
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        window = torch.from_numpy(self.windows[idx] / 100.0).float()  # (T, 128, 128)
        label = torch.tensor([self.labels[idx]], dtype=torch.float32)  # (1,)
        return window, label


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: RiskLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_mae = 0.0

    for window, label in loader:
        window, label = window.to(device), label.to(device)
        optimizer.zero_grad()
        risk_score, risk_logit, _ = model(window)
        loss, components = criterion(risk_score, risk_logit, label)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += components["total"]
        total_mae += (risk_score - label).abs().mean().item()

    n = len(loader)
    return {"loss": total_loss / n, "mae": total_mae / n}


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: RiskLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    all_scores: List[float] = []
    all_labels: List[float] = []
    total_loss = 0.0

    for window, label in loader:
        window, label = window.to(device), label.to(device)
        risk_score, risk_logit, _ = model(window)
        _, components = criterion(risk_score, risk_logit, label)
        total_loss += components["total"]

        all_scores.extend(risk_score.squeeze(1).cpu().numpy().tolist())
        all_labels.extend(label.squeeze(1).cpu().numpy().tolist())

    # Metrics
    scores_np = np.array(all_scores)
    labels_np = np.array(all_labels)
    binary_pred = (scores_np >= HIGH_RISK_THRESHOLD).astype(int)
    binary_true = (labels_np >= HIGH_RISK_THRESHOLD).astype(int)

    mae = float(np.abs(scores_np - labels_np).mean())

    try:
        auc = roc_auc_score(binary_true, scores_np)
    except Exception:
        auc = 0.0

    try:
        f1 = f1_score(binary_true, binary_pred, zero_division=0)
    except Exception:
        f1 = 0.0

    return {
        "loss": total_loss / len(loader),
        "mae": mae,
        "auc": auc,
        "f1": f1,
    }


def train(
    data_path: Path,
    output_dir: Path,
    sequence_length: int = 12,
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 5e-4,
    num_workers: int = 4,
    device_str: str = "auto",
) -> None:
    """Full training pipeline for the risk prediction model."""

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info("Training on: %s", device)

    # Datasets
    train_ds = RiskDataset(data_path / "train", sequence_length=sequence_length, stride=4)
    val_ds = RiskDataset(data_path / "val", sequence_length=sequence_length, stride=1)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )

    # Model
    model = RiskPredictor(sequence_length=sequence_length).to(device)
    logger.info("RiskPredictor parameters: %s", f"{model.n_parameters:,}")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    criterion = RiskLoss()

    output_dir.mkdir(parents=True, exist_ok=True)
    best_auc = 0.0
    history = {"train": [], "val": []}

    logger.info("Starting risk model training for %d epochs", epochs)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            "Epoch %3d/%d | Train loss=%.4f mae=%.3f | Val loss=%.4f mae=%.3f AUC=%.3f F1=%.3f | %.1fs",
            epoch, epochs,
            train_metrics["loss"], train_metrics["mae"],
            val_metrics["loss"], val_metrics["mae"], val_metrics["auc"], val_metrics["f1"],
            elapsed,
        )

        history["train"].append({**train_metrics, "epoch": epoch})
        history["val"].append({**val_metrics, "epoch": epoch})

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "sequence_length": sequence_length,
                },
                output_dir / "best.pt",
            )
            logger.info("  ✅ New best checkpoint (AUC=%.4f)", best_auc)

    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Training complete. Best AUC: %.4f", best_auc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PRESSWISE risk predictor")
    parser.add_argument("--data_path", type=str, default="../../datasets/synthetic")
    parser.add_argument("--output_dir", type=str, default="../../checkpoints/risk")
    parser.add_argument("--sequence_length", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    train(
        data_path=Path(args.data_path),
        output_dir=Path(args.output_dir),
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        device_str=args.device,
    )
