"""
PRESSWISE — Reconstruction Model Training Pipeline
====================================================
Trains the sparse-to-dense CNN pressure map reconstruction model.

Usage:
    python training/train_reconstruction.py \
        --data_path ../../datasets/synthetic \
        --epochs 50 \
        --batch_size 16 \
        --lr 1e-3 \
        --output_dir ../../checkpoints/reconstruction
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.reconstruction import PressureReconstructionNet, ReconstructionLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ReconstructionDataset(Dataset):
    """
    Dataset for sparse→dense reconstruction training.

    Loads sparse (32×32) and dense (128×128) pressure map pairs.
    Each patient sequence is flattened to individual frames.
    """

    def __init__(self, data_dir: Path, augment: bool = False) -> None:
        self.augment = augment
        self.sparse_frames: List[np.ndarray] = []
        self.dense_frames: List[np.ndarray] = []

        sparse_dir = data_dir / "sparse"
        dense_dir = data_dir / "dense"

        if not sparse_dir.exists():
            raise FileNotFoundError(f"Sparse data directory not found: {sparse_dir}")

        for sparse_path in sorted(sparse_dir.glob("*.npy")):
            dense_path = dense_dir / sparse_path.name
            if not dense_path.exists():
                continue
            sparse_seq = np.load(str(sparse_path))  # (T, 32, 32)
            dense_seq = np.load(str(dense_path))    # (T, 128, 128)
            for t in range(sparse_seq.shape[0]):
                self.sparse_frames.append(sparse_seq[t])
                self.dense_frames.append(dense_seq[t])

        logger.info("Loaded %d frames from %s", len(self.sparse_frames), data_dir)

    def __len__(self) -> int:
        return len(self.sparse_frames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sparse = self.sparse_frames[idx].copy()
        dense = self.dense_frames[idx].copy()

        if self.augment:
            # Random horizontal flip
            if np.random.random() > 0.5:
                sparse = np.fliplr(sparse).copy()
                dense = np.fliplr(dense).copy()
            # Random vertical flip (less common clinically, but adds robustness)
            if np.random.random() > 0.8:
                sparse = np.flipud(sparse).copy()
                dense = np.flipud(dense).copy()
            # Additive noise augmentation
            sparse = np.clip(sparse + np.random.normal(0, 1.0, sparse.shape), 0, 100)

        # Normalise to [0, 1]
        sparse_t = torch.from_numpy(sparse / 100.0).float().unsqueeze(0)  # (1, 32, 32)
        dense_t = torch.from_numpy(dense / 100.0).float().unsqueeze(0)    # (1, 128, 128)
        return sparse_t, dense_t


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_mae = 0.0

    for batch_idx, (sparse, dense) in enumerate(loader):
        sparse, dense = sparse.to(device), dense.to(device)
        optimizer.zero_grad()
        pred = model(sparse)
        loss = criterion(pred, dense)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        # MAE in original scale (0–100)
        with torch.no_grad():
            mae = (pred - dense).abs().mean().item() * 100.0
            total_mae += mae

    n = len(loader)
    return {"loss": total_loss / n, "mae": total_mae / n}


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    total_psnr = 0.0

    for sparse, dense in loader:
        sparse, dense = sparse.to(device), dense.to(device)
        pred = model(sparse)
        loss = criterion(pred, dense)
        total_loss += loss.item()
        mae = (pred - dense).abs().mean().item() * 100.0
        total_mae += mae

        # PSNR (in [0,1] range)
        mse = ((pred - dense) ** 2).mean().item()
        psnr = -10 * np.log10(mse + 1e-8)
        total_psnr += psnr

    n = len(loader)
    return {
        "loss": total_loss / n,
        "mae": total_mae / n,
        "psnr": total_psnr / n,
    }


def train(
    data_path: Path,
    output_dir: Path,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    num_workers: int = 4,
    device_str: str = "auto",
) -> None:
    """Full training pipeline for the reconstruction model."""

    # Device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info("Training on: %s", device)

    # Datasets
    train_ds = ReconstructionDataset(data_path / "train", augment=True)
    val_ds = ReconstructionDataset(data_path / "val", augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == "cuda",
    )

    # Model
    model = PressureReconstructionNet().to(device)
    logger.info("Model parameters: %s", f"{model.n_parameters:,}")

    # Optimizer & scheduler
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    criterion = ReconstructionLoss(l1_weight=0.7, ssim_weight=0.3)

    # Output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history = {"train": [], "val": []}

    logger.info("Starting training for %d epochs", epochs)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            "Epoch %3d/%d | Train loss=%.4f mae=%.2f | Val loss=%.4f mae=%.2f psnr=%.1f | %.1fs",
            epoch, epochs,
            train_metrics["loss"], train_metrics["mae"],
            val_metrics["loss"], val_metrics["mae"], val_metrics["psnr"],
            elapsed,
        )

        history["train"].append({**train_metrics, "epoch": epoch})
        history["val"].append({**val_metrics, "epoch": epoch})

        # Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "val_metrics": val_metrics,
                },
                output_dir / "best.pt",
            )
            logger.info("  ✅ New best checkpoint saved (val_loss=%.4f)", best_val_loss)

        # Save latest checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save(model.state_dict(), output_dir / f"epoch_{epoch:03d}.pt")

    # Save training history
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Training complete. Best val loss: %.4f", best_val_loss)
    logger.info("Checkpoints saved to: %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PRESSWISE reconstruction model")
    parser.add_argument("--data_path", type=str, default="../../datasets/synthetic")
    parser.add_argument("--output_dir", type=str, default="../../checkpoints/reconstruction")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    train(
        data_path=Path(args.data_path),
        output_dir=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        device_str=args.device,
    )
