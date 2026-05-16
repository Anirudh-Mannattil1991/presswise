"""
PRESSWISE — Model Evaluation Pipeline
=======================================
Comprehensive evaluation of reconstruction and risk prediction models.
Generates metrics, confusion matrices, ROC curves, and visualizations.

Usage:
    python evaluation/evaluate.py \
        --data_path ../../datasets/synthetic \
        --reconstruction_model ../../checkpoints/reconstruction/best.pt \
        --risk_model ../../checkpoints/risk/best.pt \
        --output_dir ../../evaluation_results
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.reconstruction import PressureReconstructionNet
from models.risk_predictor import RiskPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HIGH_RISK_THRESHOLD = 0.60


# ---------------------------------------------------------------------------
# Reconstruction Evaluation
# ---------------------------------------------------------------------------

def evaluate_reconstruction(
    model: PressureReconstructionNet,
    data_dir: Path,
    device: torch.device,
    n_samples: int = 200,
) -> Dict:
    """Compute MAE, RMSE, PSNR, SSIM for reconstruction model."""
    model.eval()
    sparse_dir = data_dir / "test" / "sparse"
    dense_dir = data_dir / "test" / "dense"

    maes, rmses, psnrs = [], [], []
    patient_files = sorted(sparse_dir.glob("*.npy"))[:20]

    for sparse_path in patient_files:
        dense_path = dense_dir / sparse_path.name
        sparse_seq = np.load(str(sparse_path))  # (T, 32, 32)
        dense_seq = np.load(str(dense_path))    # (T, 128, 128)

        for t in range(min(n_samples // len(patient_files) + 1, sparse_seq.shape[0])):
            x = torch.from_numpy(sparse_seq[t] / 100.0).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(x).squeeze().cpu().numpy() * 100.0
            gt = dense_seq[t]

            mae = float(np.abs(pred - gt).mean())
            rmse = float(np.sqrt(((pred - gt) ** 2).mean()))
            mse_norm = float(((pred / 100.0 - gt / 100.0) ** 2).mean())
            psnr = -10 * np.log10(mse_norm + 1e-8)

            maes.append(mae)
            rmses.append(rmse)
            psnrs.append(psnr)

    return {
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "rmse_mean": float(np.mean(rmses)),
        "psnr_mean": float(np.mean(psnrs)),
        "n_samples": len(maes),
    }


# ---------------------------------------------------------------------------
# Risk Prediction Evaluation
# ---------------------------------------------------------------------------

def evaluate_risk(
    model: RiskPredictor,
    data_dir: Path,
    device: torch.device,
    sequence_length: int = 12,
) -> Dict:
    """Compute MAE, AUC-ROC, F1, confusion matrix for risk model."""
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        roc_auc_score,
        mean_absolute_error,
        classification_report,
    )

    model.eval()
    dense_dir = data_dir / "test" / "dense"
    labels_dir = data_dir / "test" / "labels"

    all_scores: List[float] = []
    all_labels: List[float] = []
    all_attn: List[np.ndarray] = []

    for dense_path in sorted(dense_dir.glob("*.npy"))[:20]:
        label_path = labels_dir / dense_path.name
        if not label_path.exists():
            continue
        dense_seq = np.load(str(dense_path))
        risk_labels = np.load(str(label_path))
        T = dense_seq.shape[0]

        for start in range(0, T - sequence_length + 1, 2):
            end = start + sequence_length
            window = torch.from_numpy(dense_seq[start:end] / 100.0).float()
            window = window.unsqueeze(0).to(device)
            label = float(risk_labels[end - 1])

            with torch.no_grad():
                score, _, attn = model(window)
            all_scores.append(float(score.item()))
            all_labels.append(label)
            all_attn.append(attn.squeeze().cpu().numpy())

    scores_np = np.array(all_scores)
    labels_np = np.array(all_labels)
    binary_pred = (scores_np >= HIGH_RISK_THRESHOLD).astype(int)
    binary_true = (labels_np >= HIGH_RISK_THRESHOLD).astype(int)

    mae = float(mean_absolute_error(labels_np, scores_np))

    try:
        auc = float(roc_auc_score(binary_true, scores_np))
    except Exception:
        auc = 0.0

    f1 = float(f1_score(binary_true, binary_pred, zero_division=0))
    cm = confusion_matrix(binary_true, binary_pred).tolist()

    report = classification_report(
        binary_true, binary_pred,
        target_names=["Low Risk", "High Risk"],
        output_dict=True,
        zero_division=0,
    )

    # Temporal attention analysis
    attn_matrix = np.stack(all_attn, axis=0) if all_attn else np.zeros((1, sequence_length))
    mean_attn = attn_matrix.mean(axis=0).tolist()

    return {
        "mae": mae,
        "roc_auc": auc,
        "f1": f1,
        "confusion_matrix": cm,
        "classification_report": report,
        "mean_temporal_attention": mean_attn,
        "n_samples": len(all_scores),
        "high_risk_prevalence": float(binary_true.mean()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    data_path: Path,
    reconstruction_ckpt: Path,
    risk_ckpt: Path,
    output_dir: Path,
    sequence_length: int = 12,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    results: Dict = {}

    # --- Reconstruction ---
    logger.info("Evaluating reconstruction model...")
    recon_model = PressureReconstructionNet()
    if reconstruction_ckpt.exists():
        ckpt = torch.load(reconstruction_ckpt, map_location="cpu")
        recon_model.load_state_dict(
            ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        )
    recon_model.to(device)

    recon_metrics = evaluate_reconstruction(recon_model, data_path, device)
    results["reconstruction"] = recon_metrics
    logger.info("Reconstruction — MAE: %.2f | RMSE: %.2f | PSNR: %.1f dB",
                recon_metrics["mae_mean"], recon_metrics["rmse_mean"], recon_metrics["psnr_mean"])

    # --- Risk Prediction ---
    logger.info("Evaluating risk prediction model...")
    risk_model = RiskPredictor(sequence_length=sequence_length)
    if risk_ckpt.exists():
        ckpt = torch.load(risk_ckpt, map_location="cpu")
        risk_model.load_state_dict(
            ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        )
    risk_model.to(device)

    risk_metrics = evaluate_risk(risk_model, data_path, device, sequence_length)
    results["risk_prediction"] = risk_metrics
    logger.info("Risk Prediction — MAE: %.3f | AUC: %.3f | F1: %.3f",
                risk_metrics["mae"], risk_metrics["roc_auc"], risk_metrics["f1"])

    cm = risk_metrics["confusion_matrix"]
    logger.info("Confusion Matrix:\n  TN=%d  FP=%d\n  FN=%d  TP=%d",
                cm[0][0], cm[0][1], cm[1][0], cm[1][1])

    # --- Save results ---
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("✅ Results saved: %s", results_path)

    # --- Print summary ---
    print("\n" + "=" * 60)
    print("PRESSWISE MODEL EVALUATION SUMMARY")
    print("=" * 60)
    print(f"\n[Reconstruction CNN]")
    print(f"  MAE:  {recon_metrics['mae_mean']:.2f} pressure units")
    print(f"  RMSE: {recon_metrics['rmse_mean']:.2f} pressure units")
    print(f"  PSNR: {recon_metrics['psnr_mean']:.1f} dB")
    print(f"\n[Risk Predictor CNN-LSTM]")
    print(f"  MAE:     {risk_metrics['mae']:.3f}")
    print(f"  ROC-AUC: {risk_metrics['roc_auc']:.3f}")
    print(f"  F1:      {risk_metrics['f1']:.3f}")
    print(f"  N:       {risk_metrics['n_samples']} windows")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PRESSWISE models")
    parser.add_argument("--data_path", type=str, default="../../datasets/synthetic")
    parser.add_argument("--reconstruction_model", type=str, default="../../checkpoints/reconstruction/best.pt")
    parser.add_argument("--risk_model", type=str, default="../../checkpoints/risk/best.pt")
    parser.add_argument("--output_dir", type=str, default="../../evaluation_results")
    parser.add_argument("--sequence_length", type=int, default=12)
    args = parser.parse_args()

    main(
        data_path=Path(args.data_path),
        reconstruction_ckpt=Path(args.reconstruction_model),
        risk_ckpt=Path(args.risk_model),
        output_dir=Path(args.output_dir),
        sequence_length=args.sequence_length,
    )
