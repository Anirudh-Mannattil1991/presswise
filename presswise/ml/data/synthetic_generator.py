"""
PRESSWISE Synthetic Pressure Map Dataset Generator
===================================================
Generates realistic synthetic pressure maps for model training and evaluation.

Features:
- Multiple anatomical postures (supine, lateral, semi-recumbent)
- Realistic pressure distributions based on biomechanical literature
- Temporal sequences with posture transitions
- Noise injection: Gaussian, motion artifacts, temporal drift
- Patient variability: weight, BMI, skin turgor
- Configurable train/val/test splits

Usage:
    python data/synthetic_generator.py \
        --output ../../datasets/synthetic \
        --n_patients 100 \
        --sequence_length 48

Output structure:
    datasets/synthetic/
        train/
            sequences/  — (.npy) temporal sequences
            labels/     — risk labels
        val/
        test/
        metadata.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "backend"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Anatomical constants
# ---------------------------------------------------------------------------

POSTURES = ["supine", "lateral_left", "lateral_right", "semi_recumbent", "prone"]

# Anatomical pressure hotspots: (center_y, center_x, sigma_y, sigma_x, amplitude_base)
POSTURE_HOTSPOTS: Dict[str, List[Tuple]] = {
    "supine": [
        (15, 64, 8, 10, 45),    # occiput
        (35, 42, 7, 9, 38),     # left shoulder
        (35, 86, 7, 9, 38),     # right shoulder
        (50, 64, 6, 5, 25),     # thoracic
        (80, 64, 10, 12, 72),   # sacrum ← primary risk
        (108, 39, 6, 7, 55),    # left heel
        (108, 89, 6, 7, 55),    # right heel
    ],
    "lateral_left": [
        (15, 44, 7, 7, 42),     # occiput left
        (35, 34, 8, 8, 65),     # left shoulder ← risk
        (80, 36, 10, 10, 78),   # left trochanter ← primary risk
        (95, 44, 6, 6, 48),     # left knee
        (110, 46, 5, 5, 52),    # left malleolus
    ],
    "lateral_right": [
        (15, 84, 7, 7, 42),
        (35, 94, 8, 8, 65),
        (80, 92, 10, 10, 78),
        (95, 84, 6, 6, 48),
        (110, 82, 5, 5, 52),
    ],
    "semi_recumbent": [
        (75, 64, 10, 13, 68),   # sacrum/coccyx
        (50, 64, 8, 6, 35),     # thoracic
        (108, 44, 7, 7, 60),    # left heel
        (108, 84, 7, 7, 60),    # right heel
        (35, 46, 6, 8, 30),     # left shoulder
        (35, 82, 6, 8, 30),     # right shoulder
    ],
    "prone": [
        (12, 64, 6, 8, 35),
        (40, 64, 10, 12, 55),
        (75, 46, 8, 7, 60),
        (75, 82, 8, 7, 60),
        (115, 49, 5, 5, 30),
        (115, 79, 5, 5, 30),
    ],
}

ROWS, COLS = 128, 128
SPARSE_ROWS, SPARSE_COLS = 32, 32


# ---------------------------------------------------------------------------
# Pressure Map Generation
# ---------------------------------------------------------------------------

def _gaussian(
    rows: int, cols: int, cy: int, cx: int, sy: int, sx: int, amp: float
) -> np.ndarray:
    y = np.arange(rows)[:, None]
    x = np.arange(cols)[None, :]
    return amp * np.exp(
        -(((y - cy) ** 2) / (2 * sy**2) + ((x - cx) ** 2) / (2 * sx**2))
    )


def generate_dense_map(
    posture: str,
    weight_kg: float = 70.0,
    rng: Optional[np.random.Generator] = None,
    noise_std: float = 2.0,
    drift: float = 0.0,
    motion_artifact_prob: float = 0.03,
) -> np.ndarray:
    """
    Generate a synthetic dense pressure map (128×128) for a given posture.

    Args:
        posture: One of POSTURES.
        weight_kg: Patient weight (modulates amplitudes).
        rng: Random number generator.
        noise_std: Gaussian noise std dev.
        drift: Temporal pressure drift (builds over time in position).
        motion_artifact_prob: Probability of motion artifact.

    Returns:
        float32 array of shape (128, 128), values in [0, 100].
    """
    if rng is None:
        rng = np.random.default_rng()

    weight_factor = 0.65 + (weight_kg / 70.0) * 0.35
    grid = np.zeros((ROWS, COLS), dtype=np.float32)

    hotspots = POSTURE_HOTSPOTS.get(posture, POSTURE_HOTSPOTS["supine"])
    for cy, cx, sy, sx, amp in hotspots:
        # Patient variability: jitter hotspot positions slightly
        cy_j = int(cy + rng.integers(-3, 4))
        cx_j = int(cx + rng.integers(-3, 4))
        amp_j = amp * weight_factor * rng.uniform(0.90, 1.10)
        grid += _gaussian(ROWS, COLS, cy_j, cx_j, sy, sx, amp_j).astype(np.float32)

    # Gaussian noise
    grid += rng.normal(0, noise_std, (ROWS, COLS)).astype(np.float32)

    # Temporal drift
    grid += drift

    # Motion artifact
    if rng.random() < motion_artifact_prob:
        r = rng.integers(10, ROWS - 10)
        c = rng.integers(10, COLS - 10)
        grid[r - 5 : r + 5, c - 5 : c + 5] += rng.uniform(10, 30)

    return np.clip(grid, 0.0, 100.0).astype(np.float32)


def dense_to_sparse(
    dense: np.ndarray,
    missing_rate: float = 0.40,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate sparse textile sensor acquisition.

    Downsamples 128×128 → 32×32 and randomly zeros ~40% of pixels
    to simulate missing/faulty sensor nodes.

    Args:
        dense: Dense pressure map (128, 128).
        missing_rate: Fraction of sensors to zero out.
        rng: Random generator.

    Returns:
        Sparse array (32, 32).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Area-average downsampling
    sparse = dense.reshape(SPARSE_ROWS, ROWS // SPARSE_ROWS, SPARSE_COLS, COLS // SPARSE_COLS)
    sparse = sparse.mean(axis=(1, 3)).astype(np.float32)

    # Random sensor failures
    mask = (rng.random((SPARSE_ROWS, SPARSE_COLS)) > missing_rate).astype(np.float32)
    return sparse * mask


def generate_risk_label(
    sequence: np.ndarray,  # (T, 128, 128)
    posture: str,
    posture_duration_min: float,
) -> float:
    """
    Generate a ground-truth risk score for a pressure sequence.

    Risk increases with:
    - Duration in current posture
    - Mean pressure in high-risk zones
    - Braden score proxy (weight, posture type)

    Returns:
        Risk score in [0.0, 1.0].
    """
    latest = sequence[-1]

    # Zone-based component
    zone_risks = []
    for cy, cx, sy, sx, base_amp in POSTURE_HOTSPOTS.get(posture, []):
        r0, r1 = max(0, cy - sy), min(ROWS, cy + sy)
        c0, c1 = max(0, cx - sx), min(COLS, cx + sx)
        region = latest[r0:r1, c0:c1]
        zone_risks.append(float(region.mean()) / 100.0)

    zone_score = max(zone_risks) if zone_risks else 0.0

    # Temporal accumulation component
    seq_mean = float(sequence.mean()) / 100.0
    temporal_score = min(posture_duration_min / 120.0, 1.0)

    # Weighted combination
    risk = 0.5 * zone_score + 0.3 * seq_mean + 0.2 * temporal_score

    # High-risk postures have higher baseline risk
    posture_multiplier = {
        "supine": 1.0,
        "lateral_left": 1.1,
        "lateral_right": 1.1,
        "semi_recumbent": 1.15,
        "prone": 0.9,
    }.get(posture, 1.0)

    return float(np.clip(risk * posture_multiplier, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Sequence Generation
# ---------------------------------------------------------------------------

def generate_patient_sequence(
    patient_id: int,
    sequence_length: int = 48,
    posture_transition_prob: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """
    Generate a full temporal sequence for one simulated patient.

    Returns a dict with:
        - sparse_sequence: (T, 32, 32) - input to reconstruction model
        - dense_sequence:  (T, 128, 128) - reconstruction ground truth
        - risk_labels:     (T,) - risk score at each frame
        - posture_labels:  (T,) str - posture at each frame
        - metadata: dict
    """
    if rng is None:
        rng = np.random.default_rng(patient_id)

    weight_kg = rng.uniform(50.0, 110.0)
    posture = rng.choice(POSTURES)
    posture_start_frame = 0

    sparse_sequence = np.zeros((sequence_length, SPARSE_ROWS, SPARSE_COLS), dtype=np.float32)
    dense_sequence = np.zeros((sequence_length, ROWS, COLS), dtype=np.float32)
    risk_labels = np.zeros(sequence_length, dtype=np.float32)
    posture_labels = []

    noise_std = rng.uniform(1.5, 4.0)

    for t in range(sequence_length):
        # Posture transition
        if t > 0 and rng.random() < posture_transition_prob:
            posture = rng.choice(POSTURES)
            posture_start_frame = t

        posture_duration_min = (t - posture_start_frame) * 0.5  # 0.5 min per frame
        drift = min(posture_duration_min / 60.0, 1.0) * 8.0

        dense = generate_dense_map(
            posture=posture,
            weight_kg=weight_kg,
            rng=rng,
            noise_std=noise_std,
            drift=drift,
        )
        sparse = dense_to_sparse(dense, missing_rate=rng.uniform(0.30, 0.50), rng=rng)

        dense_sequence[t] = dense
        sparse_sequence[t] = sparse
        posture_labels.append(posture)

        # Compute risk label using context window up to current frame
        context = dense_sequence[max(0, t - 11) : t + 1]
        risk_labels[t] = generate_risk_label(context, posture, posture_duration_min)

    return {
        "patient_id": patient_id,
        "sparse_sequence": sparse_sequence,
        "dense_sequence": dense_sequence,
        "risk_labels": risk_labels,
        "posture_labels": posture_labels,
        "metadata": {
            "weight_kg": float(weight_kg),
            "noise_std": float(noise_std),
            "sequence_length": sequence_length,
        },
    }


# ---------------------------------------------------------------------------
# Dataset Writer
# ---------------------------------------------------------------------------

def save_dataset(
    samples: List[Dict],
    output_dir: Path,
    split_name: str,
) -> Dict:
    """Save generated samples to disk in .npy format."""
    split_dir = output_dir / split_name
    sparse_dir = split_dir / "sparse"
    dense_dir = split_dir / "dense"
    labels_dir = split_dir / "labels"

    for d in [sparse_dir, dense_dir, labels_dir]:
        d.mkdir(parents=True, exist_ok=True)

    index = []
    for sample in samples:
        pid = sample["patient_id"]
        np.save(sparse_dir / f"patient_{pid:04d}.npy", sample["sparse_sequence"])
        np.save(dense_dir / f"patient_{pid:04d}.npy", sample["dense_sequence"])
        np.save(labels_dir / f"patient_{pid:04d}.npy", sample["risk_labels"])

        # Save posture labels as text
        with open(labels_dir / f"patient_{pid:04d}_postures.json", "w") as f:
            json.dump(sample["posture_labels"], f)

        index.append({"patient_id": pid, **sample["metadata"]})

    # Save split index
    with open(split_dir / "index.json", "w") as f:
        json.dump(index, f, indent=2)

    logger.info("Saved %d samples to %s/%s", len(samples), output_dir, split_name)
    return {"n_samples": len(samples), "split": split_name}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_dataset(
    output_dir: Path,
    n_patients: int = 100,
    sequence_length: int = 48,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> None:
    """Generate the full synthetic dataset with train/val/test splits."""
    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Generating %d patient sequences (length=%d)...", n_patients, sequence_length
    )
    t0 = time.time()

    samples = []
    for i in range(n_patients):
        patient_rng = np.random.default_rng(seed + i)
        sample = generate_patient_sequence(
            patient_id=i,
            sequence_length=sequence_length,
            rng=patient_rng,
        )
        samples.append(sample)
        if (i + 1) % 10 == 0:
            logger.info("  Generated %d / %d patients", i + 1, n_patients)

    # Shuffle and split
    rng.shuffle(samples)  # type: ignore[arg-type]
    n_train = int(n_patients * train_frac)
    n_val = int(n_patients * val_frac)

    train_samples = samples[:n_train]
    val_samples = samples[n_train : n_train + n_val]
    test_samples = samples[n_train + n_val :]

    # Save splits
    splits_info = {}
    for split_name, split_samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        info = save_dataset(split_samples, output_dir, split_name)
        splits_info[split_name] = info

    # Dataset metadata
    elapsed = time.time() - t0
    metadata = {
        "n_patients": n_patients,
        "sequence_length": sequence_length,
        "sparse_shape": [SPARSE_ROWS, SPARSE_COLS],
        "dense_shape": [ROWS, COLS],
        "postures": POSTURES,
        "seed": seed,
        "generation_time_s": round(elapsed, 1),
        "splits": splits_info,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("✅ Dataset generation complete in %.1fs", elapsed)
    logger.info("   Train: %d  Val: %d  Test: %d", len(train_samples), len(val_samples), len(test_samples))
    logger.info("   Output: %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PRESSWISE synthetic dataset")
    parser.add_argument("--output", type=str, default="../../datasets/synthetic")
    parser.add_argument("--n_patients", type=int, default=100)
    parser.add_argument("--sequence_length", type=int, default=48)
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_dataset(
        output_dir=Path(args.output),
        n_patients=args.n_patients,
        sequence_length=args.sequence_length,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
    )
