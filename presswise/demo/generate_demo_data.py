"""
PRESSWISE — Demo Dataset Generator
=====================================
Generates a small, fast demo dataset for immediate use
without the full synthetic generation pipeline.

Usage:
    python demo/generate_demo_data.py

Output:
    demo/outputs/demo_pressure_sequence.npy
    demo/outputs/demo_risk_labels.npy
    demo/outputs/demo_metadata.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))
from data.synthetic_generator import generate_patient_sequence, POSTURES

OUTPUT_DIR = Path(__file__).parent / "outputs"

def generate_demo_data(n_sequences: int = 4, sequence_length: int = 48) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating {n_sequences} demo sequences (length={sequence_length})...")
    sequences = []
    for i in range(n_sequences):
        seq = generate_patient_sequence(
            patient_id=i,
            sequence_length=sequence_length,
            rng=np.random.default_rng(i * 7),
        )
        sequences.append(seq)
        print(f"  Patient {i+1}/{n_sequences}: max_risk={seq['risk_labels'].max():.3f}")

    # Save as numpy arrays
    all_sparse = np.stack([s["sparse_sequence"] for s in sequences], axis=0)  # (N, T, 32, 32)
    all_dense = np.stack([s["dense_sequence"] for s in sequences], axis=0)    # (N, T, 128, 128)
    all_labels = np.stack([s["risk_labels"] for s in sequences], axis=0)      # (N, T)

    np.save(OUTPUT_DIR / "demo_sparse_sequences.npy", all_sparse)
    np.save(OUTPUT_DIR / "demo_dense_sequences.npy", all_dense)
    np.save(OUTPUT_DIR / "demo_risk_labels.npy", all_labels)

    meta = {
        "n_sequences": n_sequences,
        "sequence_length": sequence_length,
        "sparse_shape": list(all_sparse.shape),
        "dense_shape": list(all_dense.shape),
        "patients": [
            {
                "id": i,
                "weight_kg": round(s["metadata"]["weight_kg"], 1),
                "max_risk": round(float(s["risk_labels"].max()), 3),
                "posture_sequence": list(set(s["posture_labels"])),
            }
            for i, s in enumerate(sequences)
        ],
    }
    with open(OUTPUT_DIR / "demo_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Demo data saved to {OUTPUT_DIR}")
    print(f"   Sparse: {all_sparse.shape}")
    print(f"   Dense:  {all_dense.shape}")
    print(f"   Labels: {all_labels.shape}")


if __name__ == "__main__":
    generate_demo_data()
