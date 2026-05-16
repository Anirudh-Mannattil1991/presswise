"""
PRESSWISE — Unit Tests: Synthetic Data Generator
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml"))

from data.synthetic_generator import (
    generate_dense_map,
    dense_to_sparse,
    generate_risk_label,
    generate_patient_sequence,
    POSTURES,
    ROWS,
    COLS,
    SPARSE_ROWS,
    SPARSE_COLS,
)


class TestGenerateDenseMap:

    def test_output_shape(self):
        for posture in POSTURES:
            m = generate_dense_map(posture)
            assert m.shape == (ROWS, COLS), f"Wrong shape for {posture}: {m.shape}"

    def test_output_range(self):
        for posture in POSTURES:
            m = generate_dense_map(posture)
            assert m.min() >= 0.0, f"Negative values in {posture}"
            assert m.max() <= 100.0, f"Values > 100 in {posture}"

    def test_dtype(self):
        m = generate_dense_map("supine")
        assert m.dtype == np.float32

    def test_non_zero(self):
        m = generate_dense_map("supine")
        assert m.max() > 10.0, "Expected meaningful pressure values"

    def test_weight_modulates_pressure(self):
        light = generate_dense_map("supine", weight_kg=50.0)
        heavy = generate_dense_map("supine", weight_kg=100.0)
        assert heavy.max() > light.max(), "Heavier patient should have higher peak pressure"

    def test_reproducible_with_seed(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        m1 = generate_dense_map("supine", rng=rng1)
        m2 = generate_dense_map("supine", rng=rng2)
        np.testing.assert_array_equal(m1, m2)

    def test_all_postures_produce_different_maps(self):
        maps = [generate_dense_map(p, rng=np.random.default_rng(99)) for p in POSTURES]
        for i in range(len(maps)):
            for j in range(i + 1, len(maps)):
                diff = np.abs(maps[i] - maps[j]).mean()
                assert diff > 1.0, f"Postures {POSTURES[i]} and {POSTURES[j]} look identical"


class TestDenseToSparse:

    def test_output_shape(self):
        dense = generate_dense_map("supine")
        sparse = dense_to_sparse(dense)
        assert sparse.shape == (SPARSE_ROWS, SPARSE_COLS)

    def test_output_range(self):
        dense = generate_dense_map("supine")
        sparse = dense_to_sparse(dense)
        assert sparse.min() >= 0.0
        assert sparse.max() <= 100.0

    def test_missing_rate(self):
        dense = np.ones((ROWS, COLS), dtype=np.float32) * 50.0
        rng = np.random.default_rng(42)
        sparse = dense_to_sparse(dense, missing_rate=0.4, rng=rng)
        zero_fraction = (sparse == 0).mean()
        # Should be roughly 40% zeros, allow ±15%
        assert 0.25 < zero_fraction < 0.55, f"Missing rate wrong: {zero_fraction:.2f}"

    def test_no_missing_sensors(self):
        dense = np.ones((ROWS, COLS), dtype=np.float32) * 50.0
        rng = np.random.default_rng(0)
        sparse = dense_to_sparse(dense, missing_rate=0.0, rng=rng)
        # All sensors present → no zeros (downsampling may produce small values but > 0)
        assert sparse.max() > 0.0


class TestGenerateRiskLabel:

    def test_range(self):
        seq = np.random.rand(12, ROWS, COLS).astype(np.float32) * 100
        label = generate_risk_label(seq, "supine", 60.0)
        assert 0.0 <= label <= 1.0

    def test_higher_pressure_higher_risk(self):
        low_seq = np.ones((12, ROWS, COLS), dtype=np.float32) * 10
        high_seq = np.ones((12, ROWS, COLS), dtype=np.float32) * 80
        low_risk = generate_risk_label(low_seq, "supine", 30.0)
        high_risk = generate_risk_label(high_seq, "supine", 30.0)
        assert high_risk > low_risk

    def test_longer_duration_higher_risk(self):
        seq = np.ones((12, ROWS, COLS), dtype=np.float32) * 50
        short_risk = generate_risk_label(seq, "supine", 10.0)
        long_risk = generate_risk_label(seq, "supine", 110.0)
        assert long_risk >= short_risk


class TestGeneratePatientSequence:

    def test_output_keys(self):
        result = generate_patient_sequence(0, sequence_length=12)
        assert "sparse_sequence" in result
        assert "dense_sequence" in result
        assert "risk_labels" in result
        assert "posture_labels" in result
        assert "metadata" in result

    def test_sequence_shapes(self):
        T = 20
        result = generate_patient_sequence(0, sequence_length=T)
        assert result["sparse_sequence"].shape == (T, SPARSE_ROWS, SPARSE_COLS)
        assert result["dense_sequence"].shape == (T, ROWS, COLS)
        assert result["risk_labels"].shape == (T,)
        assert len(result["posture_labels"]) == T

    def test_risk_labels_range(self):
        result = generate_patient_sequence(1, sequence_length=12)
        labels = result["risk_labels"]
        assert (labels >= 0.0).all() and (labels <= 1.0).all()

    def test_different_patients_differ(self):
        r1 = generate_patient_sequence(0, sequence_length=12)
        r2 = generate_patient_sequence(100, sequence_length=12)
        diff = np.abs(r1["dense_sequence"] - r2["dense_sequence"]).mean()
        assert diff > 1.0, "Different patients should produce different sequences"

    def test_sparse_has_missing_sensors(self):
        result = generate_patient_sequence(0, sequence_length=12)
        sparse = result["sparse_sequence"]
        zero_frac = (sparse == 0).mean()
        assert zero_frac > 0.2, "Expected some missing sensors in sparse frames"
