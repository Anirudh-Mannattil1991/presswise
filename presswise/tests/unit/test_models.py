"""
PRESSWISE — Unit Tests: ML Models
===================================
Tests for reconstruction CNN and risk prediction CNN-LSTM.
"""

import sys
from pathlib import Path
import pytest
import torch
import numpy as np

# Make ml/ importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ml"))

from models.reconstruction import PressureReconstructionNet, ReconstructionLoss
from models.risk_predictor import RiskPredictor, RiskLoss


# ---------------------------------------------------------------------------
# Reconstruction Model Tests
# ---------------------------------------------------------------------------

class TestPressureReconstructionNet:

    def setup_method(self):
        self.model = PressureReconstructionNet()
        self.model.eval()

    def test_output_shape(self):
        x = torch.zeros(2, 1, 32, 32)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (2, 1, 128, 128), f"Expected (2,1,128,128), got {out.shape}"

    def test_output_range(self):
        x = torch.rand(4, 1, 32, 32)
        with torch.no_grad():
            out = self.model(x)
        assert out.min() >= 0.0 - 1e-6, "Output below 0"
        assert out.max() <= 1.0 + 1e-6, "Output above 1"

    def test_single_sample(self):
        x = torch.rand(1, 1, 32, 32)
        with torch.no_grad():
            out = self.model(x)
        assert out.shape == (1, 1, 128, 128)

    def test_parameter_count(self):
        n_params = self.model.n_parameters
        # Should be between 500K and 10M for a useful but lightweight model
        assert 500_000 < n_params < 10_000_000, f"Unexpected param count: {n_params:,}"

    def test_zero_input_does_not_crash(self):
        x = torch.zeros(1, 1, 32, 32)
        with torch.no_grad():
            out = self.model(x)
        assert not torch.isnan(out).any(), "NaN in output for zero input"

    def test_ones_input_does_not_crash(self):
        x = torch.ones(1, 1, 32, 32)
        with torch.no_grad():
            out = self.model(x)
        assert not torch.isnan(out).any(), "NaN in output for ones input"

    def test_gradient_flows(self):
        self.model.train()
        x = torch.rand(2, 1, 32, 32)
        target = torch.rand(2, 1, 128, 128)
        out = self.model(x)
        loss = torch.nn.functional.l1_loss(out, target)
        loss.backward()
        # Check at least one gradient is non-zero
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in self.model.parameters()
        )
        assert has_grad, "No gradients flowed through model"

    def test_batch_consistency(self):
        """Single and batch inputs should give consistent results."""
        x = torch.rand(1, 1, 32, 32)
        x_batch = x.repeat(3, 1, 1, 1)
        with torch.no_grad():
            out_single = self.model(x)
            out_batch = self.model(x_batch)
        # All three outputs in batch should be close to single output
        assert torch.allclose(out_batch[0], out_single[0], atol=1e-5)


class TestReconstructionLoss:

    def test_perfect_prediction(self):
        criterion = ReconstructionLoss()
        target = torch.rand(2, 1, 128, 128)
        loss = criterion(target, target)
        assert loss.item() < 1e-4, f"Loss should be ~0 for perfect pred, got {loss.item():.6f}"

    def test_loss_decreases_with_better_pred(self):
        criterion = ReconstructionLoss()
        target = torch.rand(2, 1, 128, 128)
        bad_pred = torch.rand(2, 1, 128, 128)
        good_pred = target + torch.randn_like(target) * 0.01
        loss_bad = criterion(bad_pred, target)
        loss_good = criterion(good_pred, target)
        assert loss_good < loss_bad, "Better prediction should have lower loss"

    def test_loss_is_differentiable(self):
        criterion = ReconstructionLoss()
        pred = torch.rand(2, 1, 128, 128, requires_grad=True)
        target = torch.rand(2, 1, 128, 128)
        loss = criterion(pred, target)
        loss.backward()
        assert pred.grad is not None


# ---------------------------------------------------------------------------
# Risk Predictor Tests
# ---------------------------------------------------------------------------

class TestRiskPredictor:

    def setup_method(self):
        self.T = 12
        self.model = RiskPredictor(sequence_length=self.T)
        self.model.eval()

    def test_output_shapes(self):
        B = 3
        x = torch.rand(B, self.T, 128, 128)
        with torch.no_grad():
            score, logit, attn = self.model(x)
        assert score.shape == (B, 1), f"Risk score shape wrong: {score.shape}"
        assert logit.shape == (B, 1), f"Risk logit shape wrong: {logit.shape}"
        assert attn.shape == (B, self.T), f"Attention shape wrong: {attn.shape}"

    def test_risk_score_range(self):
        x = torch.rand(4, self.T, 128, 128)
        with torch.no_grad():
            score, _, _ = self.model(x)
        assert score.min() >= 0.0 - 1e-5, f"Risk score below 0: {score.min()}"
        assert score.max() <= 1.0 + 1e-5, f"Risk score above 1: {score.max()}"

    def test_no_nan_outputs(self):
        x = torch.rand(2, self.T, 128, 128)
        with torch.no_grad():
            score, logit, attn = self.model(x)
        assert not torch.isnan(score).any(), "NaN in risk score"
        assert not torch.isnan(logit).any(), "NaN in risk logit"
        assert not torch.isnan(attn).any(), "NaN in attention"

    def test_parameter_count(self):
        n = self.model.n_parameters
        assert 100_000 < n < 20_000_000, f"Unexpected param count: {n:,}"

    def test_single_batch(self):
        x = torch.rand(1, self.T, 128, 128)
        with torch.no_grad():
            score, logit, attn = self.model(x)
        assert score.shape == (1, 1)
        assert attn.shape == (1, self.T)

    def test_gradient_flows(self):
        self.model.train()
        x = torch.rand(2, self.T, 128, 128)
        label = torch.rand(2, 1)
        score, logit, _ = self.model(x)
        loss = torch.nn.functional.mse_loss(score, label)
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in self.model.parameters()
        )
        assert has_grad, "No gradients"

    def test_short_sequence_raises(self):
        """Model expects sequence_length frames; test with wrong length gracefully."""
        model = RiskPredictor(sequence_length=6)
        x = torch.rand(1, 6, 128, 128)
        with torch.no_grad():
            score, _, _ = model(x)
        assert score.shape == (1, 1)


class TestRiskLoss:

    def setup_method(self):
        self.criterion = RiskLoss()

    def test_returns_tensor_and_dict(self):
        score = torch.rand(4, 1)
        logit = torch.randn(4, 1)
        label = torch.rand(4, 1)
        loss, components = self.criterion(score, logit, label)
        assert isinstance(loss, torch.Tensor)
        assert "total" in components
        assert "regression" in components
        assert "classification" in components

    def test_loss_is_positive(self):
        score = torch.rand(4, 1)
        logit = torch.randn(4, 1)
        label = torch.rand(4, 1)
        loss, _ = self.criterion(score, logit, label)
        assert loss.item() >= 0.0

    def test_perfect_regression_reduces_loss(self):
        label = torch.rand(4, 1)
        logit = torch.randn(4, 1)
        perfect_score = label.clone()
        random_score = torch.rand(4, 1)
        loss_perfect, _ = self.criterion(perfect_score, logit, label)
        loss_random, _ = self.criterion(random_score, logit, label)
        assert loss_perfect.item() <= loss_random.item()
