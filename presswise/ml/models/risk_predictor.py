"""
PRESSWISE — CNN-LSTM Pressure Injury Risk Predictor
=====================================================
Temporal risk prediction model combining:
  - Spatial CNN feature extractor (applied per-frame)
  - Bidirectional LSTM for temporal modelling
  - Attention mechanism for interpretable risk attribution
  - Binary classification head (high risk / low risk)
  - Continuous risk score regression head

Input:  (B, T, 128, 128) — sequence of T dense pressure maps
Output: (risk_score: float, high_risk: bool, attention_weights)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Spatial Feature Extractor (CNN)
# ---------------------------------------------------------------------------

class SpatialFeatureExtractor(nn.Module):
    """
    Lightweight CNN to extract spatial pressure features from a single frame.

    Input:  (B, 1, 128, 128)
    Output: (B, feature_dim)
    """

    def __init__(self, feature_dim: int = 128) -> None:
        super().__init__()
        self.feature_dim = feature_dim

        self.encoder = nn.Sequential(
            # Stage 1: 128 → 64
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Stage 2: 64 → 32
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Stage 3: 32 → 16
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Stage 4: 16 → 8
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Stage 5: 8 → 4
            nn.Conv2d(128, feature_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # global average pool
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, 128, 128)
        Returns:
            (B, feature_dim)
        """
        return self.encoder(x).flatten(1)


# ---------------------------------------------------------------------------
# Temporal Attention
# ---------------------------------------------------------------------------

class TemporalAttention(nn.Module):
    """
    Scaled dot-product self-attention over the time dimension.
    Produces attention weights for interpretable temporal attribution.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim**0.5

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, hidden_dim)
        Returns:
            context: (B, hidden_dim) — attended representation
            weights: (B, T) — attention weights
        """
        Q = self.query(x)   # (B, T, H)
        K = self.key(x)
        V = self.value(x)

        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (B, T, T)
        weights = F.softmax(scores, dim=-1)                      # (B, T, T)

        context = torch.bmm(weights, V)                          # (B, T, H)
        # Pool over time with attention: take the last time step's attended output
        context = context[:, -1, :]                              # (B, H)
        frame_weights = weights[:, -1, :]                        # (B, T)

        return context, frame_weights


# ---------------------------------------------------------------------------
# Risk Predictor
# ---------------------------------------------------------------------------

class RiskPredictor(nn.Module):
    """
    CNN-LSTM temporal risk prediction model.

    Architecture:
        1. CNN spatial feature extraction (per frame, shared weights)
        2. BiLSTM temporal modelling
        3. Temporal attention
        4. Dual output heads: regression (risk score) + classification (high risk)

    Input:  (B, T, 128, 128)
    Outputs:
        risk_score:    (B, 1)  continuous risk score in [0, 1]
        risk_logit:    (B, 1)  raw logit for binary high-risk classification
        attn_weights:  (B, T)  temporal attention weights for interpretability
    """

    def __init__(
        self,
        sequence_length: int = 12,
        feature_dim: int = 128,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim

        # Spatial CNN (shared across time steps)
        self.spatial_extractor = SpatialFeatureExtractor(feature_dim=feature_dim)

        # Temporal LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_hidden * 2  # bidirectional

        # Temporal attention
        self.attention = TemporalAttention(lstm_out_dim)

        # Shared representation
        self.shared_fc = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )

        # Risk score regression head
        self.regression_head = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # Binary classification head (high risk vs low risk)
        self.classification_head = nn.Linear(64, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LSTM,)):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, 128, 128) — sequence of dense pressure maps.

        Returns:
            risk_score:   (B, 1) in [0, 1]
            risk_logit:   (B, 1) raw classification logit
            attn_weights: (B, T) temporal importance weights
        """
        B, T, H, W = x.shape

        # --- Spatial feature extraction (per frame) ---
        # Reshape to (B*T, 1, H, W) for efficient batch processing
        x_flat = x.view(B * T, 1, H, W)
        features_flat = self.spatial_extractor(x_flat)  # (B*T, feature_dim)
        features = features_flat.view(B, T, self.feature_dim)  # (B, T, feature_dim)

        # --- Temporal LSTM ---
        lstm_out, _ = self.lstm(features)  # (B, T, lstm_hidden*2)

        # --- Attention ---
        context, attn_weights = self.attention(lstm_out)  # (B, H), (B, T)

        # --- Shared representation ---
        shared = self.shared_fc(context)  # (B, 64)

        # --- Output heads ---
        risk_score = self.regression_head(shared)         # (B, 1)
        risk_logit = self.classification_head(shared)     # (B, 1)

        return risk_score, risk_logit, attn_weights

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

class RiskLoss(nn.Module):
    """
    Combined regression + classification loss for risk prediction.

    L_total = λ1 * MSE(risk_score, label) + λ2 * BCE(risk_logit, binary_label)
    """

    def __init__(
        self,
        regression_weight: float = 0.6,
        classification_weight: float = 0.4,
        high_risk_threshold: float = 0.60,
    ) -> None:
        super().__init__()
        self.reg_weight = regression_weight
        self.cls_weight = classification_weight
        self.threshold = high_risk_threshold
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        risk_score: torch.Tensor,
        risk_logit: torch.Tensor,
        risk_label: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            risk_score:  (B, 1) predicted risk in [0, 1]
            risk_logit:  (B, 1) raw classification logit
            risk_label:  (B, 1) ground truth risk in [0, 1]

        Returns:
            total loss, dict of component losses
        """
        reg_loss = self.mse(risk_score, risk_label)
        binary_label = (risk_label >= self.threshold).float()
        cls_loss = self.bce(risk_logit, binary_label)
        total = self.reg_weight * reg_loss + self.cls_weight * cls_loss

        return total, {
            "regression": reg_loss.item(),
            "classification": cls_loss.item(),
            "total": total.item(),
        }


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = RiskPredictor(sequence_length=12)
    print(f"RiskPredictor — {model.n_parameters:,} parameters")

    B, T, H, W = 2, 12, 128, 128
    dummy = torch.rand(B, T, H, W)
    score, logit, weights = model(dummy)

    print(f"Input:        {dummy.shape}")
    print(f"Risk score:   {score.shape}  range [{score.min():.3f}, {score.max():.3f}]")
    print(f"Risk logit:   {logit.shape}")
    print(f"Attn weights: {weights.shape}  sum={weights.sum(dim=1)}")
    assert score.shape == (B, 1)
    assert weights.shape == (B, T)
    print("✅ All checks passed")
