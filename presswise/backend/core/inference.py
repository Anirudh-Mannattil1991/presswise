"""
PRESSWISE Inference Orchestrator
==================================
Handles model loading, sparse-to-dense reconstruction, and risk prediction.
Falls back to mock inference (numpy-based) when ONNX models are not available.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class InferenceOrchestrator:
    """
    Orchestrates the two-stage inference pipeline:
      1. Sparse → Dense CNN reconstruction
      2. CNN-LSTM temporal risk prediction

    When ONNX models are present, uses ONNX Runtime for low-latency inference.
    Falls back to realistic mock inference for demo/prototype purposes.
    """

    def __init__(self, settings) -> None:
        self.settings = settings
        self._recon_session = None
        self._risk_session = None
        self._use_mock = settings.USE_MOCK_INFERENCE
        self._recon_latency_ms: float = 0.0
        self._risk_latency_ms: float = 0.0
        logger.info("InferenceOrchestrator created (mock=%s)", self._use_mock)

    async def load_models(self) -> None:
        """Attempt to load ONNX models; fall back to mock if unavailable."""
        recon_path = Path(self.settings.RECONSTRUCTION_MODEL_PATH)
        risk_path = Path(self.settings.RISK_MODEL_PATH)

        if not self._use_mock and recon_path.exists() and risk_path.exists():
            try:
                import onnxruntime as ort  # type: ignore[import]

                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                sess_opts = ort.SessionOptions()
                sess_opts.inter_op_num_threads = 2
                sess_opts.intra_op_num_threads = 2

                self._recon_session = ort.InferenceSession(
                    str(recon_path), sess_options=sess_opts, providers=providers
                )
                self._risk_session = ort.InferenceSession(
                    str(risk_path), sess_options=sess_opts, providers=providers
                )
                self._use_mock = False
                logger.info("✅ ONNX models loaded successfully")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load ONNX models (%s). Using mock inference.", exc)
                self._use_mock = True
        else:
            logger.info("Using mock inference (models not found or mock mode enabled)")
            self._use_mock = True

    async def reconstruct(self, sparse_frame: np.ndarray) -> np.ndarray:
        """
        Reconstruct dense 128×128 pressure map from sparse 32×32 sensor array.

        Args:
            sparse_frame: Sparse sensor readings, shape (32, 32), values [0, 100].

        Returns:
            Dense pressure map, shape (128, 128), values [0, 100].
        """
        t0 = time.monotonic()

        if self._use_mock or self._recon_session is None:
            dense = self._mock_reconstruct(sparse_frame)
        else:
            dense = self._onnx_reconstruct(sparse_frame)

        self._recon_latency_ms = (time.monotonic() - t0) * 1000
        return dense

    async def predict_risk(self, pressure_history: List[np.ndarray]) -> float:
        """
        Predict 30-minute pressure injury risk from pressure history sequence.

        Args:
            pressure_history: List of recent dense maps, newest first, length >= RISK_SEQUENCE_LENGTH.

        Returns:
            Risk score in [0.0, 1.0].
        """
        t0 = time.monotonic()

        if self._use_mock or self._risk_session is None:
            score = self._mock_predict_risk(pressure_history)
        else:
            score = self._onnx_predict_risk(pressure_history)

        self._risk_latency_ms = (time.monotonic() - t0) * 1000
        return float(np.clip(score, 0.0, 1.0))

    # -----------------------------------------------------------------------
    # ONNX Inference
    # -----------------------------------------------------------------------
    def _onnx_reconstruct(self, sparse_frame: np.ndarray) -> np.ndarray:
        """Run ONNX reconstruction model."""
        # Normalise to [0, 1], add batch + channel dims
        x = (sparse_frame / 100.0).astype(np.float32)
        x = x[np.newaxis, np.newaxis, :, :]  # (1, 1, 32, 32)
        input_name = self._recon_session.get_inputs()[0].name
        output = self._recon_session.run(None, {input_name: x})[0]
        dense = output[0, 0] * 100.0  # (128, 128)
        return np.clip(dense, 0, 100).astype(np.float32)

    def _onnx_predict_risk(self, pressure_history: List[np.ndarray]) -> float:
        """Run ONNX risk prediction model."""
        seq = np.stack(pressure_history, axis=0)  # (T, 128, 128)
        seq = (seq / 100.0).astype(np.float32)
        seq = seq[np.newaxis, np.newaxis, :, :, :]  # (1, 1, T, 128, 128)
        input_name = self._risk_session.get_inputs()[0].name
        output = self._risk_session.run(None, {input_name: seq})[0]
        return float(output[0, 0])

    # -----------------------------------------------------------------------
    # Mock Inference (for demo / prototype without trained models)
    # -----------------------------------------------------------------------
    def _mock_reconstruct(self, sparse_frame: np.ndarray) -> np.ndarray:
        """
        Mock reconstruction using bicubic upsampling + smoothing.
        Simulates CNN output quality for demo purposes.
        """
        from skimage.transform import resize as sk_resize  # type: ignore[import]
        from scipy.ndimage import gaussian_filter  # type: ignore[import]

        # Upscale sparse 32×32 → 128×128
        dense = sk_resize(
            sparse_frame,
            (128, 128),
            order=3,
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)

        # Smooth (simulate CNN learned smoothing)
        dense = gaussian_filter(dense, sigma=1.5)
        return np.clip(dense, 0, 100).astype(np.float32)

    def _mock_predict_risk(self, pressure_history: List[np.ndarray]) -> float:
        """
        Mock risk prediction based on heuristic pressure analysis.
        Uses zone pressures, temporal accumulation, and peak values.
        """
        if not pressure_history:
            return 0.0

        # Use most recent frame for zone analysis
        latest = pressure_history[0]

        # Compute mean pressure over high-risk zones
        zone_scores = []
        for zone_name, (r0, r1, c0, c1) in _RISK_ZONES.items():
            region = latest[r0:r1, c0:c1]
            zone_scores.append(float(region.mean()) / 100.0)

        base_score = max(zone_scores) if zone_scores else 0.0

        # Temporal accumulation: risk increases with sustained pressure
        if len(pressure_history) > 1:
            temporal_max = np.stack(pressure_history, axis=0).max(axis=0)
            temporal_score = float(temporal_max.mean()) / 100.0
            base_score = 0.6 * base_score + 0.4 * temporal_score

        # Add small random variation for realism
        noise = np.random.normal(0, 0.02)
        return float(np.clip(base_score + noise, 0.0, 1.0))

    @property
    def latency_info(self) -> dict:
        return {
            "reconstruction_ms": round(self._recon_latency_ms, 2),
            "risk_prediction_ms": round(self._risk_latency_ms, 2),
            "total_ms": round(self._recon_latency_ms + self._risk_latency_ms, 2),
            "mode": "mock" if self._use_mock else "onnx",
        }


# High-risk anatomical zones used in mock inference
_RISK_ZONES = {
    "sacrum": (70, 90, 50, 78),
    "occiput": (10, 25, 50, 78),
    "left_heel": (95, 115, 20, 38),
    "right_heel": (95, 115, 90, 108),
}
