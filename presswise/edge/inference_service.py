"""
PRESSWISE — Edge Inference Service
=====================================
Simulates Raspberry Pi 4 edge node deployment.
Provides low-latency ONNX inference, local SQLite caching,
and WebSocket communication with the central backend.

Architecture:
    Textile Sensor (BLE/UART) → Sparse Buffer → ONNX Reconstruct
    → ONNX Risk Predict → SQLite Cache → WebSocket → Backend

Target hardware: Raspberry Pi 4 (4GB), ARM Cortex-A72 @ 1.8GHz
Expected latency: <50ms total (reconstruction + risk)

Usage:
    python inference_service.py \
        --reconstruction_model models/reconstruction.onnx \
        --risk_model models/risk_predictor.onnx \
        --patient_id P001 \
        --backend_url ws://localhost:8000/ws/edge/P001
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EDGE] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

SPARSE_ROWS, SPARSE_COLS = 32, 32
DENSE_ROWS, DENSE_COLS = 128, 128
RISK_SEQ_LENGTH = 12
CACHE_DB_PATH = Path("./edge_cache.db")


# ---------------------------------------------------------------------------
# ONNX Runtime Wrapper
# ---------------------------------------------------------------------------

class ONNXModel:
    """Lightweight ONNX model wrapper for edge inference."""

    def __init__(self, model_path: Path, providers: Optional[List[str]] = None) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import]
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 2
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=providers or ["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._available = True
            logger.info("ONNX model loaded: %s", model_path.name)
        except Exception as e:
            logger.warning("ONNX load failed (%s), using mock inference", e)
            self._available = False
            self._session = None
            self._input_name = None

    def run(self, x: np.ndarray) -> List[np.ndarray]:
        if not self._available or self._session is None:
            raise RuntimeError("ONNX session not available")
        return self._session.run(None, {self._input_name: x})

    @property
    def available(self) -> bool:
        return self._available


# ---------------------------------------------------------------------------
# Local SQLite Cache
# ---------------------------------------------------------------------------

class EdgeCache:
    """
    Local SQLite cache for pressure frames and risk scores.
    Enables offline operation and data buffering during connectivity loss.
    """

    def __init__(self, db_path: Path = CACHE_DB_PATH) -> None:
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._init_schema()
        logger.info("Edge cache initialized: %s", db_path)

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS pressure_frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                frame_data BLOB NOT NULL,
                risk_score REAL,
                synced INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_patient_ts
                ON pressure_frames (patient_id, timestamp);
        """)
        self._conn.commit()

    def store_frame(
        self,
        patient_id: str,
        dense_map: np.ndarray,
        risk_score: float,
        timestamp: Optional[float] = None,
    ) -> None:
        ts = timestamp or time.time()
        blob = dense_map.astype(np.float32).tobytes()
        self._conn.execute(
            "INSERT INTO pressure_frames (patient_id, timestamp, frame_data, risk_score) "
            "VALUES (?, ?, ?, ?)",
            (patient_id, ts, blob, risk_score),
        )
        self._conn.commit()

    def get_unsynced(self, patient_id: str, limit: int = 100) -> List[Dict]:
        rows = self._conn.execute(
            "SELECT id, timestamp, frame_data, risk_score FROM pressure_frames "
            "WHERE patient_id = ? AND synced = 0 ORDER BY timestamp ASC LIMIT ?",
            (patient_id, limit),
        ).fetchall()
        return [
            {
                "id": r[0],
                "timestamp": r[1],
                "dense_map": np.frombuffer(r[2], dtype=np.float32).reshape(DENSE_ROWS, DENSE_COLS),
                "risk_score": r[3],
            }
            for r in rows
        ]

    def mark_synced(self, frame_ids: List[int]) -> None:
        self._conn.executemany(
            "UPDATE pressure_frames SET synced = 1 WHERE id = ?",
            [(fid,) for fid in frame_ids],
        )
        self._conn.commit()

    def cleanup_old(self, max_age_hours: float = 24.0) -> int:
        cutoff = time.time() - max_age_hours * 3600
        cursor = self._conn.execute(
            "DELETE FROM pressure_frames WHERE timestamp < ? AND synced = 1",
            (cutoff,),
        )
        self._conn.commit()
        return cursor.rowcount


# ---------------------------------------------------------------------------
# Edge Inference Engine
# ---------------------------------------------------------------------------

class EdgeInferenceEngine:
    """
    Core edge inference pipeline.
    Handles sensor acquisition, reconstruction, risk prediction, and caching.
    """

    def __init__(
        self,
        recon_model: ONNXModel,
        risk_model: ONNXModel,
        cache: EdgeCache,
        patient_id: str,
    ) -> None:
        self._recon = recon_model
        self._risk = risk_model
        self._cache = cache
        self._patient_id = patient_id
        self._pressure_history: Deque[np.ndarray] = deque(maxlen=RISK_SEQ_LENGTH)
        self._latency_log: Deque[float] = deque(maxlen=100)

    def process_frame(self, sparse_frame: np.ndarray) -> Dict:
        """
        Full inference pipeline for a single sparse sensor frame.

        Args:
            sparse_frame: (32, 32) sparse sensor readings [0, 100]

        Returns:
            dict with dense_map, risk_score, latency_ms
        """
        t0 = time.perf_counter()

        # --- Stage 1: Sparse → Dense reconstruction ---
        t1 = time.perf_counter()
        dense_map = self._reconstruct(sparse_frame)
        recon_ms = (time.perf_counter() - t1) * 1000

        # --- Stage 2: Update history & predict risk ---
        self._pressure_history.appendleft(dense_map)
        t2 = time.perf_counter()
        risk_score = self._predict_risk()
        risk_ms = (time.perf_counter() - t2) * 1000

        # --- Stage 3: Cache locally ---
        self._cache.store_frame(self._patient_id, dense_map, risk_score)

        total_ms = (time.perf_counter() - t0) * 1000
        self._latency_log.append(total_ms)

        return {
            "patient_id": self._patient_id,
            "timestamp": time.time(),
            "dense_map": dense_map,
            "risk_score": float(risk_score),
            "latency": {
                "total_ms": round(total_ms, 2),
                "reconstruction_ms": round(recon_ms, 2),
                "risk_ms": round(risk_ms, 2),
            },
        }

    def _reconstruct(self, sparse_frame: np.ndarray) -> np.ndarray:
        """Sparse→Dense reconstruction via ONNX or mock fallback."""
        if self._recon.available:
            x = (sparse_frame / 100.0).astype(np.float32)[np.newaxis, np.newaxis]
            output = self._recon.run(x)
            return np.clip(output[0][0, 0] * 100.0, 0, 100).astype(np.float32)
        else:
            return self._mock_reconstruct(sparse_frame)

    def _predict_risk(self) -> float:
        """CNN-LSTM risk prediction via ONNX or mock fallback."""
        if len(self._pressure_history) < RISK_SEQ_LENGTH:
            return self._heuristic_risk()

        if self._risk.available:
            seq = np.stack(list(self._pressure_history), axis=0)  # (T, 128, 128)
            seq = (seq / 100.0).astype(np.float32)[np.newaxis]    # (1, T, 128, 128)
            output = self._risk.run(seq)
            return float(np.clip(output[0][0, 0], 0.0, 1.0))
        else:
            return self._heuristic_risk()

    def _mock_reconstruct(self, sparse_frame: np.ndarray) -> np.ndarray:
        """Bicubic upsampling mock reconstruction."""
        from scipy.ndimage import gaussian_filter, zoom  # type: ignore[import]
        scale = DENSE_ROWS / SPARSE_ROWS
        dense = zoom(sparse_frame, scale, order=3)
        dense = gaussian_filter(dense, sigma=1.5)
        return np.clip(dense, 0, 100).astype(np.float32)

    def _heuristic_risk(self) -> float:
        """Simple heuristic risk from recent pressure maps."""
        if not self._pressure_history:
            return 0.0
        latest = self._pressure_history[0]
        # High-risk anatomical zones (sacrum, heels)
        sacrum = latest[70:90, 50:78].mean() / 100.0
        heels = max(latest[95:115, 20:38].mean(), latest[95:115, 90:108].mean()) / 100.0
        return float(np.clip(0.6 * sacrum + 0.4 * heels, 0.0, 1.0))

    @property
    def mean_latency_ms(self) -> float:
        if not self._latency_log:
            return 0.0
        return float(np.mean(self._latency_log))

    @property
    def p95_latency_ms(self) -> float:
        if not self._latency_log:
            return 0.0
        return float(np.percentile(list(self._latency_log), 95))


# ---------------------------------------------------------------------------
# Mock Sensor Stream
# ---------------------------------------------------------------------------

def simulate_sparse_frame(t: float, patient_weight: float = 70.0) -> np.ndarray:
    """Generate a synthetic sparse sensor frame for edge testing."""
    rng = np.random.default_rng(int(t * 1000) % 100000)
    rows, cols = SPARSE_ROWS, SPARSE_COLS
    grid = np.zeros((rows, cols), dtype=np.float32)

    # Supine-like pressure distribution at sparse resolution
    cy, cx = rows * 0.62, cols * 0.5  # sacrum
    y = np.arange(rows)[:, None]
    x = np.arange(cols)[None, :]
    wf = 0.7 + (patient_weight / 70.0) * 0.3
    grid += wf * 55 * np.exp(-(((y - cy)**2)/32 + ((x - cx)**2)/38))

    # Head
    grid += wf * 35 * np.exp(-(((y - rows*0.12)**2)/16 + ((x - cx)**2)/25))

    # Heels
    grid += wf * 42 * np.exp(-(((y - rows*0.84)**2)/9 + ((x - cx*0.62)**2)/9))
    grid += wf * 42 * np.exp(-(((y - rows*0.84)**2)/9 + ((x - cx*1.38)**2)/9))

    grid += rng.normal(0, 2.5, (rows, cols)).astype(np.float32)

    # Missing sensors (40%)
    mask = (rng.random((rows, cols)) > 0.4).astype(np.float32)
    return np.clip(grid * mask, 0, 100).astype(np.float32)


# ---------------------------------------------------------------------------
# Async Edge Service
# ---------------------------------------------------------------------------

async def run_edge_service(
    recon_path: Path,
    risk_path: Path,
    patient_id: str,
    backend_url: Optional[str],
    sample_rate_hz: float = 2.0,
) -> None:
    """Main async edge service loop."""
    recon_model = ONNXModel(recon_path) if recon_path.exists() else ONNXModel(Path("/nonexistent"))
    risk_model = ONNXModel(risk_path) if risk_path.exists() else ONNXModel(Path("/nonexistent"))
    cache = EdgeCache()
    engine = EdgeInferenceEngine(recon_model, risk_model, cache, patient_id)

    logger.info("Edge service started | patient=%s | rate=%.1fHz", patient_id, sample_rate_hz)
    frame_interval = 1.0 / sample_rate_hz
    frame_count = 0

    while True:
        t0 = time.monotonic()
        t = time.time()

        # Acquire sparse frame (in production: read from UART/BLE)
        sparse_frame = simulate_sparse_frame(t)

        # Run inference pipeline
        result = engine.process_frame(sparse_frame)

        frame_count += 1
        if frame_count % 10 == 0:
            logger.info(
                "Frame %d | risk=%.3f | latency=%.1fms (p95=%.1fms) | cache_size=%d",
                frame_count,
                result["risk_score"],
                engine.mean_latency_ms,
                engine.p95_latency_ms,
                len(cache.get_unsynced(patient_id, limit=1000)),
            )

        # Sync to backend if connected
        if backend_url:
            try:
                await _sync_to_backend(backend_url, result)
            except Exception as e:
                logger.debug("Backend sync failed (buffering locally): %s", e)

        elapsed = time.monotonic() - t0
        await asyncio.sleep(max(0, frame_interval - elapsed))


async def _sync_to_backend(url: str, result: Dict) -> None:
    """Send inference result to central backend via HTTP POST."""
    import aiohttp  # type: ignore[import]
    payload = {
        "patient_id": result["patient_id"],
        "timestamp": result["timestamp"],
        "risk_score": result["risk_score"],
        "heatmap_mean": float(result["dense_map"].mean()),
        "latency": result["latency"],
    }
    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
            if resp.status != 200:
                logger.warning("Backend sync returned %d", resp.status)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PRESSWISE Edge Inference Service")
    parser.add_argument("--reconstruction_model", type=str, default="models/reconstruction.onnx")
    parser.add_argument("--risk_model", type=str, default="models/risk_predictor.onnx")
    parser.add_argument("--patient_id", type=str, default="P001")
    parser.add_argument("--backend_url", type=str, default=None)
    parser.add_argument("--sample_rate_hz", type=float, default=2.0)
    args = parser.parse_args()

    asyncio.run(
        run_edge_service(
            recon_path=Path(args.reconstruction_model),
            risk_path=Path(args.risk_model),
            patient_id=args.patient_id,
            backend_url=args.backend_url,
            sample_rate_hz=args.sample_rate_hz,
        )
    )
