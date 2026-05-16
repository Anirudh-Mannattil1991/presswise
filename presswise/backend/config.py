"""
PRESSWISE Backend Configuration
================================
All settings are loaded from environment variables with sensible defaults.
Copy .env.example to .env and adjust as needed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # -----------------------------------------------------------------------
    # Server
    # -----------------------------------------------------------------------
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    SECRET_KEY: str = "changeme-presswise-secret-key"

    # -----------------------------------------------------------------------
    # CORS
    # -----------------------------------------------------------------------
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    # -----------------------------------------------------------------------
    # Sensor / Streaming
    # -----------------------------------------------------------------------
    SENSOR_SAMPLE_RATE_HZ: float = 2.0          # frames per second
    SENSOR_ROWS: int = 32
    SENSOR_COLS: int = 32
    DENSE_ROWS: int = 128
    DENSE_COLS: int = 128
    RISK_SEQUENCE_LENGTH: int = 12              # frames fed to CNN-LSTM

    # -----------------------------------------------------------------------
    # Model Paths
    # -----------------------------------------------------------------------
    RECONSTRUCTION_MODEL_PATH: Path = BASE_DIR / "../edge/models/reconstruction.onnx"
    RISK_MODEL_PATH: Path = BASE_DIR / "../edge/models/risk_predictor.onnx"
    USE_MOCK_INFERENCE: bool = True             # Use synthetic inference if no models

    # -----------------------------------------------------------------------
    # Alert Thresholds (pressure in mmHg-equivalent units, 0-100 scale)
    # -----------------------------------------------------------------------
    ALERT_THRESHOLD_SACRUM: float = 65.0
    ALERT_THRESHOLD_HEELS: float = 58.0
    ALERT_THRESHOLD_OCCIPUT: float = 52.0
    ALERT_THRESHOLD_TROCHANTERS: float = 70.0
    ALERT_THRESHOLD_SHOULDERS: float = 60.0
    RISK_SCORE_HIGH: float = 0.60
    RISK_SCORE_CRITICAL: float = 0.85

    # -----------------------------------------------------------------------
    # Database (SQLite for prototype)
    # -----------------------------------------------------------------------
    DATABASE_URL: str = "sqlite+aiosqlite:///./presswise.db"

    # -----------------------------------------------------------------------
    # Demo / Simulation
    # -----------------------------------------------------------------------
    DEMO_MODE: bool = True
    DEMO_PATIENT_COUNT: int = 4
    DEMO_POSTURE_TRANSITION_INTERVAL_S: float = 120.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
