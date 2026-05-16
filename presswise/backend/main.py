"""
PRESSWISE Backend — FastAPI Application Entry Point
===================================================
Provides REST API, WebSocket streaming, and inference orchestration
for the PRESSWISE pressure injury prevention platform.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from api.routes import alerts, patients, stream, system
from config import get_settings
from core.alert_engine import AlertEngine
from core.inference import InferenceOrchestrator
from core.patient_manager import PatientManager

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("presswise")

settings = get_settings()


# ---------------------------------------------------------------------------
# Application Lifecycle
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize services on startup, clean up on shutdown."""
    logger.info("🚀 PRESSWISE backend starting up...")

    # Initialize core services
    patient_manager = PatientManager()
    await patient_manager.initialize_demo_patients()

    inference = InferenceOrchestrator(settings=settings)
    await inference.load_models()

    alert_engine = AlertEngine(patient_manager=patient_manager)

    # Store in app state for dependency injection
    app.state.patient_manager = patient_manager
    app.state.inference = inference
    app.state.alert_engine = alert_engine

    # Start background tasks
    stream_task = asyncio.create_task(
        _run_sensor_stream(patient_manager, inference, alert_engine),
        name="sensor_stream",
    )

    logger.info("✅ PRESSWISE backend ready")
    yield

    # Cleanup
    stream_task.cancel()
    try:
        await stream_task
    except asyncio.CancelledError:
        pass
    logger.info("PRESSWISE backend shutdown complete")


async def _run_sensor_stream(
    patient_manager: PatientManager,
    inference: InferenceOrchestrator,
    alert_engine: AlertEngine,
) -> None:
    """Background loop: simulate sensor data → inference → alerts."""
    logger.info("Sensor stream background task started")
    frame_interval = 1.0 / settings.SENSOR_SAMPLE_RATE_HZ

    while True:
        t0 = time.monotonic()
        try:
            for patient in patient_manager.get_active_patients():
                # 1. Acquire sparse sensor frame
                sparse_frame = patient_manager.get_sensor_frame(patient.patient_id)

                # 2. Reconstruct dense pressure map
                dense_map = await inference.reconstruct(sparse_frame)

                # 3. Update patient pressure history
                patient_manager.update_pressure(patient.patient_id, dense_map)

                # 4. Predict risk score
                history = patient_manager.get_pressure_history(
                    patient.patient_id, n_frames=settings.RISK_SEQUENCE_LENGTH
                )
                if len(history) >= settings.RISK_SEQUENCE_LENGTH:
                    risk_score = await inference.predict_risk(history)
                    patient_manager.update_risk(patient.patient_id, risk_score)

                    # 5. Evaluate alerts
                    await alert_engine.evaluate(patient.patient_id, dense_map, risk_score)

        except Exception as exc:  # noqa: BLE001
            logger.exception("Error in sensor stream loop: %s", exc)

        elapsed = time.monotonic() - t0
        sleep_time = max(0, frame_interval - elapsed)
        await asyncio.sleep(sleep_time)


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="PRESSWISE API",
    description=(
        "Predictive Smart Textile Platform for Pressure Injury Prevention. "
        "Provides real-time pressure mapping, AI risk scoring, and clinical alerts."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global Exception Handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "type": type(exc).__name__},
    )


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
API_PREFIX = "/api/v1"
app.include_router(patients.router, prefix=API_PREFIX, tags=["Patients"])
app.include_router(alerts.router, prefix=API_PREFIX, tags=["Alerts"])
app.include_router(system.router, prefix=API_PREFIX, tags=["System"])
app.include_router(stream.router, tags=["WebSocket Stream"])


# ---------------------------------------------------------------------------
# Health Probe
# ---------------------------------------------------------------------------
@app.get("/health", include_in_schema=False)
async def health_check() -> dict:
    return {"status": "ok", "service": "presswise-backend"}


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
    )
