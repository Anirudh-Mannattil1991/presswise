"""PRESSWISE API — System Health Routes"""

import time
import psutil
from fastapi import APIRouter, Request

router = APIRouter(prefix="/system")

_start_time = time.time()


@router.get("/health")
async def system_health(request: Request) -> dict:
    """Return system health indicators."""
    inference = request.app.state.inference
    patient_manager = request.app.state.patient_manager
    alert_engine = request.app.state.alert_engine

    uptime_s = time.time() - _start_time
    active_patients = len(patient_manager.get_active_patients())
    active_alerts = len(alert_engine.get_active_alerts())

    try:
        cpu_pct = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory()
        mem_pct = mem.percent
    except Exception:
        cpu_pct = 0.0
        mem_pct = 0.0

    return {
        "status": "ok",
        "uptime_seconds": round(uptime_s, 1),
        "inference": inference.latency_info,
        "active_patients": active_patients,
        "active_alerts": active_alerts,
        "cpu_percent": cpu_pct,
        "memory_percent": mem_pct,
        "version": "0.1.0",
        "timestamp": time.time(),
    }


@router.get("/metrics")
async def system_metrics(request: Request) -> dict:
    """Return inference performance metrics."""
    inference = request.app.state.inference
    return {
        "inference_latency": inference.latency_info,
        "timestamp": time.time(),
    }
