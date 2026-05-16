"""
PRESSWISE WebSocket Stream
===========================
Provides real-time pressure and risk data streaming to the frontend dashboard.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Dict, Set

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Request

logger = logging.getLogger(__name__)
router = APIRouter()

# Connected WebSocket clients per patient
_connections: Dict[str, Set[WebSocket]] = {}


@router.websocket("/ws/stream/{patient_id}")
async def pressure_stream(websocket: WebSocket, patient_id: str) -> None:
    """
    WebSocket endpoint for real-time pressure and risk data.

    Streams JSON frames at ~2 Hz containing:
      - Heatmap data (128×128 flattened)
      - Risk score
      - Zone pressures
      - Active alerts
      - Posture state

    Args:
        patient_id: Patient identifier to stream data for.
    """
    app = websocket.app if hasattr(websocket, "app") else websocket.scope["app"]
    patient_manager = app.state.patient_manager
    alert_engine = app.state.alert_engine

    patient = patient_manager.get_patient(patient_id)
    if patient is None:
        await websocket.close(code=4004, reason=f"Patient {patient_id} not found")
        return

    await websocket.accept()
    logger.info("WebSocket connected: patient=%s", patient_id)

    # Register connection
    if patient_id not in _connections:
        _connections[patient_id] = set()
    _connections[patient_id].add(websocket)

    try:
        frame_interval = 0.5  # 2 Hz
        while True:
            t0 = time.monotonic()

            # Gather current patient state
            heatmap = patient_manager.get_latest_heatmap(patient_id)
            active_alerts = alert_engine.get_active_alerts(patient_id=patient_id)
            patient_data = patient.to_dict()

            frame = {
                "type": "pressure_frame",
                "timestamp": time.time(),
                "patient_id": patient_id,
                "patient": patient_data,
                "heatmap": {
                    "rows": 128,
                    "cols": 128,
                    "data": heatmap.flatten().tolist() if heatmap is not None else [],
                    "min_value": float(heatmap.min()) if heatmap is not None else 0.0,
                    "max_value": float(heatmap.max()) if heatmap is not None else 0.0,
                },
                "alerts": [a.to_dict() for a in active_alerts[:5]],  # top 5 alerts
                "alert_count": len(active_alerts),
            }

            await websocket.send_text(json.dumps(frame))

            # Wait for next frame
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0, frame_interval - elapsed))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: patient=%s", patient_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("WebSocket error: %s", exc)
    finally:
        _connections.get(patient_id, set()).discard(websocket)


@router.websocket("/ws/alerts")
async def alert_stream(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for global alert notifications.
    Streams new alerts across all patients at 1 Hz.
    """
    app = websocket.app if hasattr(websocket, "app") else websocket.scope["app"]
    alert_engine = app.state.alert_engine

    await websocket.accept()
    logger.info("Alert WebSocket connected")
    seen_alert_ids: Set[str] = set()

    try:
        while True:
            all_alerts = alert_engine.get_active_alerts()
            new_alerts = [a for a in all_alerts if a.alert_id not in seen_alert_ids]

            if new_alerts:
                for alert in new_alerts:
                    seen_alert_ids.add(alert.alert_id)

                payload = {
                    "type": "alert_notification",
                    "timestamp": time.time(),
                    "new_alerts": [a.to_dict() for a in new_alerts],
                    "total_active": len(all_alerts),
                }
                await websocket.send_text(json.dumps(payload))

            await asyncio.sleep(1.0)

    except WebSocketDisconnect:
        logger.info("Alert WebSocket disconnected")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Alert WebSocket error: %s", exc)
