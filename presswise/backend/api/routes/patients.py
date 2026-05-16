"""
PRESSWISE API — Patient Routes
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
import numpy as np

from api.schemas.patient import PatientResponse, PatientListResponse, HeatmapResponse

router = APIRouter(prefix="/patients")


def _get_patient_manager(request: Request):
    return request.app.state.patient_manager


def _get_alert_engine(request: Request):
    return request.app.state.alert_engine


@router.get("", response_model=PatientListResponse)
async def list_patients(
    patient_manager=Depends(_get_patient_manager),
) -> PatientListResponse:
    """List all monitored patients with current risk scores."""
    patients = patient_manager.get_active_patients()
    return PatientListResponse(
        patients=[PatientResponse(**p.to_dict()) for p in patients],
        count=len(patients),
    )


@router.get("/{patient_id}", response_model=PatientResponse)
async def get_patient(
    patient_id: str,
    patient_manager=Depends(_get_patient_manager),
) -> PatientResponse:
    """Retrieve a specific patient with full details and risk score."""
    patient = patient_manager.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")
    return PatientResponse(**patient.to_dict())


@router.get("/{patient_id}/heatmap", response_model=HeatmapResponse)
async def get_heatmap(
    patient_id: str,
    patient_manager=Depends(_get_patient_manager),
) -> HeatmapResponse:
    """Return the latest reconstructed pressure heatmap as a flat list."""
    patient = patient_manager.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")

    heatmap = patient_manager.get_latest_heatmap(patient_id)
    if heatmap is None:
        raise HTTPException(status_code=503, detail="No heatmap data available yet")

    return HeatmapResponse(
        patient_id=patient_id,
        rows=heatmap.shape[0],
        cols=heatmap.shape[1],
        data=heatmap.flatten().tolist(),
        min_value=float(heatmap.min()),
        max_value=float(heatmap.max()),
        mean_value=float(heatmap.mean()),
    )


@router.get("/{patient_id}/history")
async def get_pressure_history(
    patient_id: str,
    n_frames: int = 30,
    patient_manager=Depends(_get_patient_manager),
) -> dict:
    """Return the N most recent pressure frames as a time-series of mean pressures."""
    patient = patient_manager.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")

    history = patient_manager.get_pressure_history(patient_id, n_frames=n_frames)
    if not history:
        return {"patient_id": patient_id, "frames": [], "zone_timeseries": {}}

    # Aggregate per-frame statistics
    frames = []
    for i, frame in enumerate(reversed(history)):  # oldest first
        frames.append({
            "frame_index": i,
            "mean_pressure": float(frame.mean()),
            "max_pressure": float(frame.max()),
            "p95_pressure": float(np.percentile(frame, 95)),
        })

    return {
        "patient_id": patient_id,
        "frames": frames,
        "n_returned": len(frames),
    }


@router.get("/{patient_id}/alerts")
async def get_patient_alerts(
    patient_id: str,
    patient_manager=Depends(_get_patient_manager),
    alert_engine=Depends(_get_alert_engine),
) -> dict:
    """Return active alerts for a specific patient."""
    patient = patient_manager.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")

    alerts = alert_engine.get_active_alerts(patient_id=patient_id)
    return {
        "patient_id": patient_id,
        "alerts": [a.to_dict() for a in alerts],
        "count": len(alerts),
    }
