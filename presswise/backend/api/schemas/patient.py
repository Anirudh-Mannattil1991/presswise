"""
PRESSWISE API Schemas — Patient
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ZonePressureSchema(BaseModel):
    mean_pressure: float
    max_pressure: float
    duration_minutes: float
    at_risk: bool


class PatientResponse(BaseModel):
    patient_id: str
    name: str
    age: int
    weight_kg: float
    braden_score: int
    diagnosis: str
    ward: str
    bed_number: str
    posture: str
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_level: str
    posture_duration_minutes: float
    last_repositioned: float
    zone_pressures: Dict[str, ZonePressureSchema] = {}


class PatientListResponse(BaseModel):
    patients: List[PatientResponse]
    count: int


class HeatmapResponse(BaseModel):
    patient_id: str
    rows: int
    cols: int
    data: List[float]
    min_value: float
    max_value: float
    mean_value: float
