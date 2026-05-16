"""
PRESSWISE Patient Manager
==========================
Manages patient state, pressure history, posture simulation,
and sensor frame generation for the prototype.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & Constants
# ---------------------------------------------------------------------------
class PostureState(str, Enum):
    SUPINE = "supine"
    LATERAL_LEFT = "lateral_left"
    LATERAL_RIGHT = "lateral_right"
    SEMI_RECUMBENT = "semi_recumbent"
    PRONE = "prone"


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


POSTURE_SEQUENCE = [
    PostureState.SUPINE,
    PostureState.LATERAL_LEFT,
    PostureState.SUPINE,
    PostureState.LATERAL_RIGHT,
    PostureState.SEMI_RECUMBENT,
]

# Anatomical zone bounding boxes in 128×128 dense map coordinates (row_min, row_max, col_min, col_max)
ANATOMICAL_ZONES: Dict[str, tuple] = {
    "sacrum": (70, 90, 50, 78),
    "occiput": (10, 25, 50, 78),
    "left_heel": (95, 115, 20, 38),
    "right_heel": (95, 115, 90, 108),
    "left_trochanter": (70, 90, 25, 45),
    "right_trochanter": (70, 90, 83, 103),
    "left_shoulder": (28, 48, 28, 48),
    "right_shoulder": (28, 48, 80, 100),
}

MAX_HISTORY_FRAMES = 120  # 60 seconds at 2 Hz


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------
@dataclass
class ZonePressure:
    zone_name: str
    mean_pressure: float
    max_pressure: float
    duration_minutes: float
    at_risk: bool


@dataclass
class Patient:
    patient_id: str
    name: str
    age: int
    weight_kg: float
    braden_score: int            # Braden Scale 6–23; lower = higher risk
    diagnosis: str
    ward: str
    bed_number: str
    posture: PostureState = PostureState.SUPINE
    risk_score: float = 0.0
    risk_level: RiskLevel = RiskLevel.LOW
    last_repositioned: float = field(default_factory=time.time)
    posture_duration_minutes: float = 0.0
    pressure_history: deque = field(
        default_factory=lambda: deque(maxlen=MAX_HISTORY_FRAMES)
    )
    zone_pressures: Dict[str, ZonePressure] = field(default_factory=dict)
    posture_index: int = 0
    posture_change_time: float = field(default_factory=time.time)
    _noise_seed: int = field(default_factory=lambda: random.randint(0, 9999))

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "name": self.name,
            "age": self.age,
            "weight_kg": self.weight_kg,
            "braden_score": self.braden_score,
            "diagnosis": self.diagnosis,
            "ward": self.ward,
            "bed_number": self.bed_number,
            "posture": self.posture.value,
            "risk_score": round(self.risk_score, 3),
            "risk_level": self.risk_level.value,
            "posture_duration_minutes": round(self.posture_duration_minutes, 1),
            "last_repositioned": self.last_repositioned,
            "zone_pressures": {
                k: {
                    "mean_pressure": round(v.mean_pressure, 1),
                    "max_pressure": round(v.max_pressure, 1),
                    "duration_minutes": round(v.duration_minutes, 1),
                    "at_risk": v.at_risk,
                }
                for k, v in self.zone_pressures.items()
            },
        }


# ---------------------------------------------------------------------------
# Pressure Map Templates
# ---------------------------------------------------------------------------

def _gaussian_blob(
    grid: np.ndarray, cy: int, cx: int, sigma_y: int, sigma_x: int, amplitude: float
) -> np.ndarray:
    """Add a 2D Gaussian pressure blob to grid."""
    rows, cols = grid.shape
    y = np.arange(rows)[:, None]
    x = np.arange(cols)[None, :]
    blob = amplitude * np.exp(
        -(((y - cy) ** 2) / (2 * sigma_y**2) + ((x - cx) ** 2) / (2 * sigma_x**2))
    )
    return grid + blob


def generate_pressure_template(
    posture: PostureState,
    weight_kg: float = 70.0,
    rows: int = 128,
    cols: int = 128,
) -> np.ndarray:
    """
    Generate a realistic anatomical pressure distribution template
    for a given posture. Values are in [0, 100] arbitrary pressure units.

    Args:
        posture: Patient posture state.
        weight_kg: Patient body weight (modulates peak pressures).
        rows: Dense map height.
        cols: Dense map width.

    Returns:
        Pressure map as float32 array shaped (rows, cols).
    """
    weight_factor = 0.7 + (weight_kg / 70.0) * 0.3
    grid = np.zeros((rows, cols), dtype=np.float32)

    cy, cx = rows // 2, cols // 2  # center

    if posture == PostureState.SUPINE:
        # Head / occiput
        grid = _gaussian_blob(grid, 15, cx, 8, 10, 45 * weight_factor)
        # Shoulders
        grid = _gaussian_blob(grid, 35, cx - 22, 7, 9, 38 * weight_factor)
        grid = _gaussian_blob(grid, 35, cx + 22, 7, 9, 38 * weight_factor)
        # Thoracic spine
        grid = _gaussian_blob(grid, 50, cx, 6, 5, 25 * weight_factor)
        # Sacrum (highest risk area in supine)
        grid = _gaussian_blob(grid, 80, cx, 10, 12, 72 * weight_factor)
        # Heels
        grid = _gaussian_blob(grid, 108, cx - 25, 6, 7, 55 * weight_factor)
        grid = _gaussian_blob(grid, 108, cx + 25, 6, 7, 55 * weight_factor)

    elif posture == PostureState.LATERAL_LEFT:
        # Left side down
        # Head left side
        grid = _gaussian_blob(grid, 15, cx - 20, 7, 7, 42 * weight_factor)
        # Left shoulder (high risk)
        grid = _gaussian_blob(grid, 35, cx - 30, 8, 8, 65 * weight_factor)
        # Left trochanter (highest risk lateral)
        grid = _gaussian_blob(grid, 80, cx - 28, 10, 10, 78 * weight_factor)
        # Left knee/fibula
        grid = _gaussian_blob(grid, 95, cx - 20, 6, 6, 48 * weight_factor)
        # Left malleolus
        grid = _gaussian_blob(grid, 110, cx - 18, 5, 5, 52 * weight_factor)

    elif posture == PostureState.LATERAL_RIGHT:
        # Right side down — mirror of lateral_left
        grid = _gaussian_blob(grid, 15, cx + 20, 7, 7, 42 * weight_factor)
        grid = _gaussian_blob(grid, 35, cx + 30, 8, 8, 65 * weight_factor)
        grid = _gaussian_blob(grid, 80, cx + 28, 10, 10, 78 * weight_factor)
        grid = _gaussian_blob(grid, 95, cx + 20, 6, 6, 48 * weight_factor)
        grid = _gaussian_blob(grid, 110, cx + 18, 5, 5, 52 * weight_factor)

    elif posture == PostureState.SEMI_RECUMBENT:
        # Head of bed elevated ~30–45°
        # Sacrum/coccyx (shear force)
        grid = _gaussian_blob(grid, 75, cx, 10, 13, 68 * weight_factor)
        # Thoracic spine
        grid = _gaussian_blob(grid, 50, cx, 8, 6, 35 * weight_factor)
        # Heels
        grid = _gaussian_blob(grid, 108, cx - 20, 7, 7, 60 * weight_factor)
        grid = _gaussian_blob(grid, 108, cx + 20, 7, 7, 60 * weight_factor)
        # Shoulders
        grid = _gaussian_blob(grid, 35, cx - 18, 6, 8, 30 * weight_factor)
        grid = _gaussian_blob(grid, 35, cx + 18, 6, 8, 30 * weight_factor)

    elif posture == PostureState.PRONE:
        # Face
        grid = _gaussian_blob(grid, 12, cx, 6, 8, 35 * weight_factor)
        # Sternum / chest
        grid = _gaussian_blob(grid, 40, cx, 10, 12, 55 * weight_factor)
        # Iliac crests
        grid = _gaussian_blob(grid, 75, cx - 18, 8, 7, 60 * weight_factor)
        grid = _gaussian_blob(grid, 75, cx + 18, 8, 7, 60 * weight_factor)
        # Toes
        grid = _gaussian_blob(grid, 115, cx - 15, 5, 5, 30 * weight_factor)
        grid = _gaussian_blob(grid, 115, cx + 15, 5, 5, 30 * weight_factor)

    return np.clip(grid, 0, 100).astype(np.float32)


def add_noise_and_artifacts(
    template: np.ndarray,
    noise_std: float = 2.5,
    motion_probability: float = 0.05,
    drift: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Inject realistic noise, motion artifacts, and temporal drift.

    Args:
        template: Base pressure template.
        noise_std: Gaussian noise standard deviation.
        motion_probability: Probability of motion artifact this frame.
        drift: Slow temporal drift offset.
        rng: Random number generator for reproducibility.

    Returns:
        Noisy pressure map.
    """
    if rng is None:
        rng = np.random.default_rng()

    noisy = template + rng.normal(0, noise_std, template.shape).astype(np.float32)
    noisy += drift

    # Random motion artifact: brief spike in random region
    if rng.random() < motion_probability:
        r = rng.integers(10, template.shape[0] - 10)
        c = rng.integers(10, template.shape[1] - 10)
        noisy[r - 5 : r + 5, c - 5 : c + 5] += rng.uniform(10, 25)

    return np.clip(noisy, 0, 100).astype(np.float32)


def downsample_to_sparse(
    dense_map: np.ndarray, sparse_rows: int = 32, sparse_cols: int = 32
) -> np.ndarray:
    """
    Simulate sparse textile sensor acquisition by downsampling the dense map
    and then zeroing out ~40% of readings (missing sensors).

    Args:
        dense_map: Full-resolution pressure map (128×128).
        sparse_rows: Sparse sensor grid rows.
        sparse_cols: Sparse sensor grid cols.

    Returns:
        Sparse sensor array (sparse_rows × sparse_cols) with missing readings.
    """
    # Simple area-average downsampling
    from skimage.transform import resize as sk_resize  # type: ignore[import]
    sparse = sk_resize(
        dense_map,
        (sparse_rows, sparse_cols),
        order=1,
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32)

    # Simulate ~40% missing/faulty sensors
    rng = np.random.default_rng()
    mask = rng.random((sparse_rows, sparse_cols)) > 0.4
    sparse = sparse * mask

    return sparse


# ---------------------------------------------------------------------------
# Patient Manager
# ---------------------------------------------------------------------------
class PatientManager:
    """
    Manages all patient states, simulates sensor acquisition,
    and provides pressure history for inference.
    """

    DEMO_PATIENTS = [
        {
            "patient_id": "P001",
            "name": "Eleanor Voss",
            "age": 78,
            "weight_kg": 62.0,
            "braden_score": 11,
            "diagnosis": "Hip fracture post-op",
            "ward": "Orthopaedics",
            "bed_number": "4B",
        },
        {
            "patient_id": "P002",
            "name": "Robert Tanaka",
            "age": 84,
            "weight_kg": 75.0,
            "braden_score": 9,
            "diagnosis": "Stroke, left hemiplegia",
            "ward": "Neurology",
            "bed_number": "7A",
        },
        {
            "patient_id": "P003",
            "name": "Miriam Osei",
            "age": 71,
            "weight_kg": 58.0,
            "braden_score": 14,
            "diagnosis": "COPD exacerbation",
            "ward": "Respiratory",
            "bed_number": "2C",
        },
        {
            "patient_id": "P004",
            "name": "James Fitzpatrick",
            "age": 69,
            "weight_kg": 88.0,
            "braden_score": 13,
            "diagnosis": "Diabetes mellitus, wound care",
            "ward": "General Medicine",
            "bed_number": "9D",
        },
    ]

    def __init__(self) -> None:
        self._patients: Dict[str, Patient] = {}
        self._rngs: Dict[str, np.random.Generator] = {}
        self._templates: Dict[str, np.ndarray] = {}  # cached templates
        logger.info("PatientManager initialized")

    async def initialize_demo_patients(self) -> None:
        """Populate demo patients with initial state."""
        postures = list(PostureState)
        for i, pdata in enumerate(self.DEMO_PATIENTS):
            patient = Patient(
                **pdata,
                posture=postures[i % len(postures)],
            )
            self._patients[patient.patient_id] = patient
            self._rngs[patient.patient_id] = np.random.default_rng(
                patient._noise_seed
            )
            logger.info("Initialized demo patient %s (%s)", patient.patient_id, patient.name)

    def get_active_patients(self) -> List[Patient]:
        return list(self._patients.values())

    def get_patient(self, patient_id: str) -> Optional[Patient]:
        return self._patients.get(patient_id)

    def get_sensor_frame(self, patient_id: str) -> np.ndarray:
        """
        Generate a simulated sparse sensor frame for a patient.
        Handles posture transitions and temporal drift.
        """
        patient = self._patients[patient_id]
        rng = self._rngs[patient_id]

        # --- Posture transitions ---
        elapsed_since_change = time.time() - patient.posture_change_time
        from config import get_settings
        settings = get_settings()
        if elapsed_since_change > settings.DEMO_POSTURE_TRANSITION_INTERVAL_S:
            patient.posture_index = (patient.posture_index + 1) % len(POSTURE_SEQUENCE)
            patient.posture = POSTURE_SEQUENCE[patient.posture_index]
            patient.posture_change_time = time.time()
            patient.last_repositioned = time.time()
            logger.debug("Patient %s transitioned to %s", patient_id, patient.posture)

        # Update posture duration
        patient.posture_duration_minutes = elapsed_since_change / 60.0

        # --- Generate dense template ---
        template_key = f"{patient_id}_{patient.posture.value}"
        if template_key not in self._templates:
            self._templates[template_key] = generate_pressure_template(
                patient.posture, patient.weight_kg
            )
        template = self._templates[template_key]

        # --- Temporal drift (pressure builds over time in posture) ---
        drift_factor = min(elapsed_since_change / 3600.0, 1.0)  # max drift over 1hr
        drift = drift_factor * 8.0

        # --- Add noise and artifacts ---
        dense = add_noise_and_artifacts(
            template,
            noise_std=2.5,
            motion_probability=0.03,
            drift=drift,
            rng=rng,
        )

        # --- Downsample to sparse ---
        sparse = downsample_to_sparse(dense, sparse_rows=32, sparse_cols=32)
        return sparse

    def update_pressure(self, patient_id: str, dense_map: np.ndarray) -> None:
        """Store reconstructed dense map in patient history."""
        patient = self._patients[patient_id]
        patient.pressure_history.appendleft(dense_map.copy())

        # Update zone pressures
        self._compute_zone_pressures(patient, dense_map)

    def update_risk(self, patient_id: str, risk_score: float) -> None:
        """Update patient risk score and risk level."""
        patient = self._patients[patient_id]
        patient.risk_score = float(np.clip(risk_score, 0.0, 1.0))
        from config import get_settings
        s = get_settings()
        if patient.risk_score < 0.30:
            patient.risk_level = RiskLevel.LOW
        elif patient.risk_score < s.RISK_SCORE_HIGH:
            patient.risk_level = RiskLevel.MODERATE
        elif patient.risk_score < s.RISK_SCORE_CRITICAL:
            patient.risk_level = RiskLevel.HIGH
        else:
            patient.risk_level = RiskLevel.CRITICAL

    def get_pressure_history(
        self, patient_id: str, n_frames: int = 12
    ) -> List[np.ndarray]:
        """Return the N most recent pressure frames (newest first)."""
        patient = self._patients[patient_id]
        history = list(patient.pressure_history)
        return history[:n_frames]

    def get_latest_heatmap(self, patient_id: str) -> Optional[np.ndarray]:
        """Return the most recent dense pressure map."""
        history = self.get_pressure_history(patient_id, n_frames=1)
        return history[0] if history else None

    def _compute_zone_pressures(
        self, patient: Patient, dense_map: np.ndarray
    ) -> None:
        """Compute per-anatomical-zone pressure statistics."""
        from config import get_settings
        s = get_settings()
        thresholds = {
            "sacrum": s.ALERT_THRESHOLD_SACRUM,
            "occiput": s.ALERT_THRESHOLD_OCCIPUT,
            "left_heel": s.ALERT_THRESHOLD_HEELS,
            "right_heel": s.ALERT_THRESHOLD_HEELS,
            "left_trochanter": s.ALERT_THRESHOLD_TROCHANTERS,
            "right_trochanter": s.ALERT_THRESHOLD_TROCHANTERS,
            "left_shoulder": s.ALERT_THRESHOLD_SHOULDERS,
            "right_shoulder": s.ALERT_THRESHOLD_SHOULDERS,
        }

        for zone_name, (r0, r1, c0, c1) in ANATOMICAL_ZONES.items():
            region = dense_map[r0:r1, c0:c1]
            mean_p = float(region.mean())
            max_p = float(region.max())
            threshold = thresholds.get(zone_name, 60.0)
            patient.zone_pressures[zone_name] = ZonePressure(
                zone_name=zone_name,
                mean_pressure=mean_p,
                max_pressure=max_p,
                duration_minutes=patient.posture_duration_minutes,
                at_risk=mean_p > threshold,
            )
