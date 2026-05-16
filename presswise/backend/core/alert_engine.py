"""
PRESSWISE Alert Engine
========================
Evaluates pressure and risk conditions to generate clinical alerts
with repositioning recommendations.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    HIGH = "high"
    CRITICAL = "critical"


class AlertType(str, Enum):
    PRESSURE_ZONE = "pressure_zone"
    RISK_SCORE = "risk_score"
    REPOSITIONING_DUE = "repositioning_due"
    POSTURE_DRIFT = "posture_drift"
    SENSOR_FAULT = "sensor_fault"


REPOSITIONING_RECOMMENDATIONS = {
    "supine": [
        "Reposition to 30° left lateral tilt",
        "Consider heel elevation with foam wedge",
        "Check sacral protective dressing integrity",
    ],
    "lateral_left": [
        "Reposition to supine position",
        "Inspect left trochanter and shoulder skin",
        "Consider right lateral 30° tilt as next position",
    ],
    "lateral_right": [
        "Reposition to supine position",
        "Inspect right trochanter and shoulder skin",
        "Consider left lateral 30° tilt as next position",
    ],
    "semi_recumbent": [
        "Reduce head-of-bed elevation if clinically safe",
        "Inspect sacrum and heels immediately",
        "Apply heel protectors if not in place",
    ],
}


@dataclass
class Alert:
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    patient_id: str = ""
    alert_type: AlertType = AlertType.PRESSURE_ZONE
    severity: AlertSeverity = AlertSeverity.WARNING
    zone: Optional[str] = None
    message: str = ""
    recommendations: List[str] = field(default_factory=list)
    risk_score: Optional[float] = None
    pressure_value: Optional[float] = None
    acknowledged: bool = False
    created_at: float = field(default_factory=time.time)
    acknowledged_at: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id,
            "patient_id": self.patient_id,
            "alert_type": self.alert_type.value,
            "severity": self.severity.value,
            "zone": self.zone,
            "message": self.message,
            "recommendations": self.recommendations,
            "risk_score": self.risk_score,
            "pressure_value": self.pressure_value,
            "acknowledged": self.acknowledged,
            "created_at": self.created_at,
            "acknowledged_at": self.acknowledged_at,
        }


class AlertEngine:
    """
    Evaluates real-time pressure and risk data against clinical thresholds
    and generates prioritised alerts with repositioning recommendations.
    """

    # Cooldown: don't re-alert same zone within N seconds
    ZONE_ALERT_COOLDOWN_S: float = 300.0
    RISK_ALERT_COOLDOWN_S: float = 180.0
    REPOSITION_REMINDER_S: float = 7200.0  # 2 hours

    def __init__(self, patient_manager) -> None:
        self._patient_manager = patient_manager
        self._alerts: Dict[str, Alert] = {}              # alert_id → Alert
        self._last_zone_alert: Dict[str, float] = {}     # f"{patient_id}:{zone}" → timestamp
        self._last_risk_alert: Dict[str, float] = {}     # patient_id → timestamp
        logger.info("AlertEngine initialized")

    async def evaluate(
        self, patient_id: str, dense_map: np.ndarray, risk_score: float
    ) -> List[Alert]:
        """
        Evaluate pressure and risk conditions for a patient.

        Args:
            patient_id: Patient identifier.
            dense_map: Reconstructed dense pressure map.
            risk_score: Predicted risk score [0, 1].

        Returns:
            List of newly generated alerts.
        """
        from config import get_settings
        s = get_settings()
        patient = self._patient_manager.get_patient(patient_id)
        if patient is None:
            return []

        new_alerts: List[Alert] = []
        now = time.time()

        # --- Zone pressure alerts ---
        zone_thresholds = {
            "sacrum": s.ALERT_THRESHOLD_SACRUM,
            "occiput": s.ALERT_THRESHOLD_OCCIPUT,
            "left_heel": s.ALERT_THRESHOLD_HEELS,
            "right_heel": s.ALERT_THRESHOLD_HEELS,
            "left_trochanter": s.ALERT_THRESHOLD_TROCHANTERS,
            "right_trochanter": s.ALERT_THRESHOLD_TROCHANTERS,
            "left_shoulder": s.ALERT_THRESHOLD_SHOULDERS,
            "right_shoulder": s.ALERT_THRESHOLD_SHOULDERS,
        }
        from core.patient_manager import ANATOMICAL_ZONES
        for zone_name, (r0, r1, c0, c1) in ANATOMICAL_ZONES.items():
            threshold = zone_thresholds.get(zone_name, 65.0)
            region = dense_map[r0:r1, c0:c1]
            mean_p = float(region.mean())

            if mean_p > threshold:
                cooldown_key = f"{patient_id}:{zone_name}"
                last_alert_time = self._last_zone_alert.get(cooldown_key, 0.0)
                if now - last_alert_time > self.ZONE_ALERT_COOLDOWN_S:
                    severity = (
                        AlertSeverity.CRITICAL if mean_p > threshold * 1.25
                        else AlertSeverity.HIGH if mean_p > threshold * 1.10
                        else AlertSeverity.WARNING
                    )
                    alert = Alert(
                        patient_id=patient_id,
                        alert_type=AlertType.PRESSURE_ZONE,
                        severity=severity,
                        zone=zone_name,
                        message=(
                            f"Elevated pressure at {zone_name.replace('_', ' ').title()} "
                            f"({mean_p:.1f} units, threshold {threshold:.0f})"
                        ),
                        recommendations=REPOSITIONING_RECOMMENDATIONS.get(
                            patient.posture.value, []
                        ),
                        pressure_value=mean_p,
                        risk_score=risk_score,
                    )
                    self._alerts[alert.alert_id] = alert
                    self._last_zone_alert[cooldown_key] = now
                    new_alerts.append(alert)
                    logger.info("Zone alert: %s / %s (%.1f)", patient_id, zone_name, mean_p)

        # --- Risk score alerts ---
        if risk_score >= s.RISK_SCORE_HIGH:
            last_risk_time = self._last_risk_alert.get(patient_id, 0.0)
            if now - last_risk_time > self.RISK_ALERT_COOLDOWN_S:
                severity = (
                    AlertSeverity.CRITICAL if risk_score >= s.RISK_SCORE_CRITICAL
                    else AlertSeverity.HIGH
                )
                alert = Alert(
                    patient_id=patient_id,
                    alert_type=AlertType.RISK_SCORE,
                    severity=severity,
                    message=(
                        f"AI risk score elevated: {risk_score:.2f} "
                        f"({'CRITICAL' if severity == AlertSeverity.CRITICAL else 'HIGH'} risk)"
                    ),
                    recommendations=[
                        "Initiate immediate skin assessment",
                        "Reposition patient within 15 minutes",
                        "Document repositioning and skin status",
                        "Consider pressure-redistributing mattress upgrade",
                    ],
                    risk_score=risk_score,
                )
                self._alerts[alert.alert_id] = alert
                self._last_risk_alert[patient_id] = now
                new_alerts.append(alert)
                logger.info("Risk alert: %s (score=%.3f)", patient_id, risk_score)

        # --- Repositioning reminder ---
        time_since_reposition = now - patient.last_repositioned
        if time_since_reposition > self.REPOSITION_REMINDER_S:
            reposition_key = f"{patient_id}:reposition"
            last_reminder = self._last_zone_alert.get(reposition_key, 0.0)
            if now - last_reminder > self.REPOSITION_REMINDER_S:
                alert = Alert(
                    patient_id=patient_id,
                    alert_type=AlertType.REPOSITIONING_DUE,
                    severity=AlertSeverity.WARNING,
                    message=(
                        f"Repositioning overdue: patient in {patient.posture.value.replace('_', ' ')} "
                        f"for {time_since_reposition / 60:.0f} minutes"
                    ),
                    recommendations=[
                        "Scheduled repositioning interval exceeded (2 hours)",
                        "Perform skin inspection before repositioning",
                        *REPOSITIONING_RECOMMENDATIONS.get(patient.posture.value, []),
                    ],
                )
                self._alerts[alert.alert_id] = alert
                self._last_zone_alert[reposition_key] = now
                new_alerts.append(alert)

        return new_alerts

    def get_active_alerts(self, patient_id: Optional[str] = None) -> List[Alert]:
        """Return unacknowledged alerts, optionally filtered by patient."""
        alerts = [a for a in self._alerts.values() if not a.acknowledged]
        if patient_id:
            alerts = [a for a in alerts if a.patient_id == patient_id]
        return sorted(alerts, key=lambda a: a.created_at, reverse=True)

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert by ID. Returns True if found."""
        alert = self._alerts.get(alert_id)
        if alert is None:
            return False
        alert.acknowledged = True
        alert.acknowledged_at = time.time()
        logger.info("Alert %s acknowledged", alert_id)
        return True

    def get_all_alerts(self, limit: int = 50) -> List[Alert]:
        """Return all alerts (including acknowledged), newest first."""
        all_alerts = sorted(
            self._alerts.values(), key=lambda a: a.created_at, reverse=True
        )
        return all_alerts[:limit]
