"""
PRESSWISE — Unit Tests: Core Backend Services
"""

import sys
import asyncio
import time
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "backend"))

from core.patient_manager import (
    PatientManager,
    Patient,
    PostureState,
    RiskLevel,
    generate_pressure_template,
    add_noise_and_artifacts,
    downsample_to_sparse,
    ANATOMICAL_ZONES,
)
from core.alert_engine import AlertEngine, AlertSeverity, AlertType


# ---------------------------------------------------------------------------
# Pressure Map Generation Tests
# ---------------------------------------------------------------------------

class TestPressureTemplate:

    def test_supine_shape(self):
        m = generate_pressure_template(PostureState.SUPINE)
        assert m.shape == (128, 128)

    def test_all_postures_in_range(self):
        for posture in PostureState:
            m = generate_pressure_template(posture)
            assert m.min() >= 0.0, f"{posture}: negative values"
            assert m.max() <= 100.0, f"{posture}: values > 100"

    def test_dtype(self):
        m = generate_pressure_template(PostureState.SUPINE)
        assert m.dtype == np.float32

    def test_supine_has_sacrum_peak(self):
        m = generate_pressure_template(PostureState.SUPINE)
        r0, r1, c0, c1 = ANATOMICAL_ZONES["sacrum"]
        sacrum_mean = m[r0:r1, c0:c1].mean()
        assert sacrum_mean > 20.0, "Supine sacrum should have significant pressure"

    def test_lateral_left_has_trochanter_peak(self):
        m = generate_pressure_template(PostureState.LATERAL_LEFT)
        r0, r1, c0, c1 = ANATOMICAL_ZONES["left_trochanter"]
        trochanter_mean = m[r0:r1, c0:c1].mean()
        assert trochanter_mean > 10.0, "Lateral left should show trochanter pressure"


class TestNoiseAndArtifacts:

    def test_output_in_range(self):
        template = generate_pressure_template(PostureState.SUPINE)
        noisy = add_noise_and_artifacts(template)
        assert noisy.min() >= 0.0
        assert noisy.max() <= 100.0

    def test_noise_changes_values(self):
        template = generate_pressure_template(PostureState.SUPINE)
        rng = np.random.default_rng(42)
        noisy = add_noise_and_artifacts(template, noise_std=5.0, rng=rng)
        assert not np.array_equal(template, noisy), "Noise should change values"

    def test_drift_increases_pressure(self):
        template = generate_pressure_template(PostureState.SUPINE)
        rng = np.random.default_rng(0)
        no_drift = add_noise_and_artifacts(template, drift=0.0, noise_std=0.0, rng=rng)
        rng2 = np.random.default_rng(0)
        with_drift = add_noise_and_artifacts(template, drift=10.0, noise_std=0.0, rng=rng2)
        assert with_drift.mean() > no_drift.mean()


class TestDownsampleToSparse:

    def test_output_shape(self):
        dense = generate_pressure_template(PostureState.SUPINE)
        sparse = downsample_to_sparse(dense)
        assert sparse.shape == (32, 32)

    def test_has_missing_sensors(self):
        dense = np.ones((128, 128), dtype=np.float32) * 60.0
        # Multiple trials to account for randomness
        zero_counts = [
            (downsample_to_sparse(dense) == 0).sum()
            for _ in range(5)
        ]
        assert max(zero_counts) > 0, "Expected some missing sensor readings"


# ---------------------------------------------------------------------------
# Patient Manager Tests
# ---------------------------------------------------------------------------

class TestPatientManager:

    @pytest.fixture
    def manager(self):
        m = PatientManager()
        asyncio.get_event_loop().run_until_complete(m.initialize_demo_patients())
        return m

    def test_initialize_creates_patients(self, manager):
        patients = manager.get_active_patients()
        assert len(patients) == 4, f"Expected 4 demo patients, got {len(patients)}"

    def test_get_patient_by_id(self, manager):
        p = manager.get_patient("P001")
        assert p is not None
        assert p.patient_id == "P001"

    def test_get_nonexistent_patient(self, manager):
        p = manager.get_patient("XXXX")
        assert p is None

    def test_get_sensor_frame_shape(self, manager):
        frame = manager.get_sensor_frame("P001")
        assert frame.shape == (32, 32)

    def test_get_sensor_frame_range(self, manager):
        frame = manager.get_sensor_frame("P001")
        assert frame.min() >= 0.0
        assert frame.max() <= 100.0

    def test_update_pressure_stores_history(self, manager):
        dense = np.random.rand(128, 128).astype(np.float32) * 50
        manager.update_pressure("P001", dense)
        history = manager.get_pressure_history("P001", n_frames=1)
        assert len(history) == 1
        np.testing.assert_array_almost_equal(history[0], dense)

    def test_pressure_history_newest_first(self, manager):
        for i in range(5):
            dense = np.ones((128, 128), dtype=np.float32) * (i + 1) * 10
            manager.update_pressure("P001", dense)
        history = manager.get_pressure_history("P001", n_frames=5)
        # history[0] should be most recent (50.0 uniform)
        assert history[0].mean() > history[-1].mean()

    def test_update_risk_sets_level(self, manager):
        manager.update_risk("P001", 0.10)
        p = manager.get_patient("P001")
        assert p.risk_level == RiskLevel.LOW

        manager.update_risk("P001", 0.45)
        assert p.risk_level == RiskLevel.MODERATE

        manager.update_risk("P001", 0.70)
        assert p.risk_level == RiskLevel.HIGH

        manager.update_risk("P001", 0.92)
        assert p.risk_level == RiskLevel.CRITICAL

    def test_risk_score_clipped_to_range(self, manager):
        manager.update_risk("P001", 1.5)
        p = manager.get_patient("P001")
        assert 0.0 <= p.risk_score <= 1.0

        manager.update_risk("P001", -0.5)
        assert 0.0 <= p.risk_score <= 1.0

    def test_get_latest_heatmap_none_initially(self, manager):
        # Fresh manager, no pressure updates yet
        fresh = PatientManager()
        asyncio.get_event_loop().run_until_complete(fresh.initialize_demo_patients())
        heatmap = fresh.get_latest_heatmap("P001")
        assert heatmap is None  # no data yet

    def test_zone_pressures_computed(self, manager):
        dense = generate_pressure_template(PostureState.SUPINE)
        manager.update_pressure("P001", dense)
        p = manager.get_patient("P001")
        assert "sacrum" in p.zone_pressures
        assert "left_heel" in p.zone_pressures

    def test_all_patients_have_valid_postures(self, manager):
        for patient in manager.get_active_patients():
            assert patient.posture in PostureState


# ---------------------------------------------------------------------------
# Alert Engine Tests
# ---------------------------------------------------------------------------

class TestAlertEngine:

    @pytest.fixture
    def setup(self):
        manager = PatientManager()
        asyncio.get_event_loop().run_until_complete(manager.initialize_demo_patients())
        engine = AlertEngine(patient_manager=manager)
        return manager, engine

    @pytest.mark.asyncio
    async def test_no_alerts_low_pressure(self, setup):
        manager, engine = setup
        dense = np.ones((128, 128), dtype=np.float32) * 10.0  # very low pressure
        alerts = await engine.evaluate("P001", dense, risk_score=0.1)
        # May still have repositioning reminder but no pressure-zone alert
        zone_alerts = [a for a in alerts if a.alert_type == AlertType.PRESSURE_ZONE]
        assert len(zone_alerts) == 0

    @pytest.mark.asyncio
    async def test_high_sacrum_pressure_triggers_alert(self, setup):
        manager, engine = setup
        dense = np.zeros((128, 128), dtype=np.float32)
        # Fill sacrum zone with very high pressure
        r0, r1, c0, c1 = ANATOMICAL_ZONES["sacrum"]
        dense[r0:r1, c0:c1] = 90.0  # way above threshold
        alerts = await engine.evaluate("P001", dense, risk_score=0.3)
        sacrum_alerts = [a for a in alerts if a.zone == "sacrum"]
        assert len(sacrum_alerts) >= 1, "Should trigger sacrum alert"

    @pytest.mark.asyncio
    async def test_critical_risk_score_triggers_alert(self, setup):
        manager, engine = setup
        dense = np.zeros((128, 128), dtype=np.float32)
        alerts = await engine.evaluate("P001", dense, risk_score=0.92)
        risk_alerts = [a for a in alerts if a.alert_type == AlertType.RISK_SCORE]
        assert len(risk_alerts) == 1
        assert risk_alerts[0].severity == AlertSeverity.CRITICAL

    @pytest.mark.asyncio
    async def test_high_risk_score_triggers_high_severity(self, setup):
        manager, engine = setup
        dense = np.zeros((128, 128), dtype=np.float32)
        alerts = await engine.evaluate("P001", dense, risk_score=0.72)
        risk_alerts = [a for a in alerts if a.alert_type == AlertType.RISK_SCORE]
        assert len(risk_alerts) == 1
        assert risk_alerts[0].severity == AlertSeverity.HIGH

    @pytest.mark.asyncio
    async def test_alert_cooldown_prevents_duplicate(self, setup):
        manager, engine = setup
        dense = np.zeros((128, 128), dtype=np.float32)
        # First evaluation — triggers alert
        alerts1 = await engine.evaluate("P001", dense, risk_score=0.95)
        # Second evaluation immediately — should be suppressed by cooldown
        alerts2 = await engine.evaluate("P001", dense, risk_score=0.95)
        risk_alerts_2 = [a for a in alerts2 if a.alert_type == AlertType.RISK_SCORE]
        assert len(risk_alerts_2) == 0, "Duplicate alert should be suppressed"

    @pytest.mark.asyncio
    async def test_acknowledge_alert(self, setup):
        manager, engine = setup
        dense = np.zeros((128, 128), dtype=np.float32)
        r0, r1, c0, c1 = ANATOMICAL_ZONES["sacrum"]
        dense[r0:r1, c0:c1] = 90.0
        alerts = await engine.evaluate("P001", dense, risk_score=0.9)
        assert len(alerts) > 0

        alert_id = alerts[0].alert_id
        success = engine.acknowledge_alert(alert_id)
        assert success

        active = engine.get_active_alerts(patient_id="P001")
        assert all(a.alert_id != alert_id for a in active)

    @pytest.mark.asyncio
    async def test_acknowledge_nonexistent_returns_false(self, setup):
        _, engine = setup
        result = engine.acknowledge_alert("NONEXISTENT_ID")
        assert result is False

    @pytest.mark.asyncio
    async def test_alerts_have_recommendations(self, setup):
        manager, engine = setup
        dense = np.zeros((128, 128), dtype=np.float32)
        r0, r1, c0, c1 = ANATOMICAL_ZONES["sacrum"]
        dense[r0:r1, c0:c1] = 90.0
        alerts = await engine.evaluate("P001", dense, risk_score=0.9)
        for alert in alerts:
            if alert.alert_type in (AlertType.PRESSURE_ZONE, AlertType.RISK_SCORE):
                assert len(alert.recommendations) > 0, f"Alert {alert.alert_type} missing recommendations"
