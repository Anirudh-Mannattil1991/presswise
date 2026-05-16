"""
PRESSWISE — API Integration Tests
====================================
Tests for FastAPI REST endpoints and WebSocket stream.
Uses httpx AsyncClient for async test support.
"""

import sys
import asyncio
from pathlib import Path
import pytest
import pytest_asyncio

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "backend"))

# Patch settings before importing app
import os
os.environ["USE_MOCK_INFERENCE"] = "true"
os.environ["DEMO_MODE"] = "true"
os.environ["DEMO_PATIENT_COUNT"] = "4"

from httpx import AsyncClient, ASGITransport
from main import app


@pytest_asyncio.fixture(scope="module")
async def client():
    """Create a test client with full app lifecycle."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        # Trigger lifespan startup
        yield ac


# ---------------------------------------------------------------------------
# Health Endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoints:

    @pytest.mark.asyncio
    async def test_health_probe(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "presswise-backend"

    @pytest.mark.asyncio
    async def test_system_health(self, client):
        resp = await client.get("/api/v1/system/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "inference" in data
        assert "active_patients" in data
        assert data["active_patients"] >= 0

    @pytest.mark.asyncio
    async def test_system_metrics(self, client):
        resp = await client.get("/api/v1/system/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "inference_latency" in data


# ---------------------------------------------------------------------------
# Patient Endpoints
# ---------------------------------------------------------------------------

class TestPatientEndpoints:

    @pytest.mark.asyncio
    async def test_list_patients(self, client):
        resp = await client.get("/api/v1/patients")
        assert resp.status_code == 200
        data = resp.json()
        assert "patients" in data
        assert "count" in data
        assert data["count"] == len(data["patients"])

    @pytest.mark.asyncio
    async def test_list_patients_returns_demo_patients(self, client):
        resp = await client.get("/api/v1/patients")
        data = resp.json()
        # Demo mode should have patients
        assert data["count"] > 0

    @pytest.mark.asyncio
    async def test_get_patient_by_id(self, client):
        # Get list first to find a valid ID
        list_resp = await client.get("/api/v1/patients")
        patients = list_resp.json()["patients"]
        if not patients:
            pytest.skip("No patients available")

        patient_id = patients[0]["patient_id"]
        resp = await client.get(f"/api/v1/patients/{patient_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["patient_id"] == patient_id
        assert "name" in data
        assert "risk_score" in data
        assert 0.0 <= data["risk_score"] <= 1.0
        assert "risk_level" in data
        assert data["risk_level"] in ("low", "moderate", "high", "critical")

    @pytest.mark.asyncio
    async def test_get_nonexistent_patient_returns_404(self, client):
        resp = await client.get("/api/v1/patients/DOESNOTEXIST")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_patient_has_required_fields(self, client):
        list_resp = await client.get("/api/v1/patients")
        patients = list_resp.json()["patients"]
        if not patients:
            pytest.skip("No patients")

        required = [
            "patient_id", "name", "age", "weight_kg", "braden_score",
            "diagnosis", "ward", "bed_number", "posture", "risk_score",
            "risk_level", "posture_duration_minutes"
        ]
        for field in required:
            assert field in patients[0], f"Missing field: {field}"

    @pytest.mark.asyncio
    async def test_patient_posture_is_valid(self, client):
        list_resp = await client.get("/api/v1/patients")
        patients = list_resp.json()["patients"]
        valid_postures = {"supine", "lateral_left", "lateral_right", "semi_recumbent", "prone"}
        for p in patients:
            assert p["posture"] in valid_postures, f"Invalid posture: {p['posture']}"

    @pytest.mark.asyncio
    async def test_get_patient_history(self, client):
        # Wait briefly for sensor data to accumulate
        await asyncio.sleep(2)

        list_resp = await client.get("/api/v1/patients")
        patients = list_resp.json()["patients"]
        if not patients:
            pytest.skip("No patients")

        patient_id = patients[0]["patient_id"]
        resp = await client.get(f"/api/v1/patients/{patient_id}/history?n_frames=10")
        assert resp.status_code == 200
        data = resp.json()
        assert "frames" in data
        assert "patient_id" in data

    @pytest.mark.asyncio
    async def test_get_patient_alerts(self, client):
        list_resp = await client.get("/api/v1/patients")
        patients = list_resp.json()["patients"]
        if not patients:
            pytest.skip("No patients")

        patient_id = patients[0]["patient_id"]
        resp = await client.get(f"/api/v1/patients/{patient_id}/alerts")
        assert resp.status_code == 200
        data = resp.json()
        assert "alerts" in data
        assert "count" in data


# ---------------------------------------------------------------------------
# Alert Endpoints
# ---------------------------------------------------------------------------

class TestAlertEndpoints:

    @pytest.mark.asyncio
    async def test_list_alerts(self, client):
        resp = await client.get("/api/v1/alerts")
        assert resp.status_code == 200
        data = resp.json()
        assert "alerts" in data
        assert "count" in data
        assert isinstance(data["alerts"], list)

    @pytest.mark.asyncio
    async def test_list_alerts_limit(self, client):
        resp = await client.get("/api/v1/alerts?limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["alerts"]) <= 5

    @pytest.mark.asyncio
    async def test_alert_fields(self, client):
        # Allow time for alerts to be generated
        await asyncio.sleep(3)
        resp = await client.get("/api/v1/alerts")
        data = resp.json()
        if data["count"] == 0:
            return  # No alerts yet is valid

        alert = data["alerts"][0]
        required = ["alert_id", "patient_id", "alert_type", "severity", "message",
                    "recommendations", "acknowledged", "created_at"]
        for field in required:
            assert field in alert, f"Missing field: {field}"

    @pytest.mark.asyncio
    async def test_acknowledge_nonexistent_alert_returns_404(self, client):
        resp = await client.post("/api/v1/alerts/NONEXISTENT/acknowledge")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_alert_history(self, client):
        resp = await client.get("/api/v1/alerts/history")
        assert resp.status_code == 200
        data = resp.json()
        assert "alerts" in data

    @pytest.mark.asyncio
    async def test_filter_alerts_by_patient(self, client):
        list_resp = await client.get("/api/v1/patients")
        patients = list_resp.json()["patients"]
        if not patients:
            pytest.skip("No patients")

        pid = patients[0]["patient_id"]
        resp = await client.get(f"/api/v1/alerts?patient_id={pid}")
        assert resp.status_code == 200
        data = resp.json()
        for alert in data["alerts"]:
            assert alert["patient_id"] == pid


# ---------------------------------------------------------------------------
# API Docs
# ---------------------------------------------------------------------------

class TestAPIDocumentation:

    @pytest.mark.asyncio
    async def test_openapi_schema_accessible(self, client):
        resp = await client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert "openapi" in schema
        assert "paths" in schema

    @pytest.mark.asyncio
    async def test_docs_accessible(self, client):
        resp = await client.get("/docs")
        assert resp.status_code == 200
