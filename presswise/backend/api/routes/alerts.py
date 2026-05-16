"""PRESSWISE API — Alert Routes"""

from fastapi import APIRouter, Depends, HTTPException, Request

router = APIRouter(prefix="/alerts")


def _get_alert_engine(request: Request):
    return request.app.state.alert_engine


@router.get("")
async def list_alerts(
    limit: int = 50,
    patient_id: str | None = None,
    alert_engine=Depends(_get_alert_engine),
) -> dict:
    """List active alerts, optionally filtered by patient."""
    if patient_id:
        alerts = alert_engine.get_active_alerts(patient_id=patient_id)
    else:
        alerts = alert_engine.get_active_alerts()
    return {"alerts": [a.to_dict() for a in alerts[:limit]], "count": len(alerts)}


@router.post("/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: str,
    alert_engine=Depends(_get_alert_engine),
) -> dict:
    """Acknowledge an alert by ID."""
    success = alert_engine.acknowledge_alert(alert_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return {"status": "acknowledged", "alert_id": alert_id}


@router.get("/history")
async def alert_history(
    limit: int = 100,
    alert_engine=Depends(_get_alert_engine),
) -> dict:
    """Return full alert history including acknowledged alerts."""
    alerts = alert_engine.get_all_alerts(limit=limit)
    return {"alerts": [a.to_dict() for a in alerts], "count": len(alerts)}
