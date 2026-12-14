"""API tests against a real PostgreSQL (skipped if none is reachable).

Locally:  docker run --rm -d --name gannet-testdb -e POSTGRES_USER=gannet -e POSTGRES_PASSWORD=gannet \\
              -e POSTGRES_DB=gannet -p 55432:5432 postgres:17
          TEST_DATABASE_URL=postgresql+psycopg://gannet:gannet@localhost:55432/gannet uv run pytest tests/test_api.py
In CI a postgres service provides it.
"""
from __future__ import annotations

import os

import pytest

DB_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL not set")

if DB_URL:
    os.environ["DATABASE_URL"] = DB_URL
    os.environ.setdefault("MODEL_DIR", "models/frcnn-r50-cocostock")  # only its manifest.json is read
    os.environ.setdefault("DEMO_DIR", "serving/demo")


@pytest.fixture(scope="module")
def client():
    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient

    from serving.app.db import Base, engine
    from serving.app.main import app

    Base.metadata.drop_all(engine)
    with engine.begin() as c:
        c.exec_driver_sql("DROP TABLE IF EXISTS alembic_version")
    command.upgrade(Config("serving/alembic.ini"), "head")  # the real migration, not create_all
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def detection_id(client):
    """A mission with one stored detection, as the worker would leave it."""
    from serving.app.db import Detection, Frame, SessionLocal

    mission = client.post("/api/missions", json={}).json()
    with SessionLocal.begin() as s:
        frame = s.query(Frame).filter(Frame.mission_id == mission["id"], Frame.idx == 0).one()
        det = Detection(frame_id=frame.id, class_id=0, class_name="swimmer", score=0.91,
                        x1=10, y1=20, x2=40, y2=50)
        s.add(det)
        s.flush()
        return mission["id"], det.id


def test_health_and_model(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.get("/api/model").json()["classes"][0] == "swimmer"


def test_confirm_then_dismiss_writes_the_audit_log(client, detection_id):
    mission_id, det_id = detection_id
    r = client.post(f"/api/detections/{det_id}/review", json={"action": "confirm"})
    assert r.status_code == 200 and r.json()["review_status"] == "confirmed"
    client.post(f"/api/detections/{det_id}/review", json={"action": "dismiss"})
    events = client.get(f"/api/missions/{mission_id}/events").json()
    assert [(e["previous_status"], e["new_status"]) for e in events] == [("confirmed", "dismissed"),
                                                                         ("pending", "confirmed")]
    assert events[0]["class_name"] == "swimmer" and events[0]["frame_idx"] == 0


def test_repeating_a_decision_adds_no_event(client, detection_id):
    mission_id, det_id = detection_id
    for _ in range(3):
        client.post(f"/api/detections/{det_id}/review", json={"action": "confirm"})
    assert len(client.get(f"/api/missions/{mission_id}/events").json()) == 1


def test_the_original_prediction_is_never_changed(client, detection_id):
    mission_id, det_id = detection_id
    r = client.post(f"/api/detections/{det_id}/review", json={"action": "dismiss"}).json()
    assert (r["class_name"], r["score"], r["box_xyxy"]) == ("swimmer", 0.91, [10, 20, 40, 50])


def test_status_and_audit_log_change_together_or_not_at_all(client, detection_id, monkeypatch):
    """If writing the review event fails, the status change must roll back too (one transaction)."""
    import serving.app.main as main
    from serving.app.db import Detection, SessionLocal

    mission_id, det_id = detection_id

    def broken_event(**kwargs):
        raise RuntimeError("audit write failed")

    monkeypatch.setattr(main, "ReviewEvent", broken_event)
    with pytest.raises(RuntimeError):
        client.post(f"/api/detections/{det_id}/review", json={"action": "confirm"})
    with SessionLocal() as s:
        assert s.get(Detection, det_id).review_status == "pending"
    monkeypatch.undo()
    assert client.get(f"/api/missions/{mission_id}/events").json() == []


def test_bad_input_is_rejected(client, detection_id):
    _, det_id = detection_id
    assert client.post(f"/api/detections/{det_id}/review", json={"action": "approve"}).status_code == 422
    assert client.post("/api/detections/999999999/review", json={"action": "confirm"}).status_code == 404
