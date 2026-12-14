"""API tests against a real PostgreSQL (skipped if none is reachable).

Locally:  docker run --rm -d --name gannet-testdb -e POSTGRES_USER=gannet -e POSTGRES_PASSWORD=gannet \\
              -e POSTGRES_DB=gannet -p 55432:5432 postgres:17
          TEST_DATABASE_URL=postgresql+psycopg://gannet:gannet@localhost:55432/gannet uv run pytest tests/test_api.py
In CI a postgres service provides it.
"""
from __future__ import annotations

import os
import tempfile
import uuid

import pytest

DB_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL not set")

if DB_URL:
    os.environ["DATABASE_URL"] = DB_URL
    os.environ.setdefault("MODEL_DIR", "models/frcnn-r50-cocostock")  # only its manifest.json is read
    os.environ.setdefault("DEMO_DIR", "serving/demo")
    os.environ["CACHE_DIR"] = tempfile.mkdtemp(prefix="gannet-cache-")
    os.environ["REPLAY_SECONDS_PER_FRAME"] = "0"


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


class CountingDetector:
    """Stands in for the model: one swimmer per frame, and counts how often it's called."""
    version = "fake-model"

    def __init__(self):
        self.calls = 0

    def detect(self, image, frame_id):
        from gannet.inference import Detection
        self.calls += 1
        return [Detection(frame_id, 0, "swimmer", 0.9, [1.0, 2.0, 30.0, 40.0], self.version)]


def test_a_live_mission_is_one_frame(client):
    r = client.post("/api/missions", json={"mode": "live", "frame": 2}).json()
    assert (r["mode"], r["frames_total"]) == ("live", 1)
    assert client.post("/api/missions", json={"mode": "live", "frame": 999}).status_code == 422


def test_replay_runs_live_once_then_replays_the_cache(client):
    from serving.app import worker

    detector, sha = CountingDetector(), "ab" * 32
    first = client.post("/api/missions", json={}).json()
    worker.run_mission(detector, sha, uuid.UUID(first["id"]))
    assert detector.calls == first["frames_total"]
    assert client.get(f"/api/missions/{first['id']}").json()["from_cache"] is False

    second = client.post("/api/missions", json={}).json()
    worker.run_mission(detector, sha, uuid.UUID(second["id"]))
    assert detector.calls == first["frames_total"]  # no new inference
    m = client.get(f"/api/missions/{second['id']}").json()
    assert (m["status"], m["mode"], m["from_cache"]) == ("completed", "replay", True)
    a, b = (client.get(f"/api/missions/{x['id']}/frames").json() for x in (first, second))
    assert [f["inference_ms"] for f in a] == [f["inference_ms"] for f in b]  # the measured latency is replayed
    assert [d["box_xyxy"] for f in b for d in f["detections"]] == [[1.0, 2.0, 30.0, 40.0]] * len(b)

    worker.run_mission(detector, "cd" * 32, uuid.UUID(client.post("/api/missions", json={}).json()["id"]))
    assert detector.calls == 2 * first["frames_total"]  # a different model never reuses the cache


def test_mission_list_counts_alerts_and_reviews(client, detection_id):
    mission_id, det_id = detection_id
    client.post(f"/api/detections/{det_id}/review", json={"action": "dismiss"})
    listed = {m["id"]: m for m in client.get("/api/missions").json()}
    m = listed[mission_id]
    assert (m["alerts"], m["confirmed"], m["dismissed"]) == (1, 0, 1)  # score 0.91 >= the stock default 0.5


def test_a_detection_crop_is_a_small_jpeg(client, detection_id):
    _, det_id = detection_id
    r = client.get(f"/api/detections/{det_id}/crop")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    from PIL import Image
    import io
    assert Image.open(io.BytesIO(r.content)).size == (256, 256)
    assert client.get("/api/detections/999999999/crop").status_code == 404


def test_model_card_is_served_only_when_built(client):
    assert client.get("/api/model/card").status_code == 404  # the stock model has no card


def test_a_live_mission_records_pipeline_progress(client):
    from serving.app import worker

    from gannet.tiling import TiledDetector

    detector = TiledDetector(CountingDetector())
    m = client.post("/api/missions", json={"mode": "live", "frame": 0}).json()
    worker.run_mission(detector, "ef" * 32, uuid.UUID(m["id"]))
    progress = client.get(f"/api/missions/{m['id']}").json()["progress"]
    assert progress[0]["stage"] == "tiles" and progress[-1]["stage"] == "merged"
    assert len([e for e in progress if e["stage"] == "tile"]) == len(progress[0]["tiles"])


def test_simulate_fog_is_live_only_and_fogs_the_image(client):
    from serving.app import worker

    m = client.post("/api/missions", json={"mode": "live", "frame": 0, "fog": 3}).json()
    assert m["fog"] == 3
    assert client.post("/api/missions", json={"fog": 2}).status_code == 422  # replays stay clear
    assert client.post("/api/missions", json={"mode": "live", "fog": 4}).status_code == 422

    seen = []

    class Recorder(CountingDetector):
        def detect(self, image, frame_id):
            seen.append(image)
            return super().detect(image, frame_id)

    worker.run_mission(Recorder(), "12" * 32, uuid.UUID(m["id"]))
    assert seen[0].mean() > 150  # the model got the fogged pixels (heavy fog pulls everything toward light grey)

    frame_id = client.get(f"/api/missions/{m['id']}/frames").json()[0]["id"]
    clear, foggy = (client.get(f"/api/frames/{frame_id}/image", params={"fog": f}) for f in (0, 3))
    assert clear.status_code == foggy.status_code == 200 and clear.content != foggy.content
