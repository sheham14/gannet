"""Gannet API (FastAPI). The worker does the inference; the API only reads and writes the database.

    uvicorn serving.app.main:app
"""
from __future__ import annotations

import io
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.orm import selectinload

from gannet import classes
from gannet.fog import apply_fog

from .config import settings
from .db import Detection, Frame, Mission, ModelVersion, ReviewEvent, SessionLocal, register_model_version, utcnow

MODEL_CARDS = Path(__file__).resolve().parent.parent / "model_cards"  # built by scripts/build_model_card.py
CROP_SIZE = 256  # px; a crop covers 3x the box (at least 96 px of the frame), scaled to this

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model_version_id"] = register_model_version(settings.model_dir)
    state["manifest"] = json.loads((settings.model_dir / "manifest.json").read_text())
    yield


app = FastAPI(title="Gannet API", version="0.1.0", lifespan=lifespan)


def sequences() -> dict[str, list[str]]:
    """Demo sequences: each subfolder of the demo directory, its JPEGs in name order."""
    return {d.name: sorted(p.name for p in d.glob("*.jpg"))
            for d in sorted(settings.demo_dir.iterdir()) if d.is_dir() and any(d.glob("*.jpg"))}


class MissionCreate(BaseModel):
    sequence: str | None = None
    # replay: the whole sequence from precomputed detections (see worker); live: one frame, inferred now
    mode: Literal["replay", "live"] = "replay"
    frame: int = 0  # live mode: which frame of the sequence
    fog: int = Field(0, ge=0, le=3)  # live mode: "Simulate fog" level (gannet.fog), applied before the model runs


class DetectionOut(BaseModel):
    id: int
    class_id: int
    class_name: str
    score: float
    box_xyxy: list[float]
    review_status: str


class FrameOut(BaseModel):
    id: int
    idx: int
    width: int
    height: int
    processed: bool
    inference_ms: float | None
    detections: list[DetectionOut]


class MissionOut(BaseModel):
    id: uuid.UUID
    status: str
    sequence: str
    model_version: str
    mode: str
    fog: int  # "Simulate fog" level of a live mission, 0 = clear
    from_cache: bool | None  # replay missions: True once the worker found precomputed detections
    progress: list[dict] | None  # live missions with a tiled model: pipeline events (gannet.tiling.TiledDetector)
    frames_total: int
    frames_done: int
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


def mission_out(m: Mission) -> MissionOut:
    return MissionOut(id=m.id, status=m.status, sequence=m.sequence, model_version=m.model_version.version,
                      mode=m.settings.get("mode", "live"), fog=m.settings.get("fog", 0),
                      from_cache=m.settings.get("from_cache"),
                      progress=m.settings.get("progress"),
                      frames_total=m.frames_total, frames_done=m.frames_done, error=m.error,
                      created_at=m.created_at, started_at=m.started_at, finished_at=m.finished_at)


@app.get("/api/health")
def health() -> dict:
    with SessionLocal() as s:
        s.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.get("/api/model")
def model() -> dict:
    m = state["manifest"]
    return {"model_version": m["model_version"], "sha256": m["sha256"], "input": m["input"],
            "min_score": m["min_score"], "operating_threshold": m["operating_threshold"],
            "classes": classes.NAMES, "training": m["training"]}


@app.get("/api/sequences")
def list_sequences() -> list[dict]:
    return [{"name": k, "frames": len(v)} for k, v in sequences().items()]


@app.post("/api/missions", status_code=201)
def create_mission(body: MissionCreate) -> MissionOut:
    seqs = sequences()
    name = body.sequence or next(iter(seqs), None)
    if name not in seqs:
        raise HTTPException(404, f"unknown sequence {name!r}")
    files = seqs[name]
    if body.mode == "live":
        if not 0 <= body.frame < len(files):
            raise HTTPException(422, f"frame must be 0 to {len(files) - 1}")
        files = [files[body.frame]]
    elif body.fog:
        raise HTTPException(422, "fog is only for live missions; replays show the cached clear-weather run")
    with SessionLocal.begin() as s:
        pending = s.scalar(select(func.count()).select_from(Mission).where(Mission.status.in_(("pending", "running"))))
        if pending >= settings.max_pending_missions:
            raise HTTPException(429, "too many missions in the queue; try again shortly")
        mission = Mission(sequence=name, model_version_id=state["model_version_id"], frames_total=len(files),
                          settings={"mode": body.mode, "fog": body.fog} if body.fog else {"mode": body.mode})
        for i, file in enumerate(files):
            with Image.open(settings.demo_dir / name / file) as im:
                w, h = im.size
            mission.frames.append(Frame(idx=i, source=f"{name}/{file}", width=w, height=h))
        s.add(mission)
        s.flush()
        s.refresh(mission, ["model_version"])
        return mission_out(mission)


@app.get("/api/model/card")
def model_card() -> dict:
    """The served model's evaluation summary for Model Intelligence (results, sweep, errors, latency)."""
    path = MODEL_CARDS / f"{state['manifest']['model_version']}.json"
    if not path.is_file():
        raise HTTPException(404, "no model card for this model; run scripts/build_model_card.py")
    return json.loads(path.read_text())


class MissionSummary(MissionOut):
    alerts: int     # detections at or above the mission model's operating threshold
    confirmed: int
    dismissed: int


@app.get("/api/missions")
def list_missions(limit: int = 50) -> list[MissionSummary]:
    """Past missions, newest first, with alert and review counts (Mission History)."""
    threshold = func.coalesce(ModelVersion.manifest["operating_threshold"].as_float(), 0.5)
    counts = (select(Frame.mission_id,
                     func.count(Detection.id).filter(Detection.score >= threshold).label("alerts"),
                     func.count(Detection.id).filter(Detection.review_status == "confirmed").label("confirmed"),
                     func.count(Detection.id).filter(Detection.review_status == "dismissed").label("dismissed"))
              .join(Detection, Detection.frame_id == Frame.id)
              .join(Mission, Mission.id == Frame.mission_id)
              .join(ModelVersion, ModelVersion.id == Mission.model_version_id)
              .group_by(Frame.mission_id).subquery())
    with SessionLocal() as s:
        rows = s.execute(select(Mission, counts.c.alerts, counts.c.confirmed, counts.c.dismissed)
                         .outerjoin(counts, counts.c.mission_id == Mission.id)
                         .options(selectinload(Mission.model_version))
                         .order_by(Mission.created_at.desc()).limit(min(limit, 200))).all()
        return [MissionSummary(**mission_out(m).model_dump(), alerts=a or 0, confirmed=c or 0, dismissed=d or 0)
                for m, a, c, d in rows]


def get_mission(s, mission_id: uuid.UUID) -> Mission:
    mission = s.get(Mission, mission_id, options=[selectinload(Mission.model_version)])
    if mission is None:
        raise HTTPException(404, "mission not found")
    return mission


@app.get("/api/missions/{mission_id}")
def read_mission(mission_id: uuid.UUID) -> MissionOut:
    with SessionLocal() as s:
        return mission_out(get_mission(s, mission_id))


@app.get("/api/missions/{mission_id}/frames")
def read_frames(mission_id: uuid.UUID) -> list[FrameOut]:
    with SessionLocal() as s:
        get_mission(s, mission_id)
        frames = s.scalars(select(Frame).where(Frame.mission_id == mission_id).order_by(Frame.idx)
                           .options(selectinload(Frame.detections))).all()
        return [FrameOut(id=f.id, idx=f.idx, width=f.width, height=f.height, processed=f.processed_at is not None,
                         inference_ms=f.inference_ms,
                         detections=[DetectionOut(id=d.id, class_id=d.class_id, class_name=d.class_name,
                                                  score=d.score, box_xyxy=[d.x1, d.y1, d.x2, d.y2],
                                                  review_status=d.review_status) for d in f.detections])
                for f in frames]


@app.get("/api/frames/{frame_id}/image")
def frame_image(frame_id: int, fog: int = Query(0, ge=0, le=3)) -> Response:
    """The frame as stored, or with "Simulate fog" applied (the same function the live run uses)."""
    with SessionLocal() as s:
        frame = s.get(Frame, frame_id)
        if frame is None:
            raise HTTPException(404, "frame not found")
        path = (settings.demo_dir / frame.source).resolve()
    if settings.demo_dir.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "image not found")
    cache = {"Cache-Control": "public, max-age=86400"}
    if not fog:
        return FileResponse(path, media_type="image/jpeg", headers=cache)
    with Image.open(path) as im:
        foggy = Image.fromarray(apply_fog(np.asarray(im.convert("RGB")), fog))  # grey fog: same in RGB or BGR
    buf = io.BytesIO()
    foggy.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers=cache)


# --- Operator reviews -------------------------------------------------------------------------
# A confirm, dismiss or reset changes the detection's review_status and records a review_events row
# in ONE transaction, so the audit log can never disagree with the data. The model's original
# prediction (class, score, box) is never changed. The row lock (SELECT ... FOR UPDATE) makes two
# operators reviewing the same alert at once queue up, so previous_status is always accurate.

REVIEW_ACTIONS = {"confirm": "confirmed", "dismiss": "dismissed", "reset": "pending"}


class ReviewIn(BaseModel):
    action: Literal["confirm", "dismiss", "reset"]


class ReviewEventOut(BaseModel):
    id: int
    detection_id: int
    frame_idx: int
    class_name: str
    score: float
    action: str
    previous_status: str
    new_status: str
    created_at: datetime


@app.post("/api/detections/{detection_id}/review")
def review_detection(detection_id: int, body: ReviewIn) -> DetectionOut:
    new_status = REVIEW_ACTIONS[body.action]
    with SessionLocal.begin() as s:
        det = s.scalars(select(Detection).where(Detection.id == detection_id).with_for_update()).first()
        if det is None:
            raise HTTPException(404, "detection not found")
        if det.review_status != new_status:  # repeating the same decision is a no-op, not a new event
            s.add(ReviewEvent(detection_id=det.id, action=body.action, previous_status=det.review_status,
                              new_status=new_status, created_at=utcnow()))
            det.review_status = new_status
        return DetectionOut(id=det.id, class_id=det.class_id, class_name=det.class_name, score=det.score,
                            box_xyxy=[det.x1, det.y1, det.x2, det.y2], review_status=det.review_status)


@app.get("/api/missions/{mission_id}/events")
def mission_events(mission_id: uuid.UUID) -> list[ReviewEventOut]:
    """The mission's audit log, newest first."""
    with SessionLocal() as s:
        get_mission(s, mission_id)
        rows = s.execute(select(ReviewEvent, Detection, Frame)
                         .join(Detection, ReviewEvent.detection_id == Detection.id)
                         .join(Frame, Detection.frame_id == Frame.id)
                         .where(Frame.mission_id == mission_id)
                         .order_by(ReviewEvent.created_at.desc(), ReviewEvent.id.desc())).all()
        return [ReviewEventOut(id=e.id, detection_id=d.id, frame_idx=f.idx, class_name=d.class_name, score=d.score,
                               action=e.action, previous_status=e.previous_status, new_status=e.new_status,
                               created_at=e.created_at) for e, d, f in rows]


@app.get("/api/detections/{detection_id}/crop")
def detection_crop(detection_id: int) -> Response:
    """A full-resolution crop around one detection: a 30 px swimmer is invisible on a phone-sized 4K frame."""
    with SessionLocal() as s:
        det = s.get(Detection, detection_id)
        if det is None:
            raise HTTPException(404, "detection not found")
        frame = det.frame
        path = (settings.demo_dir / frame.source).resolve()
        box = (det.x1, det.y1, det.x2, det.y2)
    if settings.demo_dir.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "image not found")
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(48.0, 1.5 * max(box[2] - box[0], box[3] - box[1]))
    with Image.open(path) as im:
        crop = im.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).convert("RGB")
    crop = crop.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.LANCZOS)  # square; outside the frame is black
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
