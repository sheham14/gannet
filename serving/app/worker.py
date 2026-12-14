"""The mission worker: one process, one mission at a time, frames in order.

    python -m serving.app.worker

Claims a pending mission with SELECT ... FOR UPDATE SKIP LOCKED and stores all detections at
score >= 0.05, committing after each frame so the UI can show progress. On startup, missions left in
'running' by a crash are marked 'failed'.

Two modes (missions.settings["mode"]):
- live: every frame goes through the inference contract now.
- replay: a tiled model takes tens of seconds per 4K frame on the server's CPU, so a sequence's
  detections are computed once by the same code and cached per (sequence, model sha256), with each
  frame's measured inference_ms. A replay mission releases the cached frames at a steady pace. If
  there is no valid cache, the replay runs live and writes it.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from sqlalchemy import select, update

from gannet.fog import apply_fog
from gannet.inference import decode_bgr
from gannet.tiling import TiledDetector, load_detector

from .config import settings
from .db import Detection, Frame, Mission, SessionLocal, register_model_version, utcnow

log = logging.getLogger("gannet.worker")


def claim_mission():
    with SessionLocal.begin() as s:
        mission = s.scalars(select(Mission).where(Mission.status == "pending").order_by(Mission.created_at)
                            .limit(1).with_for_update(skip_locked=True)).first()
        if mission is None:
            return None
        mission.status, mission.started_at = "running", utcnow()
        return mission.id


def cache_path(sequence: str, sha256: str) -> Path:
    return settings.cache_dir / f"{sequence}__{sha256[:12]}.json"


def load_cache(sequence: str, sha256: str, files: list[str]) -> dict | None:
    """The cached run of this sequence by this model, or None if missing or stale."""
    path = cache_path(sequence, sha256)
    if not path.is_file():
        return None
    cache = json.loads(path.read_text())
    if cache["sha256"] != sha256 or [f["file"] for f in cache["frames"]] != files:
        return None
    return cache


def write_cache(sequence: str, sha256: str, model_version: str, frames: list[dict]) -> None:
    path = cache_path(sequence, sha256)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"sequence": sequence, "model_version": model_version, "sha256": sha256,
                               "created_at": utcnow().isoformat(), "frames": frames}))
    tmp.replace(path)  # atomic, so a crash never leaves a half-written cache


def store_frame(s, mission_id, frame: Frame, dets: list[dict], inference_ms: float) -> None:
    frame.inference_ms, frame.processed_at = inference_ms, utcnow()
    s.add_all(Detection(frame_id=frame.id, class_id=d["class_id"], class_name=d["class_name"], score=d["score"],
                        x1=d["box_xyxy"][0], y1=d["box_xyxy"][1], x2=d["box_xyxy"][2], y2=d["box_xyxy"][3])
              for d in dets)
    s.execute(update(Mission).where(Mission.id == mission_id).values(frames_done=Mission.frames_done + 1))
    s.commit()
    log.info("mission %s frame %d: %d detections, inference %.0f ms", mission_id, frame.idx, len(dets), inference_ms)


def progress_recorder(mission_id):
    """For live missions: append each pipeline event to missions.settings["progress"] as it happens, in its own
    transaction, so the web app can draw tiling and merging while the frame is still being processed."""
    events: list[dict] = []

    def record(event: dict) -> None:
        events.append(event)
        with SessionLocal.begin() as s:
            mission = s.get(Mission, mission_id)
            mission.settings = {**mission.settings, "progress": events}

    return record


def run_mission(detector, sha256: str, mission_id) -> None:
    with SessionLocal() as s:
        mission = s.get(Mission, mission_id)
        frames = s.scalars(select(Frame).where(Frame.mission_id == mission_id, Frame.processed_at.is_(None))
                           .order_by(Frame.idx)).all()
        replay = mission.settings.get("mode") == "replay"
        files = [Path(f.source).name for f in frames]
        cache = load_cache(mission.sequence, sha256, files) if replay else None
        if replay:
            mission.settings = {**mission.settings, "from_cache": cache is not None}
            s.commit()

        if cache is not None:
            for frame, cached in zip(frames, cache["frames"]):
                time.sleep(settings.replay_seconds_per_frame)
                store_frame(s, mission_id, frame, cached["detections"], cached["inference_ms"])
        else:
            computed = []
            live = mission.settings.get("mode") == "live" and isinstance(detector, TiledDetector)
            extra = {"on_progress": progress_recorder(mission_id)} if live else {}
            fog = mission.settings.get("fog", 0)  # "Simulate fog" (live missions only)
            for frame in frames:
                t0 = time.perf_counter()
                image = settings.demo_dir / frame.source
                if fog:
                    image = apply_fog(decode_bgr(image), fog)
                dets = [d.to_dict() for d in detector.detect(image, frame_id=str(frame.id), **extra)]
                ms = round((time.perf_counter() - t0) * 1000, 1)
                store_frame(s, mission_id, frame, dets, ms)
                computed.append({"file": Path(frame.source).name, "inference_ms": ms,
                                 "detections": [{k: d[k] for k in ("class_id", "class_name", "score", "box_xyxy")}
                                                for d in dets]})
            if replay and len(frames) == mission.frames_total:  # a whole sequence: cache it for later replays
                write_cache(mission.sequence, sha256, detector.version, computed)
        s.execute(update(Mission).where(Mission.id == mission_id)
                  .values(status="completed", finished_at=utcnow()))
        s.commit()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    detector = load_detector(settings.model_dir)
    sha256 = json.loads((settings.model_dir / "manifest.json").read_text())["sha256"]
    register_model_version(settings.model_dir)
    with SessionLocal.begin() as s:
        n = s.execute(update(Mission).where(Mission.status == "running")
                      .values(status="failed", error="worker restarted mid-mission", finished_at=utcnow())).rowcount
    log.info("worker ready: model %s; marked %d interrupted missions failed", detector.version, n)

    while True:
        mission_id = claim_mission()
        if mission_id is None:
            time.sleep(settings.worker_poll_seconds)
            continue
        try:
            run_mission(detector, sha256, mission_id)
        except Exception as e:  # noqa: BLE001 - a bad mission must not stop the worker
            log.exception("mission %s failed", mission_id)
            with SessionLocal.begin() as s:
                s.execute(update(Mission).where(Mission.id == mission_id)
                          .values(status="failed", error=f"{type(e).__name__}: {e}"[:1000], finished_at=utcnow()))


if __name__ == "__main__":
    main()
