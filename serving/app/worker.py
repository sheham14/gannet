"""The mission worker: one process, one mission at a time, frames in order.

    python -m serving.app.worker

Claims a pending mission with SELECT ... FOR UPDATE SKIP LOCKED, runs every frame through the
inference contract, stores all detections at score >= 0.05 and commits after each frame so the
UI can show progress. On startup, missions left in 'running' by a crash are marked 'failed'.
"""
from __future__ import annotations

import logging
import time

from sqlalchemy import select, update

from gannet.inference import Detector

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


def run_mission(detector: Detector, mission_id) -> None:
    with SessionLocal() as s:
        frames = s.scalars(select(Frame).where(Frame.mission_id == mission_id, Frame.processed_at.is_(None))
                           .order_by(Frame.idx)).all()
        for frame in frames:
            t0 = time.perf_counter()
            dets = detector.detect(settings.demo_dir / frame.source, frame_id=str(frame.id))
            frame.inference_ms = round((time.perf_counter() - t0) * 1000, 1)
            frame.processed_at = utcnow()
            s.add_all(Detection(frame_id=frame.id, class_id=d.class_id, class_name=d.class_name, score=d.score,
                                x1=d.box_xyxy[0], y1=d.box_xyxy[1], x2=d.box_xyxy[2], y2=d.box_xyxy[3])
                      for d in dets)
            s.execute(update(Mission).where(Mission.id == mission_id)
                      .values(frames_done=Mission.frames_done + 1))
            s.commit()
            log.info("mission %s frame %d: %d detections in %.0f ms", mission_id, frame.idx, len(dets),
                     frame.inference_ms)
        s.execute(update(Mission).where(Mission.id == mission_id)
                  .values(status="completed", finished_at=utcnow()))
        s.commit()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    detector = Detector(settings.model_dir)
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
            run_mission(detector, mission_id)
        except Exception as e:  # noqa: BLE001 - a bad mission must not stop the worker
            log.exception("mission %s failed", mission_id)
            with SessionLocal.begin() as s:
                s.execute(update(Mission).where(Mission.id == mission_id)
                          .values(status="failed", error=f"{type(e).__name__}: {e}"[:1000], finished_at=utcnow()))


if __name__ == "__main__":
    main()
