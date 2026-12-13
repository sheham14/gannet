"""Database: the five tables from handbook 5.3, and session helpers.

Detections keep the model's original prediction unchanged; operator decisions only change
review_status and are recorded in review_events (in one transaction, Step 15).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (BigInteger, CheckConstraint, DateTime, Float, ForeignKey, Integer, SmallInteger, String,
                        Text, UniqueConstraint, create_engine, select)
from sqlalchemy.dialects.postgresql import JSONB, UUID, insert
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import settings

MISSION_STATUSES = ("pending", "running", "completed", "failed")
REVIEW_STATUSES = ("pending", "confirmed", "dismissed")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[str] = mapped_column(String(100), unique=True)
    sha256: Mapped[str] = mapped_column(String(64))
    manifest: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Mission(Base):
    __tablename__ = "missions"
    __table_args__ = (CheckConstraint(f"status IN {MISSION_STATUSES}", name="missions_status_check"),)
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    sequence: Mapped[str] = mapped_column(String(100))
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    settings: Mapped[dict] = mapped_column(JSONB, default=dict)
    frames_total: Mapped[int] = mapped_column(Integer)
    frames_done: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    model_version: Mapped[ModelVersion] = relationship()
    frames: Mapped[list["Frame"]] = relationship(back_populates="mission", order_by="Frame.idx",
                                                 cascade="all, delete-orphan")


class Frame(Base):
    __tablename__ = "frames"
    __table_args__ = (UniqueConstraint("mission_id", "idx"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mission_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("missions.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(300))  # path relative to the demo directory
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    inference_ms: Mapped[float | None] = mapped_column(Float)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mission: Mapped[Mission] = relationship(back_populates="frames")
    detections: Mapped[list["Detection"]] = relationship(back_populates="frame", order_by="Detection.score.desc()",
                                                         cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (CheckConstraint(f"review_status IN {REVIEW_STATUSES}", name="detections_review_check"),)
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("frames.id", ondelete="CASCADE"), index=True)
    class_id: Mapped[int] = mapped_column(SmallInteger)
    class_name: Mapped[str] = mapped_column(String(40))
    score: Mapped[float] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    review_status: Mapped[str] = mapped_column(String(20), default="pending", server_default="pending")
    frame: Mapped[Frame] = relationship(back_populates="detections")


class ReviewEvent(Base):
    __tablename__ = "review_events"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    detection_id: Mapped[int] = mapped_column(ForeignKey("detections.id", ondelete="CASCADE"), index=True)
    action: Mapped[str] = mapped_column(String(20))
    previous_status: Mapped[str] = mapped_column(String(20))
    new_status: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def register_model_version(model_dir: Path) -> int:
    """Insert the model's manifest into model_versions if new; return its id."""
    manifest = json.loads((model_dir / "manifest.json").read_text())
    with SessionLocal.begin() as s:
        s.execute(insert(ModelVersion).values(version=manifest["model_version"], sha256=manifest["sha256"],
                                              manifest=manifest, created_at=utcnow())
                  .on_conflict_do_nothing(index_elements=["version"]))
        return s.scalar(select(ModelVersion.id).where(ModelVersion.version == manifest["model_version"]))
