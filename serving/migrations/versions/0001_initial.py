"""Initial schema: the five tables from handbook 5.3.

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("version", sa.String(100), nullable=False, unique=True),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("manifest", postgresql.JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "missions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("sequence", sa.String(100), nullable=False),
        sa.Column("model_version_id", sa.Integer, sa.ForeignKey("model_versions.id"), nullable=False),
        sa.Column("settings", postgresql.JSONB, nullable=False),
        sa.Column("frames_total", sa.Integer, nullable=False),
        sa.Column("frames_done", sa.Integer, nullable=False),
        sa.Column("error", sa.Text),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('pending', 'running', 'completed', 'failed')", name="missions_status_check"),
    )
    op.create_index("ix_missions_status", "missions", ["status"])
    op.create_table(
        "frames",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("mission_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("missions.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("idx", sa.Integer, nullable=False),
        sa.Column("source", sa.String(300), nullable=False),
        sa.Column("width", sa.Integer, nullable=False),
        sa.Column("height", sa.Integer, nullable=False),
        sa.Column("inference_ms", sa.Float),
        sa.Column("processed_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("mission_id", "idx"),
    )
    op.create_index("ix_frames_mission_id", "frames", ["mission_id"])
    op.create_table(
        "detections",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("frame_id", sa.Integer, sa.ForeignKey("frames.id", ondelete="CASCADE"), nullable=False),
        sa.Column("class_id", sa.SmallInteger, nullable=False),
        sa.Column("class_name", sa.String(40), nullable=False),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("x1", sa.Float, nullable=False),
        sa.Column("y1", sa.Float, nullable=False),
        sa.Column("x2", sa.Float, nullable=False),
        sa.Column("y2", sa.Float, nullable=False),
        sa.Column("review_status", sa.String(20), nullable=False, server_default="pending"),
        sa.CheckConstraint("review_status IN ('pending', 'confirmed', 'dismissed')", name="detections_review_check"),
    )
    op.create_index("ix_detections_frame_id", "detections", ["frame_id"])
    op.create_table(
        "review_events",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("detection_id", sa.BigInteger, sa.ForeignKey("detections.id", ondelete="CASCADE"), nullable=False),
        sa.Column("action", sa.String(20), nullable=False),
        sa.Column("previous_status", sa.String(20), nullable=False),
        sa.Column("new_status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_review_events_detection_id", "review_events", ["detection_id"])


def downgrade() -> None:
    for table in ("review_events", "detections", "frames", "missions", "model_versions"):
        op.drop_table(table)
