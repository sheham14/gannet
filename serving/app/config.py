"""Serving settings from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: os.environ.get(
        "DATABASE_URL", "postgresql+psycopg://gannet:gannet@localhost:5432/gannet"))
    model_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "MODEL_DIR", "models/frcnn-r50-cocostock")))
    demo_dir: Path = field(default_factory=lambda: Path(os.environ.get("DEMO_DIR", "serving/demo")))
    max_pending_missions: int = field(default_factory=lambda: int(os.environ.get("MAX_PENDING_MISSIONS", "10")))
    worker_poll_seconds: float = field(default_factory=lambda: float(os.environ.get("WORKER_POLL_SECONDS", "1")))
    # Replay missions: precomputed detections per (sequence, model) live here, and frames are released at this pace
    cache_dir: Path = field(default_factory=lambda: Path(os.environ.get("CACHE_DIR", "serving/cache")))
    replay_seconds_per_frame: float = field(default_factory=lambda: float(
        os.environ.get("REPLAY_SECONDS_PER_FRAME", "1")))


settings = Settings()
