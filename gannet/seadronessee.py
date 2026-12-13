"""Read the SeaDronesSee Hugging Face copy: one record per image from each shard's metadata.jsonl.

Each record keeps the upstream flight metadata and adds:
- image_id: the numeric file name (unique across splits; also the contract's frame_id)
- file_name: path relative to IMAGE_ROOT, e.g. "train/shard_000/100.jpg"
- official_split: "train" or "val" as shipped
- group: the leakage unit used for splitting (see group_of)
"""
from __future__ import annotations

import json
from pathlib import Path

DATASET_ROOT = Path.home() / "data" / "seadronessee"
IMAGE_ROOT = DATASET_ROOT / "data" / "images"
COCO_DIR = Path.home() / "data" / "gannet" / "coco"

# Images whose `source` is one of these are stills (Trinity fixed-wing), not video frames.
STILL_SOURCES = {"rgb", "multispectral"}
# Stills have no frame numbers; consecutive file IDs come from the same capture run,
# so blocks of this many IDs are kept together as one group.
STILL_BLOCK = 100

FLIGHT_FIELDS = ["drone", "source", "frame_no", "altitude_m", "gimbal_pitch_deg", "speed_mps"]


def group_of(source: str, image_id: int) -> str:
    """The unit that must not be split across train and evaluation: a whole video, or a block of stills."""
    if source in STILL_SOURCES:
        return f"stills-{source}-{image_id // STILL_BLOCK:03d}"
    return source


def load_records() -> list[dict]:
    """All 10,477 labelled images, sorted by image_id. Boxes stay in source XYWH pixels."""
    records = []
    for official_split in ("train", "val"):
        for shard in sorted((IMAGE_ROOT / official_split).glob("shard_*")):
            with open(shard / "metadata.jsonl") as f:
                for line in f:
                    raw = json.loads(line)
                    image_id = int(Path(raw["file_name"]).stem)
                    records.append({
                        "image_id": image_id,
                        "file_name": f"{official_split}/{shard.name}/{raw['file_name']}",
                        "official_split": official_split,
                        "group": group_of(raw["source"], image_id),
                        **{k: raw[k] for k in FLIGHT_FIELDS},
                        "bboxes": raw["objects"]["bbox"],
                        "categories": raw["objects"]["category"],
                    })
    records.sort(key=lambda r: r["image_id"])
    ids = [r["image_id"] for r in records]
    assert len(ids) == len(set(ids)), "image ids must be unique across splits"
    return records
