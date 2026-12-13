"""Register Gannet's splits with Detectron2.

Each split is a COCO file built by scripts/build_coco.py. Registering passes the contract's
class names as metadata, so Detectron2 raises if the COCO file's categories ever disagree
with contracts/classes.json. Category ids 1-5 are mapped to contiguous ids 0-4 on load.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from detectron2.data import DatasetCatalog
from detectron2.data.datasets import register_coco_instances

from gannet import classes
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT

SPLITS = ("train", "dev", "locked", "seen_val")
SUBSET_DIR = COCO_DIR / "subsets"
TILE_DIR = COCO_DIR.parent / "tiles"  # built by scripts/build_tiles.py
TILE_SPLITS = ("train", "dev")


def dataset_name(split: str) -> str:
    return f"gannet_{split}"


def register(name: str, json_file: Path, image_root: Path = IMAGE_ROOT) -> str:
    if name not in DatasetCatalog.list():
        register_coco_instances(name, {"thing_classes": classes.NAMES}, str(json_file), str(image_root))
    return name


def register_all() -> list[str]:
    names = [register(dataset_name(s), COCO_DIR / f"{s}.json") for s in SPLITS]
    for s in TILE_SPLITS:
        if (TILE_DIR / f"{s}.json").exists():
            names.append(register(dataset_name(f"{s}_tiles"), TILE_DIR / f"{s}.json", TILE_DIR / "images"))
    return names


def pick_subset(split: str, n: int, seed: int) -> list[int]:
    """n image ids from a split, covering every class: rarest class first, then random fill."""
    coco = json.loads((COCO_DIR / f"{split}.json").read_text())
    cats_by_image: dict[int, set[int]] = {}
    for a in coco["annotations"]:
        cats_by_image.setdefault(a["image_id"], set()).add(a["category_id"])
    rng = random.Random(seed)
    ids = sorted(cats_by_image)
    rng.shuffle(ids)
    counts = Counter(c for cats in cats_by_image.values() for c in cats)
    chosen: list[int] = []
    for cat, _ in sorted(counts.items(), key=lambda kv: kv[1]):
        if not any(cat in cats_by_image[i] for i in chosen):
            chosen.append(next(i for i in ids if cat in cats_by_image[i] and i not in chosen))
    chosen += [i for i in ids if i not in chosen][: n - len(chosen)]
    return sorted(chosen)


def register_subset(name: str, split: str, image_ids: list[int]) -> tuple[str, Path]:
    """Write a COCO file holding only image_ids from a split, and register it."""
    coco = json.loads((COCO_DIR / f"{split}.json").read_text())
    keep = set(image_ids)
    coco["images"] = [im for im in coco["images"] if im["id"] in keep]
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
    coco["info"]["description"] += f" (subset of {len(keep)} images: {name})"
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBSET_DIR / f"{name}.json"
    path.write_text(json.dumps(coco))
    return register(name, path), path
