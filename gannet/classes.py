"""The class mapping from contracts/classes.json (contracts §1). Import names from here; never hard-code them."""
from __future__ import annotations

import json
from pathlib import Path

CLASSES_FILE = Path(__file__).resolve().parent.parent / "contracts" / "classes.json"

_data = json.loads(CLASSES_FILE.read_text())
VERSION: int = _data["version"]
CLASSES: list[dict] = sorted(_data["classes"], key=lambda c: c["id"])

NAMES: list[str] = [c["name"] for c in CLASSES]                          # index = class id (0-4)
COCO_ID_BY_NAME: dict[str, int] = {c["name"]: c["coco_category_id"] for c in CLASSES}
NAME_BY_COCO_ID: dict[int, str] = {c["coco_category_id"]: c["name"] for c in CLASSES}

assert [c["id"] for c in CLASSES] == list(range(len(CLASSES))), "class ids must be contiguous from 0"
