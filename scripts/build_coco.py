"""Convert metadata.jsonl to one COCO JSON file per split.

    uv run python scripts/build_coco.py

Reads splits/*.txt and writes ~/data/gannet/coco/{train,dev,locked,seen_val}.json
(generated, outside the repo). Follows docs/contracts.md:

- image id = numeric file name (the contract's frame_id); file_name relative to IMAGE_ROOT
- category ids 1-5 from contracts/classes.json
- bbox in COCO XYWH absolute pixels, clipped to the image
- the upstream flight metadata and the official split stay on each image entry
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gannet import classes  # noqa: E402
from gannet.seadronessee import COCO_DIR, FLIGHT_FIELDS, IMAGE_ROOT, load_records  # noqa: E402

SPLITS = ["train", "dev", "locked", "seen_val"]


def clip_xywh(box: list[float], width: int, height: int) -> list[float] | None:
    """Clip an XYWH box to the image. Returns None if nothing is left."""
    x1, y1 = max(0.0, box[0]), max(0.0, box[1])
    x2, y2 = min(float(width), box[0] + box[2]), min(float(height), box[1] + box[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


def main() -> None:
    records = {r["image_id"]: r for r in load_records()}
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    created = datetime.now(ZoneInfo("America/St_Johns")).isoformat(timespec="seconds")
    categories = [{"id": c["coco_category_id"], "name": c["name"]} for c in classes.CLASSES]

    for split in SPLITS:
        ids = [int(line) for line in (ROOT / "splits" / f"{split}.txt").read_text().split()]
        images, annotations, stats = [], [], Counter()
        for image_id in ids:
            r = records[image_id]
            with Image.open(IMAGE_ROOT / r["file_name"]) as im:
                width, height = im.size
            images.append({"id": image_id, "file_name": r["file_name"], "width": width, "height": height,
                           "official_split": r["official_split"], "group": r["group"],
                           **{k: r[k] for k in FLIGHT_FIELDS}})
            for box, name in zip(r["bboxes"], r["categories"]):
                clipped = clip_xywh(box, width, height)
                if clipped is None:
                    stats["dropped_empty_after_clip"] += 1
                    continue
                if clipped != box:
                    stats["clipped"] += 1
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                    "category_id": classes.COCO_ID_BY_NAME[name], "bbox": clipped,
                                    "area": clipped[2] * clipped[3], "iscrowd": 0})

        coco = {
            "info": {"description": f"SeaDronesSee ODv2 (Hugging Face dronefreak/SeaDronesSee), Gannet split '{split}'",
                     "date_created": created, "generator": "scripts/build_coco.py",
                     "classes_version": classes.VERSION, "image_root": str(IMAGE_ROOT)},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        out = COCO_DIR / f"{split}.json"
        out.write_text(json.dumps(coco))
        print(f"{split:9} {len(images):5} images {len(annotations):6} boxes  "
              f"clipped {stats['clipped']}, dropped {stats['dropped_empty_after_clip']}  -> {out}")


if __name__ == "__main__":
    main()
