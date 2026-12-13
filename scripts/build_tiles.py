"""Cut frames into overlapping full-resolution tiles for run 2 (Step 11).

    uv run python scripts/build_tiles.py [--splits train dev] [--workers 6]

Reads the COCO files from scripts/build_coco.py and writes, outside the repo:
  ~/data/gannet/tiles/images/<split>/<frame>_<x0>_<y0>.jpg
  ~/data/gannet/tiles/<split>.json      COCO file of tiles (boxes in tile pixels)
  ~/data/gannet/tiles/<split>_manifest.json

Rules:
- TILE x TILE tiles with OVERLAP; the last row and column are shifted inward to end at the frame edge.
  A frame smaller than a tile in one dimension gives tiles of the frame's size in that dimension.
- A box cut by the tile edge is kept, clipped to the tile, if at least MIN_VISIBLE of its area is inside.
- Tiles with no kept boxes (water-only) are kept with probability KEEP_EMPTY, decided by a hash of
  (seed, frame, x0, y0) so the result doesn't depend on worker order.
Each tile records its source frame and offset, so tile boxes can be mapped back to the frame.
Rerunning overwrites the tiles; an interrupted run can simply be rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402

TILE_DIR = COCO_DIR.parent / "tiles"
TILE, OVERLAP = 1024, 0.2
MIN_VISIBLE = 0.3
KEEP_EMPTY, SEED = 0.25, 42
JPEG_QUALITY = 95
MAX_TILES_PER_FRAME = 1000  # tile id = frame id * this + tile index


def starts(length: int) -> list[int]:
    if length <= TILE:
        return [0]
    step = int(TILE * (1 - OVERLAP))
    n = math.ceil((length - TILE) / step) + 1
    return sorted({min(i * step, length - TILE) for i in range(n)})


def keep_empty(frame_id: int, x0: int, y0: int) -> bool:
    h = hashlib.sha256(f"{SEED}:{frame_id}:{x0}:{y0}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < KEEP_EMPTY


def tile_frame(job: tuple[dict, list[dict], str]) -> tuple[list[dict], list[dict], Counter]:
    """All tiles of one frame: (tile image entries, tile annotations without ids, stats)."""
    frame, anns, split = job
    out_dir = TILE_DIR / "images" / split
    stats = Counter()
    images, annotations = [], []
    img = None
    W, H = frame["width"], frame["height"]
    for idx, (y0, x0) in enumerate((y, x) for y in starts(H) for x in starts(W)):
        tw, th = min(TILE, W), min(TILE, H)
        tile_id = frame["id"] * MAX_TILES_PER_FRAME + idx
        kept = []
        for a in anns:
            x, y, w, h = a["bbox"]
            x1, y1 = max(x, x0), max(y, y0)
            x2, y2 = min(x + w, x0 + tw), min(y + h, y0 + th)
            if x2 <= x1 or y2 <= y1:
                continue
            if (x2 - x1) * (y2 - y1) < MIN_VISIBLE * w * h:
                stats["boxes_dropped_mostly_outside"] += 1
                continue
            if (x2 - x1) < 1 or (y2 - y1) < 1:
                continue
            stats["boxes_clipped" if (x1, y1, x2, y2) != (x, y, x + w, y + h) else "boxes_whole"] += 1
            bbox = [x1 - x0, y1 - y0, x2 - x1, y2 - y1]
            kept.append({"image_id": tile_id, "category_id": a["category_id"], "bbox": bbox,
                         "area": bbox[2] * bbox[3], "iscrowd": 0})
        if not kept:
            stats["empty_tiles_seen"] += 1
            if not keep_empty(frame["id"], x0, y0):
                continue
            stats["empty_tiles_kept"] += 1
        if img is None:
            img = Image.open(IMAGE_ROOT / frame["file_name"]).convert("RGB")
        name = f"{frame['id']}_{x0}_{y0}.jpg"
        img.crop((x0, y0, x0 + tw, y0 + th)).save(out_dir / name, quality=JPEG_QUALITY)
        images.append({"id": tile_id, "file_name": f"{split}/{name}", "width": tw, "height": th,
                       "frame_id": frame["id"], "frame_file": frame["file_name"], "x0": x0, "y0": y0,
                       "frame_width": W, "frame_height": H, "drone": frame["drone"],
                       "group": frame["group"], "altitude_m": frame["altitude_m"]})
        annotations += kept
        stats["tiles"] += 1
    return images, annotations, stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["train", "dev"])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    for split in args.splits:
        coco = json.loads((COCO_DIR / f"{split}.json").read_text())
        anns_by_frame: dict[int, list[dict]] = {}
        for a in coco["annotations"]:
            anns_by_frame.setdefault(a["image_id"], []).append(a)
        (TILE_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        jobs = [(im, anns_by_frame.get(im["id"], []), split) for im in coco["images"]]

        images, annotations, stats = [], [], Counter()
        with Pool(args.workers) as pool:
            for i, (ims, anns, st) in enumerate(pool.imap(tile_frame, jobs, chunksize=4), 1):
                images += ims
                annotations += anns
                stats.update(st)
                if i % 500 == 0:
                    print(f"{split}: {i}/{len(jobs)} frames, {stats['tiles']} tiles", flush=True)
        for n, a in enumerate(annotations, 1):
            a["id"] = n

        created = datetime.now(ZoneInfo("America/St_Johns")).isoformat(timespec="seconds")
        out = {"info": {**coco["info"], "description": coco["info"]["description"] + f", {TILE}px tiles",
                        "generator": "scripts/build_tiles.py", "date_created": created,
                        "image_root": str(TILE_DIR / "images")},
               "licenses": [], "images": images, "annotations": annotations, "categories": coco["categories"]}
        (TILE_DIR / f"{split}.json").write_text(json.dumps(out))
        manifest = {"split": split, "created_at": created, "frames": len(jobs),
                    "rules": {"tile": TILE, "overlap": OVERLAP, "min_visible": MIN_VISIBLE,
                              "keep_empty": KEEP_EMPTY, "seed": SEED, "jpeg_quality": JPEG_QUALITY},
                    "source_boxes": len(coco["annotations"]), "tile_boxes": len(annotations), **stats}
        (TILE_DIR / f"{split}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{split}: {len(jobs)} frames -> {stats['tiles']} tiles "
              f"({stats['empty_tiles_kept']} water-only kept of {stats['empty_tiles_seen']}), "
              f"{len(annotations)} boxes ({stats['boxes_clipped']} clipped, "
              f"{stats['boxes_dropped_mostly_outside']} dropped as mostly outside)", flush=True)


if __name__ == "__main__":
    main()
