"""Tiled inference: run a tile model over a full frame and return full-frame detections.

A frame is cut into TILE x TILE tiles with OVERLAP, using the same rule as training
(scripts/build_tiles.py imports tile_origins from here). Each tile goes through the base detector,
its boxes are shifted by the tile's offset into frame pixels, and duplicates from neighbouring tiles
are merged.

Merging (greedy, within one class, highest score first): a box from a *different* tile is folded
into the kept box, which grows to their union and keeps the higher score, when either
- IoU >= MERGE_IOU: the same whole object seen by two tiles (it sat inside their overlap), or
- IoS >= MERGE_IOS and one of the two boxes touches a seam (an inner tile edge, not the frame's
  outer edge): an object cut by a tile edge gives a half box inside a whole one, with low IoU but
  intersection-over-smaller-box near 1.
Requiring the seam for the IoS case keeps two real objects apart when one box lies inside another
(e.g. a parent holding a child): neither box was cut by a tile edge, so they aren't merged.
Boxes from the same tile are never merged; the model's own NMS already handled those.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from gannet.inference import Detection, Detector, decode_bgr

TILE, OVERLAP = 1024, 0.2
MERGE_IOU, MERGE_IOS = 0.5, 0.5
SEAM_PX = 4  # a box within this many pixels of an inner tile edge counts as cut by it
EVENT_MIN_SCORE = 0.25  # progress events carry only boxes worth drawing; counts include everything >= 0.05


class TileDetection(NamedTuple):
    tile: int            # index of the tile it came from
    det: Detection       # box already in frame pixels
    at_seam: bool        # box touches an inner edge of its tile


def tile_origins(length: int, tile: int = TILE, overlap: float = OVERLAP) -> list[int]:
    """Start offsets along one axis; the last tile is shifted inward to end at the frame edge."""
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    n = math.ceil((length - tile) / step) + 1
    return sorted({min(i * step, length - tile) for i in range(n)})


def _intersection(a: list[float], b: list[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return iw * ih if iw > 0 and ih > 0 else 0.0


def _area(a: list[float]) -> float:
    return (a[2] - a[0]) * (a[3] - a[1])


def iou(a: list[float], b: list[float]) -> float:
    inter = _intersection(a, b)
    return inter / (_area(a) + _area(b) - inter) if inter else 0.0


def ios(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box's area, for XYXY boxes."""
    inter, smaller = _intersection(a, b), min(_area(a), _area(b))
    return inter / smaller if inter and smaller > 0 else 0.0


def touches_seam(box: list[float], x0: int, y0: int, tw: int, th: int, frame_w: int, frame_h: int) -> bool:
    """Does a box (tile pixels) touch an edge of its tile that lies inside the frame?"""
    x1, y1, x2, y2 = box
    return ((x0 > 0 and x1 <= SEAM_PX) or (y0 > 0 and y1 <= SEAM_PX)
            or (x0 + tw < frame_w and x2 >= tw - SEAM_PX) or (y0 + th < frame_h and y2 >= th - SEAM_PX))


def merge_groups(items: list[TileDetection]) -> list[tuple[Detection, list[int]]]:
    """Greedy cross-tile merge (see the module docstring): each merged detection with the indices of the items
    it absorbed, highest score first. The first index is the item whose score and class it keeps."""
    out: list[tuple[Detection, list[int]]] = []
    for cls in sorted({it.det.class_id for it in items}):
        pending = sorted((i for i, it in enumerate(items) if it.det.class_id == cls),
                         key=lambda i: items[i].det.score, reverse=True)
        while pending:
            first = items[pending[0]]
            members = [pending.pop(0)]
            box, tiles, at_seam = list(first.det.box_xyxy), {first.tile}, first.at_seam
            rest = []
            for i in pending:
                other, b = items[i], items[i].det.box_xyxy
                same_object = iou(box, b) >= MERGE_IOU or ((at_seam or other.at_seam) and ios(box, b) >= MERGE_IOS)
                if other.tile not in tiles and same_object:
                    box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
                    tiles.add(other.tile)
                    at_seam = at_seam or other.at_seam
                    members.append(i)
                else:
                    rest.append(i)
            pending = rest
            out.append((replace(first.det, box_xyxy=[round(v, 1) for v in box]), members))
    out.sort(key=lambda g: g[0].score, reverse=True)
    return out


def merge_across_tiles(items: list[TileDetection]) -> list[Detection]:
    return [det for det, _ in merge_groups(items)]


class TiledDetector:
    """Wraps a tile detector (anything with .detect(ndarray, frame_id) and .version) for full frames."""

    def __init__(self, base, tile: int = TILE, overlap: float = OVERLAP):
        self.base, self.tile, self.overlap = base, tile, overlap
        self.version = base.version

    def detect(self, image, frame_id: str, on_progress: Callable[[dict], None] | None = None) -> list[Detection]:
        """on_progress, if given, receives one event per pipeline step (the live view in the web app draws them):
        {"stage": "tiles", ...} once, {"stage": "tile", ...} after each tile, {"stage": "merged", ...} at the end.
        Boxes in events are [x1, y1, x2, y2, score, class_id] in frame pixels. The merged event's "members" gives,
        per merged box, the [tile, k] of each tile box it absorbed (k indexes that tile event's boxes)."""
        emit = on_progress or (lambda event: None)
        bgr = image if isinstance(image, np.ndarray) else decode_bgr(image)
        h, w = bgr.shape[:2]
        items: list[TileDetection] = []
        shown: list[list[int] | None] = []  # per item: [tile, k] if its box was sent in the tile event
        origins = [(x0, y0) for y0 in tile_origins(h, self.tile, self.overlap)
                   for x0 in tile_origins(w, self.tile, self.overlap)]
        emit({"stage": "tiles", "frame": [w, h], "tile": self.tile, "overlap": self.overlap,
              "tiles": [[x0, y0, min(self.tile, w - x0), min(self.tile, h - y0)] for x0, y0 in origins]})
        for idx, (x0, y0) in enumerate(origins):
            t0 = time.perf_counter()
            crop = np.ascontiguousarray(bgr[y0:y0 + self.tile, x0:x0 + self.tile])
            th, tw = crop.shape[:2]
            found = []
            for d in self.base.detect(crop, frame_id):
                x1, y1, x2, y2 = d.box_xyxy
                found.append(TileDetection(idx, replace(d, box_xyxy=[x1 + x0, y1 + y0, x2 + x0, y2 + y0]),
                                           touches_seam(d.box_xyxy, x0, y0, tw, th, w, h)))
            items += found
            sent = [t for t in found if t.det.score >= EVENT_MIN_SCORE]
            k = iter(range(len(sent)))
            shown += [[idx, next(k)] if t.det.score >= EVENT_MIN_SCORE else None for t in found]
            emit({"stage": "tile", "idx": idx, "ms": round((time.perf_counter() - t0) * 1000),
                  "count": len(found), "boxes": [_compact(t.det) for t in sent]})
        groups = merge_groups(items)
        drawn = [(det, members) for det, members in groups if det.score >= EVENT_MIN_SCORE]
        emit({"stage": "merged", "before": len(items), "after": len(groups),
              "boxes": [_compact(det) for det, _ in drawn],
              "members": [[shown[i] for i in members if shown[i] is not None] for _, members in drawn]})
        return [det for det, _ in groups]


def _compact(d: Detection) -> list:
    return [*(round(v) for v in d.box_xyxy), round(d.score, 3), d.class_id]


def load_detector(model_dir, threads: int | None = None):
    """The detector a model's manifest describes: tiled if it has a `tiling` entry (contracts §5)."""
    base = Detector(model_dir, threads)
    tiling = base.manifest.get("tiling")
    return TiledDetector(base, tiling["tile"], tiling["overlap"]) if tiling else base
