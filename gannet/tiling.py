"""Tiled inference: run a tile model over a full frame and return full-frame detections.

A frame is cut into TILE x TILE tiles with OVERLAP, using the same rule as training
(scripts/build_tiles.py imports tile_origins from here). Each tile goes through the base detector,
its boxes are shifted by the tile's offset into frame pixels, and duplicates from neighbouring tiles
are merged.

Merging (greedy non-maximum merging, as in SAHI): within one class, take the highest-scoring box;
any box from a *different* tile whose intersection-over-smaller-box (IoS) with it is >= MERGE_IOS
is folded in: the kept box grows to their union and keeps the higher score. IoS rather than IoU,
because an object cut by a tile edge gives a half box from one tile and a whole box from the other:
their IoU is about 0.5 or lower, but the half box lies almost entirely inside the whole one (IoS ~1).
Boxes from the same tile are never merged; the model's own NMS already handled those.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from gannet.inference import Detection, decode_bgr

TILE, OVERLAP = 1024, 0.2
MERGE_IOS = 0.5


def tile_origins(length: int, tile: int = TILE, overlap: float = OVERLAP) -> list[int]:
    """Start offsets along one axis; the last tile is shifted inward to end at the frame edge."""
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    n = math.ceil((length - tile) / step) + 1
    return sorted({min(i * step, length - tile) for i in range(n)})


def ios(a: list[float], b: list[float]) -> float:
    """Intersection over the smaller box's area, for XYXY boxes."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / smaller if smaller > 0 else 0.0


def merge_across_tiles(items: list[tuple[int, Detection]], threshold: float = MERGE_IOS) -> list[Detection]:
    """Greedy merge of (tile index, detection) pairs; see the module docstring."""
    out: list[Detection] = []
    for cls in sorted({d.class_id for _, d in items}):
        pending = sorted((it for it in items if it[1].class_id == cls), key=lambda it: it[1].score, reverse=True)
        while pending:
            tile, keep = pending.pop(0)
            box, tiles = list(keep.box_xyxy), {tile}
            rest = []
            for other_tile, other in pending:
                if other_tile not in tiles and ios(box, other.box_xyxy) >= threshold:
                    box = [min(box[0], other.box_xyxy[0]), min(box[1], other.box_xyxy[1]),
                           max(box[2], other.box_xyxy[2]), max(box[3], other.box_xyxy[3])]
                    tiles.add(other_tile)
                else:
                    rest.append((other_tile, other))
            pending = rest
            out.append(replace(keep, box_xyxy=[round(v, 1) for v in box]))
    out.sort(key=lambda d: d.score, reverse=True)
    return out


class TiledDetector:
    """Wraps a tile detector (anything with .detect(ndarray, frame_id) and .version) for full frames."""

    def __init__(self, base, tile: int = TILE, overlap: float = OVERLAP, merge_ios: float = MERGE_IOS):
        self.base, self.tile, self.overlap, self.merge_ios = base, tile, overlap, merge_ios
        self.version = base.version

    def detect(self, image, frame_id: str) -> list[Detection]:
        bgr = image if isinstance(image, np.ndarray) else decode_bgr(image)
        h, w = bgr.shape[:2]
        items: list[tuple[int, Detection]] = []
        origins = [(x0, y0) for y0 in tile_origins(h, self.tile, self.overlap)
                   for x0 in tile_origins(w, self.tile, self.overlap)]
        for idx, (x0, y0) in enumerate(origins):
            crop = np.ascontiguousarray(bgr[y0:y0 + self.tile, x0:x0 + self.tile])
            for d in self.base.detect(crop, frame_id):
                x1, y1, x2, y2 = d.box_xyxy
                items.append((idx, replace(d, box_xyxy=[x1 + x0, y1 + y0, x2 + x0, y2 + y0])))
        return merge_across_tiles(items, self.merge_ios)
