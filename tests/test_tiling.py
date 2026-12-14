"""Tiled inference tests: tile positions, cross-tile merging, offsets. No model needed (stub detector)."""
from __future__ import annotations

import numpy as np

from gannet.inference import Detection
from gannet.tiling import TiledDetector, ios, merge_across_tiles, tile_origins


def det(box, score=0.9, cls=0):
    return Detection("f", cls, ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"][cls], score, box, "test")


def test_tile_origins_cover_the_frame_with_overlap():
    for length in (3840, 2160, 5456, 1920, 1231):
        o = tile_origins(length)
        assert o[0] == 0 and o[-1] + 1024 == length            # starts at 0, last tile flush with the edge
        assert all(b - a <= 1024 * 0.8 for a, b in zip(o, o[1:]))  # every step leaves >= 20% overlap
    assert tile_origins(933) == [0]                            # smaller than a tile: one tile
    assert len(tile_origins(3840)) * len(tile_origins(2160)) == 15


def test_ios_sees_a_half_box_inside_a_whole_box():
    whole, half = [100, 100, 140, 140], [120, 100, 140, 140]
    assert ios(whole, half) == 1.0
    assert ios([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_a_box_cut_by_a_tile_edge_merges_into_one():
    # tile 0 sees the whole swimmer, tile 1 only its right half (IoU 0.5 would not catch it)
    out = merge_across_tiles([(0, det([100, 100, 140, 140], 0.9)), (1, det([120, 100, 141, 140], 0.6))])
    assert len(out) == 1 and out[0].score == 0.9 and out[0].box_xyxy == [100, 100, 141, 140]


def test_neighbouring_swimmers_stay_separate():
    out = merge_across_tiles([(0, det([100, 100, 120, 120])), (1, det([118, 100, 138, 120]))])
    assert len(out) == 2  # IoS = 0.1


def test_same_tile_and_different_class_are_never_merged():
    same_tile = merge_across_tiles([(0, det([100, 100, 140, 140], 0.9)), (0, det([105, 100, 140, 140], 0.8))])
    assert len(same_tile) == 2
    other_class = merge_across_tiles([(0, det([100, 100, 140, 140], 0.9, 0)), (1, det([100, 100, 140, 140], 0.8, 1))])
    assert len(other_class) == 2


class StubDetector:
    """Reports one swimmer wherever the frame has a white pixel block, in tile coordinates."""
    version = "stub"

    def detect(self, tile, frame_id):
        ys, xs = np.nonzero(tile[:, :, 0] == 255)
        if len(xs) == 0:
            return []
        return [det([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])]


def test_tile_boxes_are_shifted_back_to_frame_pixels_and_merged():
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    frame[1000:1030, 2000:2030] = 255  # one 30 px object in the overlap of several tiles
    out = TiledDetector(StubDetector()).detect(frame, "f")
    assert len(out) == 1
    assert out[0].box_xyxy == [2000, 1000, 2030, 1030]
