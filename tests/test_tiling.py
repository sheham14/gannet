"""Tiled inference tests: tile positions, cross-tile merging, offsets. No model needed (stub detector)."""
from __future__ import annotations

import numpy as np

from gannet.inference import Detection
from gannet.tiling import TileDetection, TiledDetector, ios, merge_across_tiles, tile_origins, touches_seam


def det(box, score=0.9, cls=0):
    return Detection("f", cls, ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"][cls], score, box, "test")


def item(tile, box, score=0.9, cls=0, at_seam=False):
    return TileDetection(tile, det(box, score, cls), at_seam)


def test_tile_origins_cover_the_frame_with_overlap():
    for length in (3840, 2160, 5456, 1920, 1231):
        o = tile_origins(length)
        assert o[0] == 0 and o[-1] + 1024 == length            # starts at 0, last tile flush with the edge
        assert all(b - a <= 1024 * 0.8 for a, b in zip(o, o[1:]))  # every step leaves >= 20% overlap
    assert tile_origins(933) == [0]                            # smaller than a tile: one tile
    assert len(tile_origins(3840)) * len(tile_origins(2160)) == 15


def test_ios_sees_a_half_box_inside_a_whole_box():
    assert ios([100, 100, 140, 140], [120, 100, 140, 140]) == 1.0
    assert ios([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_seam_means_an_inner_tile_edge_not_the_frame_edge():
    # tile at x0=819 in a 3840-wide frame: its left edge is a seam
    assert touches_seam([1, 50, 30, 80], 819, 0, 1024, 1024, 3840, 2160)
    # tile at x0=0: its left edge is the frame's edge, not a seam
    assert not touches_seam([1, 50, 30, 80], 0, 0, 1024, 1024, 3840, 2160)
    assert not touches_seam([200, 200, 240, 240], 819, 0, 1024, 1024, 3840, 2160)


def test_a_box_cut_by_a_tile_edge_merges_into_one():
    # tile 0 sees the whole swimmer; tile 1 only its right part, cut by its left edge (a seam)
    out = merge_across_tiles([item(0, [100, 100, 140, 140], 0.9), item(1, [120, 100, 141, 140], 0.6, at_seam=True)])
    assert len(out) == 1 and out[0].score == 0.9 and out[0].box_xyxy == [100, 100, 141, 140]


def test_the_same_whole_object_seen_by_two_tiles_merges():
    out = merge_across_tiles([item(0, [100, 100, 140, 140], 0.9), item(1, [101, 100, 140, 141], 0.85)])
    assert len(out) == 1  # IoU ~0.95, no seam needed


def test_two_swimmers_clinging_together_stay_two():
    # a child's box fully inside an adult's (IoS = 1), seen by different tiles, neither cut by a seam
    out = merge_across_tiles([item(0, [100, 100, 140, 140], 0.9), item(1, [110, 110, 125, 125], 0.8)])
    assert len(out) == 2


def test_neighbouring_swimmers_stay_separate():
    out = merge_across_tiles([item(0, [100, 100, 120, 120], at_seam=True), item(1, [118, 100, 138, 120], at_seam=True)])
    assert len(out) == 2  # IoS = 0.1 even at a seam


def test_same_tile_and_different_class_are_never_merged():
    same_tile = merge_across_tiles([item(0, [100, 100, 140, 140], 0.9), item(0, [100, 100, 140, 140], 0.8)])
    assert len(same_tile) == 2
    other_class = merge_across_tiles([item(0, [100, 100, 140, 140], 0.9, 0), item(1, [100, 100, 140, 140], 0.8, 1)])
    assert len(other_class) == 2


class StubDetector:
    """Reports one swimmer wherever the tile has white pixels, in tile coordinates."""
    version = "stub"

    def detect(self, tile, frame_id):
        ys, xs = np.nonzero(tile[:, :, 0] == 255)
        if len(xs) == 0:
            return []
        return [det([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)])]


def test_object_inside_an_overlap_comes_back_once_in_frame_pixels():
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    frame[1000:1030, 2000:2030] = 255  # seen whole by two vertically overlapping tiles
    out = TiledDetector(StubDetector()).detect(frame, "f")
    assert len(out) == 1 and out[0].box_xyxy == [2000, 1000, 2030, 1030]


def test_object_cut_by_a_seam_comes_back_once_and_whole():
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    frame[300:340, 1010:1050] = 255  # straddles x=1024 (right edge of tile x0=0) but inside tile x0=819
    out = TiledDetector(StubDetector()).detect(frame, "f")
    assert len(out) == 1 and out[0].box_xyxy == [1010, 300, 1050, 340]


def test_progress_events_describe_the_pipeline():
    """The live view draws these: one tiles event, one event per tile, then the merge."""
    import numpy as np

    from gannet.inference import Detection
    from gannet.tiling import TiledDetector

    class OneBoxPerTile:
        version = "fake"

        def detect(self, crop, frame_id):
            return [Detection(frame_id, 0, "swimmer", 0.9, [10.0, 10.0, 40.0, 40.0], self.version)]

    events = []
    dets = TiledDetector(OneBoxPerTile()).detect(np.zeros((2160, 3840, 3), np.uint8), "f", on_progress=events.append)
    stages = [e["stage"] for e in events]
    assert stages == ["tiles"] + ["tile"] * 15 + ["merged"]
    assert events[0]["tiles"][0] == [0, 0, 1024, 1024] and events[0]["frame"] == [3840, 2160]
    assert events[1]["boxes"] == [[10, 10, 40, 40, 0.9, 0]]  # tile 0 sits at the origin
    assert events[-1]["before"] == 15 and events[-1]["after"] == len(dets)
    assert len(events[-1]["members"]) == len(events[-1]["boxes"])  # which tile boxes each merged box absorbed
    assert sum(len(m) for m in events[-1]["members"]) == 15 and events[-1]["members"][0][0] == [0, 0]


def test_merge_groups_name_the_absorbed_boxes():
    """A box cut by a seam merges with the whole box in the next tile; a box in another place doesn't."""
    from gannet.tiling import merge_groups

    items = [item(0, [990, 100, 1024, 130], 0.9, at_seam=True), item(1, [990, 100, 1030, 130], 0.8),
             item(1, [2000, 500, 2030, 530], 0.7)]
    groups = merge_groups(items)
    assert [members for _, members in groups] == [[0, 1], [2]]
