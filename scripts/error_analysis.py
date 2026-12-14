"""Swimmer error analysis for one scored run: errors, automatic tags, a seeded sample to hand-sort, slices.

    uv run python scripts/error_analysis.py --run run-002-tiled --split locked --threshold 0.40

Reads the saved detections from evaluate.py (outputs/eval/<run>_<split><tag>_detections.json), so no
inference runs. At --threshold, swimmers are matched to ground truth the same way as evaluate.py
(greedy by score, IoU >= 0.5). Every miss and false alert gets automatic tags:

  false alert  dup          overlaps (IoU >= 0.1) a swimmer another detection already found
               loc          overlaps (0.1 <= IoU < 0.5) a swimmer nobody found: box in the wrong place
               other_class  mostly inside (IoS >= 0.5) a box of another class, e.g. a person on a boat
               seam         an edge lies on an inner tile edge (tiled runs)
               background   none of the above: needs eyes (glare, waves, debris, missing label...)
  miss         low_score    a swimmer box at IoU >= 0.5 exists but scored under the threshold
               loc          best swimmer box overlaps 0.1 <= IoU < 0.5
               other_class  a box of another class at IoU >= 0.5 above the threshold
               unseen       no box near it at all

Writes outputs/errors/<run>_<split>/: sheet_misses.jpg, sheet_false_alerts.jpg (crops numbered as in
sample.json) and summary.json (tag counts over all errors, recall by box size and altitude, the same
at a loose IoU of 0.3, and frames whose labels are all shifted). summary.json is also copied to
experiments/<run>/errors_<split>.json.

    uv run python scripts/error_analysis.py --compare stock:0.5,run-001-resized:0.4,run-002-tiled:0.4 \
        --shifted-from run-002-tiled

Post-hoc comparison of several runs on the same saved detections (swimmers): recall and false alerts at
each run's threshold for hit rules IoU 0.1-0.5, with and without the shifted-label frames (found with
--shifted-from's detections, then removed for every run), and recall at equal false-alert rates.
Writes experiments/compare_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gannet import classes  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402
from gannet.tiling import SEAM_PX, TILE, tile_origins  # noqa: E402

IOU_HIT, IOU_NEAR, IOS_INSIDE = 0.5, 0.1, 0.5
CURVE_IOUS = [0.1, 0.2, 0.3, 0.4, 0.5]
EQUAL_FALSE_ALERTS = [50, 100, 150]  # swimmer false alerts per 100 frames
LOOSE_IOU = 0.3  # "the box is on the swimmer": separates finding it from drawing the box like the label
SWIMMER = classes.COCO_ID_BY_NAME["swimmer"]
SIZE_BINS = [(0, 16, "< 16 px"), (16, 32, "16–32 px"), (32, 96, "32–96 px"), (96, 1e9, "> 96 px")]
ALT_BINS = [(0, 20, "< 20 m"), (20, 35, "20–35 m"), (35, 50, "35–50 m"), (50, 1e9, ">= 50 m")]
CELL, COLS = 300, 5


def xyxy(b: list[float]) -> list[float]:
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ios(a: list[float], b: list[float]) -> float:
    """Intersection over the area of a (how much of a lies inside b)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if area > 0 else 0.0


def on_seam(box: list[float], frame_w: int, frame_h: int) -> bool:
    """Does an edge of a frame-pixel box lie on an inner tile edge?"""
    xs = {e for x0 in tile_origins(frame_w) for e in (x0, x0 + TILE)} - {0, frame_w}
    ys = {e for y0 in tile_origins(frame_h) for e in (y0, y0 + TILE)} - {0, frame_h}
    return (any(abs(box[0] - e) <= SEAM_PX or abs(box[2] - e) <= SEAM_PX for e in xs)
            or any(abs(box[1] - e) <= SEAM_PX or abs(box[3] - e) <= SEAM_PX for e in ys))


def bin_of(value: float | None, bins: list[tuple]) -> str:
    if value is None:
        return "unknown"
    return next(label for lo, hi, label in bins if lo <= value < hi)


def analyse(gt: COCO, dets: dict[int, list[dict]], threshold: float, tiled: bool,
            iou_hit: float = IOU_HIT) -> tuple[list, list, list]:
    """Returns (swimmer ground truths with hit flag, misses, false alerts), each a list of dicts."""
    truths, misses, false_alerts = [], [], []
    for image_id in gt.getImgIds():
        image = gt.loadImgs(image_id)[0]
        anns = gt.loadAnns(gt.getAnnIds(imgIds=image_id))
        g = [xyxy(a["bbox"]) for a in anns if a["category_id"] == SWIMMER]
        others = [xyxy(a["bbox"]) for a in anns if a["category_id"] != SWIMMER]
        all_d = sorted(dets.get(image_id, []), key=lambda d: -d["score"])
        p = [d for d in all_d if d["category_id"] == SWIMMER and d["score"] >= threshold]
        p_low = [d for d in all_d if d["category_id"] == SWIMMER and d["score"] < threshold]
        p_other = [d for d in all_d if d["category_id"] != SWIMMER and d["score"] >= threshold]

        matched, hit_by = set(), {}
        for i, d in enumerate(p):
            cand = [(iou(xyxy(d["bbox"]), gb), j) for j, gb in enumerate(g) if j not in matched]
            cand = [c for c in cand if c[0] >= iou_hit]
            if cand:
                j = max(cand)[1]
                matched.add(j)
                hit_by[i] = j

        base = {"image_id": image_id, "file_name": image["file_name"], "altitude_m": image.get("altitude_m")}
        for j, gb in enumerate(g):
            side = float(np.sqrt((gb[2] - gb[0]) * (gb[3] - gb[1])))
            truths.append({**base, "box": gb, "size_px": side, "hit": j in matched})
            if j in matched:
                continue
            best_hit = max((iou(xyxy(d["bbox"]), gb) for d in p), default=0.0)
            low = [d["score"] for d in p_low if iou(xyxy(d["bbox"]), gb) >= iou_hit]
            tags = []
            if low:
                tags.append("low_score")
            if IOU_NEAR <= best_hit < iou_hit:
                tags.append("loc")
            if any(iou(xyxy(d["bbox"]), gb) >= iou_hit for d in p_other):
                tags.append("other_class")
            misses.append({**base, "box": gb, "size_px": side, "tags": tags or ["unseen"],
                           "best_low_score": round(max(low), 3) if low else None})

        for i, d in enumerate(p):
            if i in hit_by:
                continue
            b = xyxy(d["bbox"])
            near = [(iou(b, gb), j) for j, gb in enumerate(g) if iou(b, gb) >= IOU_NEAR]
            tags = []
            if any(j in matched for _, j in near):
                tags.append("dup")
            elif near:
                tags.append("loc")
            if any(ios(b, ob) >= IOS_INSIDE for ob in others):
                tags.append("other_class")
            if tiled and on_seam(b, image["width"], image["height"]):
                tags.append("seam")
            false_alerts.append({**base, "box": b, "score": round(d["score"], 3), "tags": tags or ["background"]})
    return truths, misses, false_alerts


def shifted_frames(gt: COCO, dets: dict[int, list[dict]], threshold: float) -> list[int]:
    """Frames whose labels all sit offset from the detections by the same vector (a labelling error).

    For each ground-truth box, take the offset to the nearest same-class detection above threshold.
    A frame counts when it has >= 3 such offsets, their median is longer than 0.6 x the median box
    side, and they agree (median distance from that median < 0.35 x its length).
    """
    frames = []
    for image_id in gt.getImgIds():
        offsets, sides = [], []
        for a in gt.loadAnns(gt.getAnnIds(imgIds=image_id)):
            x, y, w, h = a["bbox"]
            centres = [np.array([d["bbox"][0] + d["bbox"][2] / 2 - x - w / 2, d["bbox"][1] + d["bbox"][3] / 2 - y - h / 2])
                       for d in dets.get(image_id, []) if d["category_id"] == a["category_id"] and d["score"] >= threshold]
            if centres:
                o = min(centres, key=lambda v: np.hypot(*v))
                if np.hypot(*o) < 4 * max(w, h):
                    offsets.append(o)
                    sides.append(max(w, h))
        if len(offsets) >= 3:
            o = np.array(offsets)
            med = np.median(o, axis=0)
            spread = np.median(np.hypot(*(o - med).T))
            if np.hypot(*med) > 0.6 * np.median(sides) and spread < 0.35 * np.hypot(*med):
                frames.append(image_id)
    return frames


def recall_table(truths: list[dict], key: str, bins: list[tuple]) -> dict:
    groups = defaultdict(lambda: [0, 0])
    for t in truths:
        g = groups[bin_of(t[key], bins)]
        g[0] += t["hit"]
        g[1] += 1
    order = [label for *_, label in bins] + ["unknown"]
    return {k: {"swimmers": groups[k][1], "found": groups[k][0], "recall": round(groups[k][0] / groups[k][1], 3)}
            for k in order if groups[k][1]}


def crop(item: dict, gt: COCO, dets: dict[int, list[dict]], threshold: float, n: int, caption: str) -> np.ndarray:
    """Context crop around the error: ground truth green, detections above threshold red, the error yellow."""
    img = cv2.imread(str(IMAGE_ROOT / item["file_name"]))
    x1, y1, x2, y2 = item["box"]
    half = max(128, 2 * max(x2 - x1, y2 - y1))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
    X2, Y2 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
    out = img[Y1:Y2, X1:X2].copy()

    def draw(b, colour, width):
        cv2.rectangle(out, (int(b[0] - X1), int(b[1] - Y1)), (int(b[2] - X1), int(b[3] - Y1)), colour, width)

    for a in gt.loadAnns(gt.getAnnIds(imgIds=item["image_id"])):
        draw(xyxy(a["bbox"]), (0, 200, 0), 2)
    for d in dets.get(item["image_id"], []):
        if d["score"] >= threshold:
            draw(xyxy(d["bbox"]), (0, 0, 230), 1)
    pad = max(3, int(half / 40))
    draw([x1 - pad, y1 - pad, x2 + pad, y2 + pad], (0, 230, 255), max(1, int(half / 100)))
    side = max(out.shape[:2])
    out = cv2.copyMakeBorder(out, 0, side - out.shape[0], 0, side - out.shape[1], cv2.BORDER_CONSTANT)
    out = cv2.resize(out, (CELL, CELL), interpolation=cv2.INTER_AREA if side > CELL else cv2.INTER_CUBIC)
    cv2.rectangle(out, (0, 0), (CELL, 22), (0, 0, 0), -1)
    cv2.putText(out, f"#{n} {caption}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def sheet(cells: list[np.ndarray]) -> np.ndarray:
    rows = [np.hstack(cells[i:i + COLS] + [np.zeros_like(cells[0])] * (COLS - len(cells[i:i + COLS])))
            for i in range(0, len(cells), COLS)]
    return np.vstack(rows)


def load_detections(run: str, split: str, tag: str = "") -> dict[int, list[dict]]:
    dets = defaultdict(list)
    for r in json.loads((ROOT / "outputs" / "eval" / f"{run}_{split}{tag}_detections.json").read_text()):
        dets[r["image_id"]].append(r)
    return dets


def rates(truths: list[dict], false_alerts: list[dict], frames: int, drop: set[int] = frozenset()) -> dict:
    t = [x for x in truths if x["image_id"] not in drop]
    f = [x for x in false_alerts if x["image_id"] not in drop]
    return {"recall": round(sum(x["hit"] for x in t) / len(t), 3),
            "false_alerts_per_100_frames": round(100 * len(f) / (frames - len(drop)), 1)}


def compare(gt: COCO, runs: list[tuple[str, float]], shifted_from: str, split: str) -> dict:
    frames = len(gt.getImgIds())
    shifted = set(shifted_frames(gt, load_detections(shifted_from, split), dict(runs)[shifted_from]))
    out = {"split": split, "post_hoc": "computed after locked was scored; not used for any choice",
           "shifted_frames": {"found_with": shifted_from, "count": len(shifted)}, "runs": {}}
    for run, threshold in runs:
        dets = load_detections(run, split)
        curve = {}
        for hit in CURVE_IOUS:
            t, _, f = analyse(gt, dets, threshold, False, iou_hit=hit)
            curve[str(hit)] = {"all_frames": rates(t, f, frames), "without_shifted": rates(t, f, frames, shifted)}
        sweep = []
        for th in np.arange(0.05, 1.0, 0.01):
            t, _, f = analyse(gt, dets, float(th), False)
            sweep.append((round(float(th), 2), rates(t, f, frames)))
        equal = {}
        for budget in EQUAL_FALSE_ALERTS:
            ok = [(r["recall"], th) for th, r in sweep if r["false_alerts_per_100_frames"] <= budget]
            equal[str(budget)] = {"recall": max(ok)[0], "threshold": max(ok)[1]} if ok else None
        out["runs"][run] = {"threshold": threshold, "iou_curve": curve, "recall_at_equal_false_alerts": equal}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run")
    p.add_argument("--compare", help="run:threshold,... for the post-hoc comparison")
    p.add_argument("--shifted-from", default="run-002-tiled")
    p.add_argument("--split", default="locked")
    p.add_argument("--tag", default="", help="tag of the saved detections, e.g. _it9000")
    p.add_argument("--threshold", type=float)
    p.add_argument("--sample", type=int, default=25, help="misses and false alerts each")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()
    if args.compare:
        runs = [(r, float(t)) for r, t in (x.split(":") for x in args.compare.split(","))]
        result = compare(COCO(str(COCO_DIR / f"{args.split}.json")), runs, args.shifted_from, args.split)
        (ROOT / "experiments" / f"compare_{args.split}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    if not (args.run and args.threshold is not None):
        p.error("give --run and --threshold, or --compare")

    eval_json = json.loads((ROOT / "experiments" / args.run / f"eval_{args.split}{args.tag}.json").read_text())
    gt = COCO(str(COCO_DIR / f"{args.split}.json"))
    dets = load_detections(args.run, args.split, args.tag)

    tiled = eval_json.get("tiled", False)
    truths, misses, false_alerts = analyse(gt, dets, args.threshold, tiled)
    shifted = set(shifted_frames(gt, dets, args.threshold))
    for it in misses + false_alerts:
        it["in_shifted_frame"] = it["image_id"] in shifted
    loose_truths, _, loose_false = analyse(gt, dets, args.threshold, tiled, iou_hit=LOOSE_IOU)
    frames = len(gt.getImgIds())
    rng = random.Random(args.seed)
    sample_m = rng.sample(misses, min(args.sample, len(misses)))
    sample_f = rng.sample(false_alerts, min(args.sample, len(false_alerts)))

    out = ROOT / "outputs" / "errors" / f"{args.run}_{args.split}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    for name, items, caption in [
        ("misses", sample_m, lambda m: f"{m['size_px']:.0f}px {'/'.join(m['tags'])}"),
        ("false_alerts", sample_f, lambda f: f"{f['score']:.2f} {'/'.join(f['tags'])}"),
    ]:
        cells = [crop(it, gt, dets, args.threshold, n, caption(it)) for n, it in enumerate(items, 1)]
        cv2.imwrite(str(out / f"sheet_{name}.jpg"), sheet(cells), [cv2.IMWRITE_JPEG_QUALITY, 88])

    tag_counts = lambda items: dict(Counter(t for it in items for t in it["tags"]).most_common())
    summary = {
        "run": args.run, "split": args.split, "threshold": args.threshold,
        "swimmers": len(truths), "found": sum(t["hit"] for t in truths),
        "misses": len(misses), "false_alerts": len(false_alerts),
        "miss_tags": tag_counts(misses), "false_alert_tags": tag_counts(false_alerts),
        "recall_by_size": recall_table(truths, "size_px", SIZE_BINS),
        "recall_by_altitude": recall_table(truths, "altitude_m", ALT_BINS),
        "false_alerts_per_100_frames": round(100 * len(false_alerts) / frames, 1),
        "loose_match": {
            "iou": LOOSE_IOU,
            "recall": round(sum(t["hit"] for t in loose_truths) / len(loose_truths), 3),
            "false_alerts_per_100_frames": round(100 * len(loose_false) / frames, 1),
            "recall_by_altitude": recall_table(loose_truths, "altitude_m", ALT_BINS),
        },
        "shifted_frames": {
            "count": len(shifted), "image_ids": sorted(shifted),
            "swimmer_labels": sum(1 for t in truths if t["image_id"] in shifted),
            "recall_without": round(np.mean([t["hit"] for t in truths if t["image_id"] not in shifted]), 3),
            "false_alerts_per_100_frames_without":
                round(100 * sum(f["image_id"] not in shifted for f in false_alerts) / (frames - len(shifted)), 1),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ROOT / "experiments" / args.run / f"errors_{args.split}{args.tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "sample.json").write_text(json.dumps({"misses": sample_m, "false_alerts": sample_f}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"sheets and sample in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
