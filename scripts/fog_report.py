"""Fog experiment report (Step 17, handbook 4.10): run 2 on the locked set at fog F0 to F3.

    uv run python scripts/fog_report.py

Reads experiments/run-002-tiled/eval_locked.json (F0) and eval_locked_fog{1,2,3}.json with their saved
detections (scripts/evaluate.py --fog N); no new inference. Writes experiments/run-002-tiled/fog_locked.json
(scores per level and drops relative to F0) and docs/img/fog/: two example frames at every level, picked as the
frames from two different videos where heavy fog loses the most swimmers that clear weather boxes. Each example
is one fixed crop around those swimmers, with the model's boxes at the operating threshold.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import error_analysis as ea  # noqa: E402
from gannet import classes  # noqa: E402
from gannet.fog import FOG_LEVELS, apply_fog  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402

RUN, THRESHOLD = "run-002-tiled", 0.40
EXAMPLE_IOU = 0.3  # examples count a swimmer as found if a box is on it, so they show fog hiding swimmers, not box drift
EVALS = {0: "", 1: "_fog1", 2: "_fog2", 3: "_fog3"}
CROP_W, CROP_H, OUT_W = 1280, 720, 640  # crop in frame pixels, saved at half size
BGR = {"swimmer": (59, 59, 255), "boat": (255, 167, 59), "jetski": (49, 197, 255),
       "life_saving_appliances": (88, 208, 52), "buoy": (255, 91, 224)}  # web/src/classes.ts colours


def scores(level: int) -> dict:
    e = json.loads((ROOT / "experiments" / RUN / f"eval_locked{EVALS[level]}.json").read_text())
    s, op = e["scores"], e["operating_point"]
    return {"level": level, "transmission": FOG_LEVELS[level], "ap": s["AP"], "ap50": s["AP50"],
            "swimmer_ap50": s["AP50-swimmer"], "boat_ap50": s["AP50-boat"],
            "swimmer_recall": op["recall"]["swimmer"],
            "false_swimmer_alerts_per_100": op["false_alerts_per_100_frames"]["swimmer"],
            "false_alerts_per_100_all": op["false_alerts_per_100_frames_all"]}


def pick_examples(gt: COCO, dets: dict[int, dict]) -> list[dict]:
    """Frames (16:9, two different videos) where F3 loses the most swimmers that F0 boxes (IoU >= EXAMPLE_IOU),
    with a crop around them."""
    found = {lvl: {} for lvl in EVALS}
    for lvl in EVALS:
        truths, _, _ = ea.analyse(gt, dets[lvl], THRESHOLD, False, iou_hit=EXAMPLE_IOU)
        for t in truths:
            found[lvl].setdefault(t["image_id"], []).append(t)
    lost = Counter()
    for image_id, ts in found[0].items():
        lost[image_id] = sum(a["hit"] and not b["hit"] for a, b in zip(ts, found[3][image_id]))
    picked, sources = [], set()
    for image_id, n in lost.most_common():
        image = gt.loadImgs(image_id)[0]
        if image["width"] != 3840 or image["source"] in sources or n < 2:
            continue
        lost_boxes = [a["box"] for a, b in zip(found[0][image_id], found[3][image_id]) if a["hit"] and not b["hit"]]
        cx = float(np.median([(b[0] + b[2]) / 2 for b in lost_boxes]))
        cy = float(np.median([(b[1] + b[3]) / 2 for b in lost_boxes]))
        x0 = int(min(max(cx - CROP_W / 2, 0), image["width"] - CROP_W))
        y0 = int(min(max(cy - CROP_H / 2, 0), image["height"] - CROP_H))
        inside = lambda b: x0 <= (b[0] + b[2]) / 2 < x0 + CROP_W and y0 <= (b[1] + b[3]) / 2 < y0 + CROP_H
        picked.append({"image_id": image_id, "file": image["file_name"], "source": image["source"],
                       "crop": [x0, y0, CROP_W, CROP_H],
                       "swimmers_in_crop": sum(inside(t["box"]) for t in found[0][image_id]),
                       "found_in_crop": {str(lvl): sum(t["hit"] and inside(t["box"]) for t in found[lvl][image_id])
                                         for lvl in EVALS}})
        sources.add(image["source"])
        if len(picked) == 2:
            break
    return picked


def render(example: dict, level: int, dets: dict[int, dict], out: Path) -> None:
    x0, y0, w, h = example["crop"]
    img = apply_fog(cv2.imread(str(IMAGE_ROOT / example["file"]))[y0:y0 + h, x0:x0 + w], level)
    for d in dets[level].get(example["image_id"], []):
        if d["score"] < THRESHOLD:
            continue
        bx, by, bw, bh = d["bbox"]
        colour = BGR[classes.NAME_BY_COCO_ID[d["category_id"]]]
        pad = 6
        cv2.rectangle(img, (int(bx - x0 - pad), int(by - y0 - pad)), (int(bx + bw - x0 + pad), int(by + bh - y0 + pad)),
                      colour, 4)
    img = cv2.resize(img, (OUT_W, OUT_W * h // w), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 82])


def main() -> None:
    gt = COCO(str(COCO_DIR / "locked.json"))
    dets = {lvl: ea.load_detections(RUN, "locked", tag) for lvl, tag in EVALS.items()}
    levels = [scores(lvl) for lvl in EVALS]
    base = levels[0]
    for lv in levels:
        lv["drop"] = {k: round(lv[k] - base[k], 4 if k == "swimmer_recall" else 2)
                      for k in ("ap50", "swimmer_ap50", "boat_ap50", "swimmer_recall", "false_swimmer_alerts_per_100")}

    examples = pick_examples(gt, dets)
    img_dir = ROOT / "docs" / "img" / "fog"
    img_dir.mkdir(parents=True, exist_ok=True)
    for ex in examples:
        ex["images"] = {}
        for lvl in EVALS:
            name = f"{ex['image_id']}_F{lvl}.jpg"
            render(ex, lvl, dets, img_dir / name)
            ex["images"][str(lvl)] = f"img/fog/{name}"

    out = {"run": RUN, "split": "locked", "threshold": THRESHOLD, "example_iou": EXAMPLE_IOU,
           "fog": "I = J*t + A*(1-t), one constant transmission t per level, A = (215, 215, 215); deterministic",
           "levels": levels, "examples": examples}
    (ROOT / "experiments" / RUN / "fog_locked.json").write_text(json.dumps(out, indent=2) + "\n")
    for lv in levels:
        print(f"F{lv['level']} t={lv['transmission']}: AP50 {lv['ap50']:.1f} ({lv['drop']['ap50']:+.1f}), swimmer AP50 "
              f"{lv['swimmer_ap50']:.1f} ({lv['drop']['swimmer_ap50']:+.1f}), recall {100 * lv['swimmer_recall']:.1f}% "
              f"({100 * lv['drop']['swimmer_recall']:+.1f}), false swimmer /100 {lv['false_swimmer_alerts_per_100']}")
    for ex in examples:
        print(ex["image_id"], ex["source"], ex["crop"], "found in crop by level:", ex["found_in_crop"],
              "of", ex["swimmers_in_crop"])


if __name__ == "__main__":
    main()
