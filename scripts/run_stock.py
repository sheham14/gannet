"""Step 5: run the stock COCO Faster R-CNN on a few dev images, at two input sizes.

    uv run python scripts/run_stock.py

Draws ground truth (thin white) and detections with score >= 0.5 (green: person/boat, which map to
Gannet classes; grey: other COCO classes) into outputs/stock/. Prints, per image, how many ground-truth
swimmers and boats were matched at IoU >= 0.5. Six images are a sanity check, not an evaluation.
Uses dev only; locked is reserved for final scores.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectron2.data import MetadataCatalog  # noqa: E402
from detectron2.data.datasets import builtin  # noqa: E402,F401  (registers COCO metadata)
from detectron2.structures import Boxes, pairwise_iou  # noqa: E402

from gannet import classes  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402
from gannet.stock import COCO_TO_GANNET, stock_predictor  # noqa: E402

OUT_DIR = ROOT / "outputs" / "stock"
SEED, PER_DRONE = 42, 2
DRAW_THRESH, IOU_THRESH = 0.5, 0.5
PASSES = {"800": dict(min_size=800, max_size=1333), "1600": dict(min_size=1600, max_size=3000)}
GREEN, GREY, WHITE = (0, 220, 0), (160, 160, 160), (255, 255, 255)


def pick_images(coco: dict) -> list[dict]:
    by_drone = defaultdict(list)
    for im in coco["images"]:
        by_drone[im["drone"]].append(im)
    rng = random.Random(SEED)
    return [im for d in sorted(by_drone) for im in rng.sample(by_drone[d], PER_DRONE)]


def matched(gt: list[list[float]], pred: torch.Tensor) -> int:
    """Ground-truth boxes (XYXY) matched one-to-one by a prediction at IoU >= IOU_THRESH."""
    if not gt or len(pred) == 0:
        return 0
    iou = pairwise_iou(Boxes(torch.tensor(gt)), Boxes(pred))
    hits = 0
    for _ in range(min(iou.shape)):
        best = iou.max()
        if best < IOU_THRESH:
            break
        g, p = divmod(int(iou.argmax()), iou.shape[1])
        iou[g, :], iou[:, p] = -1, -1
        hits += 1
    return hits


def main() -> None:
    coco = json.loads((COCO_DIR / "dev.json").read_text())
    gt_by_image = defaultdict(list)
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt_by_image[a["image_id"]].append((classes.NAME_BY_COCO_ID[a["category_id"]], [x, y, x + w, y + h]))
    images = pick_images(coco)
    coco_names = MetadataCatalog.get("coco_2017_val").thing_classes
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    for pass_name, sizes in PASSES.items():
        predictor = stock_predictor(**sizes)
        predictor(cv2.imread(str(IMAGE_ROOT / images[0]["file_name"])))  # warm-up
        for im in images:
            img = cv2.imread(str(IMAGE_ROOT / im["file_name"]))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            inst = predictor(img)["instances"].to("cpu")
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000

            keep = inst.scores >= DRAW_THRESH
            boxes, labels, scores = inst.pred_boxes.tensor[keep], inst.pred_classes[keep], inst.scores[keep]
            row = {"pass": pass_name, "image_id": im["id"], "drone": im["drone"],
                   "size": f"{im['width']}x{im['height']}", "ms": round(ms), "other_classes": {}}
            for gid, gname in ((0, "swimmer"), (1, "boat")):
                gt = [b for n, b in gt_by_image[im["id"]] if n == gname]
                coco_ids = [c for c, g in COCO_TO_GANNET.items() if g == gid]
                pred = boxes[torch.isin(labels, torch.tensor(coco_ids))]
                row[gname] = {"gt": len(gt), "detected": len(pred), "matched": matched(gt, pred)}
            for c in labels[~torch.isin(labels, torch.tensor(list(COCO_TO_GANNET)))].tolist():
                row["other_classes"][coco_names[c]] = row["other_classes"].get(coco_names[c], 0) + 1
            summary.append(row)

            canvas = img.copy()
            t = max(2, round(max(img.shape[:2]) / 900))
            for _, (x1, y1, x2, y2) in gt_by_image[im["id"]]:
                cv2.rectangle(canvas, (round(x1), round(y1)), (round(x2), round(y2)), WHITE, 1)
            for (x1, y1, x2, y2), c, s in zip(boxes.tolist(), labels.tolist(), scores.tolist()):
                colour = GREEN if c in COCO_TO_GANNET else GREY
                cv2.rectangle(canvas, (round(x1), round(y1)), (round(x2), round(y2)), colour, t)
                cv2.putText(canvas, f"{coco_names[c]} {s:.2f}", (round(x1), max(10, round(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, t * 0.45, colour, t)
            scale = 1800 / max(canvas.shape[:2])
            canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT_DIR / f"{im['id']}_{im['drone']}_{pass_name}.jpg"), canvas,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        del predictor
        torch.cuda.empty_cache()

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{'pass':>5} {'image':>6} {'drone':8} {'size':10} {'ms':>5}  swimmers matched/gt  boats matched/gt  other COCO classes")
    for r in summary:
        print(f"{r['pass']:>5} {r['image_id']:>6} {r['drone']:8} {r['size']:10} {r['ms']:>5}  "
              f"{r['swimmer']['matched']:>5}/{r['swimmer']['gt']:<5}         "
              f"{r['boat']['matched']:>4}/{r['boat']['gt']:<4}       {r['other_classes'] or ''}")
    for p in PASSES:
        rows = [r for r in summary if r["pass"] == p]
        s = [sum(r[k]["matched"] for r in rows) for k in ("swimmer", "boat")]
        g = [sum(r[k]["gt"] for r in rows) for k in ("swimmer", "boat")]
        print(f"short side {p}: swimmers {s[0]}/{g[0]}, boats {s[1]}/{g[1]} matched at IoU >= {IOU_THRESH}, "
              f"score >= {DRAW_THRESH}")


if __name__ == "__main__":
    main()
