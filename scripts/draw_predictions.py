"""Draw a trained run's predictions next to ground truth.

    uv run python scripts/draw_predictions.py experiments/run-000-overfit [--n 6] [--thresh 0.5]

Uses the run's resolved config and final weights, and the images of its test dataset.
Ground truth is thin white; predictions are coloured by class with their scores.
Writes outputs/<run>/predictions/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import DatasetCatalog  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402

from gannet import classes  # noqa: E402
from gannet.datasets import register, register_all  # noqa: E402
from gannet.seadronessee import COCO_DIR  # noqa: E402

COLOURS = [(0, 0, 255), (255, 160, 0), (0, 200, 255), (0, 255, 0), (255, 0, 255)]  # BGR per class id


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(str(args.run_dir / "config.yaml"))
    cfg.MODEL.WEIGHTS = str(args.run_dir / "checkpoints" / "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.thresh

    register_all()
    test_name = cfg.DATASETS.TEST[0]
    subset_json = COCO_DIR / "subsets" / f"{test_name}.json"
    if subset_json.exists():
        register(test_name, subset_json)
    records = DatasetCatalog.get(test_name)
    records = random.Random(args.seed).sample(records, min(args.n, len(records)))

    predictor = DefaultPredictor(cfg)
    out_dir = ROOT / "outputs" / args.run_dir.name / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in records:
        img = cv2.imread(r["file_name"])
        inst = predictor(img)["instances"].to("cpu")
        t = max(2, round(max(img.shape[:2]) / 900))
        for a in r["annotations"]:
            x, y, w, h = a["bbox"]
            cv2.rectangle(img, (round(x), round(y)), (round(x + w), round(y + h)), (255, 255, 255), 1)
        for (x1, y1, x2, y2), c, s in zip(inst.pred_boxes.tensor.tolist(), inst.pred_classes.tolist(),
                                          inst.scores.tolist()):
            cv2.rectangle(img, (round(x1) - 3, round(y1) - 3), (round(x2) + 3, round(y2) + 3), COLOURS[c], t)
            cv2.putText(img, f"{classes.NAMES[c][:6]} {s:.2f}", (round(x1), max(10, round(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, t * 0.4, COLOURS[c], t)
        scale = 1800 / max(img.shape[:2])
        name = f"{r['image_id']}.jpg"
        cv2.imwrite(str(out_dir / name), cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        counts = defaultdict(int)
        for c in inst.pred_classes.tolist():
            counts[classes.NAMES[c]] += 1
        print(f"{name}: {len(r['annotations'])} ground-truth boxes, {len(inst)} predictions >= {args.thresh} {dict(counts)}")
    print(f"Wrote {len(records)} images to {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
