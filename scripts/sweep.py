"""Threshold sweep on saved detections (handbook 4.6): pick the operating threshold on dev.

    uv run python scripts/sweep.py --run run-002-tiled --split dev [--tag _1080]

Reads outputs/eval/<run>_<split><tag>_detections.json (written by scripts/evaluate.py) and the split's
ground truth. For each threshold: swimmer recall, swimmer precision, swimmer F2, and false alerts per
100 frames (swimmer and all classes). The operating threshold maximizes swimmer F2 (recall weighted
twice as much as precision: a missed person costs more than an alert to dismiss). Tie-break, fixed on
dev before locked was scored: among thresholds within F2_TIE of the best F2, take the highest, since
equal F2 with fewer alerts means less operator fatigue.
Writes experiments/<run>/sweep_<split><tag>.json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import operating_point  # noqa: E402
from gannet import classes  # noqa: E402
from gannet.seadronessee import COCO_DIR  # noqa: E402

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]  # 0.05 ... 0.90
F2_TIE = 0.005
SWIMMER = classes.NAMES.index("swimmer")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(COCO_DIR / f"{args.split}.json"))
    results = json.loads((ROOT / "outputs" / "eval" / f"{args.run}_{args.split}{args.tag}_detections.json").read_text())
    class_by_coco = {c["coco_category_id"]: c["id"] for c in classes.CLASSES}
    dets: dict[int, list[dict]] = {}
    for r in results:
        x, y, w, h = r["bbox"]
        dets.setdefault(r["image_id"], []).append(
            {"class_id": class_by_coco[r["category_id"]], "score": r["score"], "box_xyxy": [x, y, x + w, y + h]})
    for ds in dets.values():
        ds.sort(key=lambda d: d["score"], reverse=True)
    class_ids = sorted({d["class_id"] for ds in dets.values() for d in ds})
    frames = len(gt.getImgIds())
    n_swimmers = len(gt.getAnnIds(catIds=[classes.CLASSES[SWIMMER]["coco_category_id"]]))

    rows = []
    for t in THRESHOLDS:
        op = operating_point(gt, dets, class_ids, t)
        recall = op["recall"]["swimmer"]
        hits = recall * n_swimmers
        fa = op["false_alerts_per_100_frames"]["swimmer"] * frames / 100
        precision = hits / (hits + fa) if hits + fa else 0.0
        f2 = 5 * precision * recall / (4 * precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "swimmer_recall": round(recall, 4), "swimmer_precision": round(precision, 4),
                     "swimmer_f2": round(f2, 4),
                     "swimmer_false_alerts_per_100": op["false_alerts_per_100_frames"]["swimmer"],
                     "all_false_alerts_per_100": op["false_alerts_per_100_frames_all"],
                     "recall_by_class": op["recall"]})
    top = max(r["swimmer_f2"] for r in rows)
    best = max((r for r in rows if r["swimmer_f2"] >= top - F2_TIE), key=lambda r: r["threshold"])
    out = {"run": args.run, "split": args.split, "tag": args.tag,
           "rule": f"max swimmer F2; ties within {F2_TIE} go to the highest threshold", "max_f2": top,
           "operating_threshold": best["threshold"], "at_operating_threshold": best, "sweep": rows}
    (ROOT / "experiments" / args.run / f"sweep_{args.split}{args.tag}.json").write_text(json.dumps(out, indent=2) + "\n")

    print(f"{'thr':>5} {'recall':>7} {'prec':>6} {'F2':>6} {'swim FA/100':>12} {'all FA/100':>11}")
    for r in rows:
        mark = "  <- operating threshold" if r is best else ""
        print(f"{r['threshold']:>5} {100 * r['swimmer_recall']:>6.1f}% {100 * r['swimmer_precision']:>5.1f}% "
              f"{r['swimmer_f2']:>6.3f} {r['swimmer_false_alerts_per_100']:>12} {r['all_false_alerts_per_100']:>11}{mark}")


if __name__ == "__main__":
    main()
