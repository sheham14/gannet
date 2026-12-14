"""Step 6 parity check: does the ONNX model give the same detections as PyTorch?

    uv run python scripts/check_parity.py --version frcnn-r50-cocostock

Runs about 40 dev images through PyTorch and ONNX Runtime, both on CPU, with the identical
preprocessed input from gannet/preprocess.py: images across all drones, the busiest frames,
and empty-water crops (the dataset has no empty images). Detections are matched by class and
IoU, not by order. Pass: every detection with score >= 0.3 matched on both sides, boxes within
1 px (model-input pixels) and scores within 0.01.

Also, for information: our fit-and-pad pipeline mapped back to frame pixels vs Detectron2's own
DefaultPredictor, to show the serving preprocessing matches what training uses.
Writes models/<version>/parity.json and drawn examples to outputs/parity/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from detectron2 import model_zoo  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402
from detectron2.structures import Boxes, pairwise_iou  # noqa: E402

from export_onnx import load_model  # noqa: E402
from gannet.preprocess import boxes_to_frame, fit_and_pad  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402
from gannet.stock import STOCK_CONFIG  # noqa: E402

SEED = 42
PER_DRONE, BUSIEST, EMPTY_CROPS = 8, 8, 8
CONFIDENT, IOU_MATCH = 0.3, 0.5
MAX_BOX_DIFF, MAX_SCORE_DIFF = 1.0, 0.01
OUT_DIR = ROOT / "outputs" / "parity"


def tile_around_box(img: np.ndarray, im: dict, boxes: list, size: int) -> np.ndarray:
    """A size x size crop of a frame containing its first box (what a tile model sees)."""
    x, y, w, h = boxes[0] if boxes else (0, 0, 0, 0)
    x0 = int(min(max(0, x + w / 2 - size / 2), max(0, im["width"] - size)))
    y0 = int(min(max(0, y + h / 2 - size / 2), max(0, im["height"] - size)))
    return img[y0:y0 + size, x0:x0 + size].copy()


def pick_images(coco: dict, tile: int | None = None) -> list[tuple[str, np.ndarray, dict | None]]:
    """(label, BGR image, coco image entry or None for crops). With tile, real images become tiles."""
    rng = random.Random(SEED)
    counts = Counter(a["image_id"] for a in coco["annotations"])
    by_drone = defaultdict(list)
    for im in coco["images"]:
        by_drone[im["drone"]].append(im)
    chosen = [im for d in sorted(by_drone) for im in rng.sample(by_drone[d], PER_DRONE)]
    ids = {im["id"] for im in chosen}
    by_id = {im["id"]: im for im in coco["images"]}
    chosen += [by_id[i] for i, _ in counts.most_common(BUSIEST * 2) if i not in ids][:BUSIEST]
    boxes_by_image = defaultdict(list)
    for a in coco["annotations"]:
        boxes_by_image[a["image_id"]].append(a["bbox"])
    picked = []
    for im in chosen:
        img = cv2.imread(str(IMAGE_ROOT / im["file_name"]))
        if tile:
            picked.append((f"{im['id']}_{im['drone']}_tile", tile_around_box(img, im, boxes_by_image[im["id"]], tile), None))
        else:
            picked.append((f"{im['id']}_{im['drone']}", img, im))

    # Empty water: windows (1344x800, or tile-sized) from 4K frames that touch no ground-truth box
    boxes = boxes_by_image
    big = [im for im in coco["images"] if im["width"] >= 3840]
    ch, cw = (tile, tile) if tile else (800, 1344)
    crops = 0
    while crops < EMPTY_CROPS:
        im = rng.choice(big)
        x0, y0 = rng.randrange(0, im["width"] - cw), rng.randrange(0, im["height"] - ch)
        if any(x < x0 + cw + 20 and x + w > x0 - 20 and y < y0 + ch + 20 and y + h > y0 - 20
               for x, y, w, h in boxes[im["id"]]):
            continue
        img = cv2.imread(str(IMAGE_ROOT / im["file_name"]))[y0:y0 + ch, x0:x0 + cw].copy()
        picked.append((f"empty_{im['id']}_{x0}_{y0}", img, None))
        crops += 1
    return picked


def match(a_boxes, a_scores, a_classes, b_boxes, b_scores, b_classes) -> tuple[list, list, list]:
    """Greedy one-to-one match by class and IoU, highest score first. Returns (pairs, unmatched_a, unmatched_b)."""
    pairs, used = [], set()
    iou = pairwise_iou(Boxes(torch.as_tensor(a_boxes)), Boxes(torch.as_tensor(b_boxes))) if len(a_boxes) and len(b_boxes) else None
    for i in np.argsort(-a_scores):
        best, best_j = IOU_MATCH, None
        for j in range(len(b_boxes)):
            if j in used or b_classes[j] != a_classes[i]:
                continue
            if iou[i, j] >= best:
                best, best_j = float(iou[i, j]), j
        if best_j is not None:
            used.add(best_j)
            pairs.append((int(i), best_j))
    matched_a = {i for i, _ in pairs}
    return pairs, [i for i in range(len(a_boxes)) if i not in matched_a], [j for j in range(len(b_boxes)) if j not in used]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    p.add_argument("--weights", help="defaults to the stock model zoo weights")
    p.add_argument("--tile", type=int, help="tile model: feed tile-sized crops instead of whole frames")
    args = p.parse_args()
    model_dir = ROOT / "models" / args.version
    manifest = json.loads((model_dir / "manifest.json").read_text())
    H, W = manifest["input"]["height"], manifest["input"]["width"]
    names = manifest["outputs"]["names"]
    config = manifest["training"]["config"]
    weights = args.weights or model_zoo.get_checkpoint_url(STOCK_CONFIG)

    model, cfg = load_model(config, weights)
    session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    reference = DefaultPredictor(cfg)  # Detectron2's own preprocessing (ResizeShortestEdge)
    coco = json.loads((COCO_DIR / "dev.json").read_text())
    images = pick_images(coco, args.tile)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, t_torch, t_ort = [], [], []
    x0, _ = fit_and_pad(images[0][1], H, W, manifest["input"].get("min_size", 800), manifest["input"].get("max_size", 1333))
    session.run(None, {"image": x0})  # warm-up
    for label, img, im in images:
        x, scale = fit_and_pad(img, H, W, manifest["input"].get("min_size", 800), manifest["input"].get("max_size", 1333))
        t0 = time.perf_counter()
        with torch.no_grad():
            inst = model.inference([{"image": torch.from_numpy(x)}], do_postprocess=False)[0]
        t_torch.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        out = dict(zip(names, session.run(None, {"image": x})))
        t_ort.append(time.perf_counter() - t0)

        tb, ts, tc = inst.pred_boxes.tensor.numpy(), inst.scores.numpy(), inst.pred_classes.numpy()
        ob, os_, oc = out["boxes"], out["scores"], out["classes"]
        pairs, un_t, un_o = match(tb, ts, tc, ob, os_, oc)
        conf_pairs = [(i, j) for i, j in pairs if max(ts[i], os_[j]) >= CONFIDENT]
        row = {
            "image": label, "torch_dets": len(tb), "onnx_dets": len(ob), "matched": len(pairs),
            "unmatched_confident": sum(ts[i] >= CONFIDENT for i in un_t) + sum(os_[j] >= CONFIDENT for j in un_o),
            "unmatched_low": sum(ts[i] < CONFIDENT for i in un_t) + sum(os_[j] < CONFIDENT for j in un_o),
            "max_box_diff_px": float(max((np.abs(tb[i] - ob[j]).max() for i, j in conf_pairs), default=0.0)),
            "max_score_diff": float(max((abs(ts[i] - os_[j]) for i, j in conf_pairs), default=0.0)),
            "confident_dets": int((os_ >= CONFIDENT).sum()),
        }

        # Informational: our pipeline in frame pixels vs DefaultPredictor, confident detections only
        if not label.startswith("empty_"):
            ref = reference(img)["instances"].to("cpu")
            rk = ref.scores >= 0.5
            ok = os_ >= 0.5
            frame_boxes = boxes_to_frame(ob[ok], scale, img.shape[1], img.shape[0])
            fp, fu_r, fu_o = match(ref.pred_boxes.tensor[rk].numpy(), ref.scores[rk].numpy(), ref.pred_classes[rk].numpy(),
                                   frame_boxes, os_[ok], oc[ok])
            row["vs_default_predictor"] = {"reference": int(rk.sum()), "ours": int(ok.sum()), "matched": len(fp)}
            if len(rows) < 2:
                canvas = img.copy()
                for x1, y1, x2, y2 in frame_boxes.round().astype(int):
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 3)
                for x1, y1, x2, y2 in ref.pred_boxes.tensor[rk].numpy().round().astype(int):
                    cv2.rectangle(canvas, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (255, 120, 0), 2)
                s = 1800 / max(canvas.shape[:2])
                cv2.imwrite(str(OUT_DIR / f"{args.version}_{label}.jpg"), cv2.resize(canvas, None, fx=s, fy=s))
        rows.append(row)

    real = [r for r in rows if "vs_default_predictor" in r]
    empty = [r for r in rows if r["image"].startswith("empty")]
    summary = {
        "model_version": args.version,
        "images": len(rows), "empty_crops": len(empty),
        "detections_compared": sum(r["torch_dets"] for r in rows),
        "matched": sum(r["matched"] for r in rows),
        "unmatched_confident": int(sum(r["unmatched_confident"] for r in rows)),
        "unmatched_low": int(sum(r["unmatched_low"] for r in rows)),
        "max_box_diff_px": max(r["max_box_diff_px"] for r in rows),
        "max_score_diff": max(r["max_score_diff"] for r in rows),
        "empty_crop_confident_dets": sum(r["confident_dets"] for r in empty),
        "vs_default_predictor": {k: sum(r["vs_default_predictor"][k] for r in real) for k in ("reference", "ours", "matched")},
        "latency_ms_cpu_mean": {"pytorch": round(1000 * float(np.mean(t_torch)), 1),
                                "onnxruntime": round(1000 * float(np.mean(t_ort)), 1)},
        "criteria": {"confident": CONFIDENT, "iou_match": IOU_MATCH, "max_box_diff_px": MAX_BOX_DIFF,
                     "max_score_diff": MAX_SCORE_DIFF},
    }
    summary["pass"] = (summary["unmatched_confident"] == 0 and summary["max_box_diff_px"] <= MAX_BOX_DIFF
                       and summary["max_score_diff"] <= MAX_SCORE_DIFF)
    (model_dir / "parity.json").write_text(json.dumps({"summary": summary, "per_image": rows}, indent=2, default=float) + "\n")

    for k, v in summary.items():
        print(f"{k:28} {v}")


if __name__ == "__main__":
    main()
