"""Score an exported model on a split through the serving inference code (gannet.inference).

    uv run python scripts/evaluate.py --model-dir models/frcnn-r50-cocostock --run stock --split locked
    uv run python scripts/evaluate.py --model-dir models/<run2-version> --run run-002-tiled --split dev --tiled
    ... --classes swimmer,boat     # matched comparison with the stock model (same classes scored)
    uv run python scripts/evaluate.py --backend torch --run-dir experiments/run-001-resized --split dev

Every image goes through the same Detector.detect() the server uses, so this also checks serving
end to end. Detections (score >= 0.05) are scored with COCOeval. Classes the model can't predict
(a stock COCO model has no jetski, buoy or life-saving class, contracts §6) are left out.

Also reports, at --threshold: recall per class and false alerts per 100 frames, where a detection
is a hit if it matches an unmatched ground-truth box of the same class at IoU >= 0.5 (greedy, by score).

Writes experiments/<run>/eval_<split>.json (committed), outputs/eval/<run>_<split>_detections.json,
and regenerates docs/results.md from every experiments/*/eval_*.json.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gannet import classes  # noqa: E402
from gannet.inference import Detector  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402

IOU_HIT = 0.5
_detector: Detector | None = None
_fog = 0  # synthetic fog level applied to every image (gannet.fog), 0 = none


def _init(model_dir: str, threads: int, tiled: bool, fog: int = 0) -> None:
    global _detector, _fog
    _detector = Detector(model_dir, threads=threads)
    _fog = fog
    _wrap(tiled)


def _wrap(tiled: bool) -> None:
    global _detector
    if tiled:
        from gannet.tiling import TiledDetector
        _detector = TiledDetector(_detector)


def _detect(image: dict) -> tuple[int, list[dict], float]:
    source = IMAGE_ROOT / image["file_name"]
    if _fog:
        from gannet.fog import apply_fog
        from gannet.inference import decode_bgr
        source = apply_fog(decode_bgr(source), _fog)
    t0 = time.perf_counter()
    dets = _detector.detect(source, frame_id=str(image["id"]))
    return image["id"], [d.to_dict() for d in dets], (time.perf_counter() - t0) * 1000


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between XYXY boxes a (N, 4) and b (M, 4)."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def operating_point(gt: COCO, dets: dict[int, list[dict]], class_ids: list[int], threshold: float) -> dict:
    """Recall per class and false alerts per 100 frames at a score threshold."""
    hits, totals, false_alerts = defaultdict(int), defaultdict(int), defaultdict(int)
    for image_id in gt.getImgIds():
        anns = gt.loadAnns(gt.getAnnIds(imgIds=image_id))
        for cid in class_ids:
            coco_id = classes.CLASSES[cid]["coco_category_id"]
            g = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                          for a in anns if a["category_id"] == coco_id]).reshape(-1, 4)
            p = [d for d in dets.get(image_id, []) if d["class_id"] == cid and d["score"] >= threshold]
            totals[cid] += len(g)
            matched = set()
            if len(g) and p:
                m = iou(np.array([d["box_xyxy"] for d in p]), g)
                for i in range(len(p)):  # p is sorted by score
                    cand = [(m[i, j], j) for j in range(len(g)) if j not in matched and m[i, j] >= IOU_HIT]
                    if cand:
                        matched.add(max(cand)[1])
            hits[cid] += len(matched)
            false_alerts[cid] += len(p) - len(matched)
    frames = len(gt.getImgIds())
    return {
        "threshold": threshold,
        "recall": {classes.NAMES[c]: round(hits[c] / totals[c], 4) if totals[c] else None for c in class_ids},
        "false_alerts_per_100_frames": {classes.NAMES[c]: round(100 * false_alerts[c] / frames, 1) for c in class_ids},
        "false_alerts_per_100_frames_all": round(100 * sum(false_alerts.values()) / frames, 1),
    }


def coco_scores(gt: COCO, results: list[dict], class_ids: list[int]) -> dict:
    coco_ids = [classes.CLASSES[c]["coco_category_id"] for c in class_ids]
    with contextlib.redirect_stdout(io.StringIO()) as log:
        dt = gt.loadRes(results) if results else COCO()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.catIds = coco_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]
    # COCOeval reports -1 when there is nothing to score (e.g. no large objects): keep that as None
    out = {n: round(100 * float(v), 2) if v >= 0 else None for n, v in zip(names, ev.stats[:6])}
    prec = ev.eval["precision"]  # [IoU thresholds, recall points, classes, area ranges, max dets]
    for k, cid in enumerate(class_ids):
        p_all, p50 = prec[:, :, k, 0, 2], prec[0, :, k, 0, 2]
        out[f"AP-{classes.NAMES[cid]}"] = round(100 * float(p_all[p_all > -1].mean()), 2) if (p_all > -1).any() else None
        out[f"AP50-{classes.NAMES[cid]}"] = round(100 * float(p50[p50 > -1].mean()), 2) if (p50 > -1).any() else None
    out["cocoeval_summary"] = log.getvalue().strip().splitlines()
    return out


# Text above this marker in results.md is hand-written and kept on regeneration
GENERATED_MARKER = "<!-- generated by scripts/evaluate.py below this line -->"


def write_results_md() -> None:
    rows = []
    for f in sorted((ROOT / "experiments").glob("*/eval_*.json")):
        e = json.loads(f.read_text())
        s, op = e["scores"], e["operating_point"]
        ap = lambda n: f"{s[n]:.1f}" if s.get(n) is not None else "–"
        rec = op["recall"].get("swimmer")
        split = e["split"] + (f" (fog F{e['fog_level']})" if e.get("fog_level") else "")
        rows.append(f"| {e['run']} | `{e['model_version']}` | {split} | {', '.join(e['classes'])} | "
                    f"{ap('AP')} | {ap('AP50')} | {ap('AP_small')} | {ap('AP-swimmer')} | "
                    f"{'–' if rec is None else f'{100 * rec:.1f}'} | {op['false_alerts_per_100_frames_all']} | "
                    f"{op['threshold']} | {e['evaluated_at'][:10]} |")
    path = ROOT / "docs" / "results.md"
    old = path.read_text() if path.exists() else ""
    head = old[:old.index(GENERATED_MARKER)] if GENERATED_MARKER in old else "# Results\n\n"
    text = [head + GENERATED_MARKER, "", "## All evaluations", "",
            "Generated by `scripts/evaluate.py` from `experiments/*/eval_*.json`. Scores are COCO AP (0–100) on "
            "the named split. `locked` is the reporting split (unseen flights); each model is scored on it once. "
            "Recall and false alerts are at the listed score threshold, with a hit meaning IoU >= 0.5 to an "
            "unmatched ground-truth box of the same class. AP_small uses COCO's < 32² px rule at original "
            "resolution.", "",
            "| Run | Model | Split | Classes scored | AP | AP50 | AP_small | Swimmer AP | Swimmer recall % | "
            "False alerts / 100 frames | Threshold | Date |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|", *rows, ""]
    path.write_text("\n".join(text))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["onnx", "torch"], default="onnx",
                   help="onnx: exported model on CPU, as served. torch: a training run on the GPU")
    p.add_argument("--model-dir", type=Path, help="exported model folder (onnx backend)")
    p.add_argument("--run-dir", type=Path, help="training run folder (torch backend)")
    p.add_argument("--checkpoint", default="model_final.pth", help="torch backend: file in <run-dir>/checkpoints/")
    p.add_argument("--min-size", type=int, help="torch backend: override INPUT.MIN_SIZE_TEST")
    p.add_argument("--max-size", type=int, help="torch backend: override INPUT.MAX_SIZE_TEST")
    p.add_argument("--run", help="experiments/<run>/ gets the result (default: the run dir's name)")
    p.add_argument("--split", default="dev", choices=["dev", "locked", "seen_val", "train"])
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2, help="ONNX Runtime threads per worker")
    p.add_argument("--tiled", action="store_true", help="tile each frame and merge across tiles (gannet.tiling)")
    p.add_argument("--classes", help="comma-separated class names to score, e.g. swimmer,boat")
    p.add_argument("--tag", default="", help="suffix for the result file, e.g. _swimmer-boat")
    p.add_argument("--fog", type=int, default=0, choices=[0, 1, 2, 3], help="apply synthetic fog level (gannet.fog)")
    p.add_argument("--reuse", help="rescore saved detections (tag of an earlier run on the same split) "
                                   "instead of running inference, e.g. for a --classes subset")
    p.add_argument("--resume", action="store_true",
                   help="onnx backend: keep frames already in the partial file and do the rest")
    args = p.parse_args()

    if args.backend == "onnx":
        manifest = json.loads((args.model_dir / "manifest.json").read_text())
    else:
        run_name = args.run_dir.name
        weights = args.run_dir / "checkpoints" / args.checkpoint
        manifest = {"model_version": f"{run_name}/{args.checkpoint} (PyTorch)", "sha256": __import__("hashlib").sha256(
            weights.read_bytes()).hexdigest(), "class_map_to_gannet": None}
    args.run = args.run or (args.run_dir.name if args.run_dir else None)
    assert args.run, "give --run"
    cmap = manifest.get("class_map_to_gannet")
    class_ids = sorted(set(cmap.values())) if cmap else list(range(len(classes.NAMES)))
    if args.classes:
        wanted = [classes.NAMES.index(c) for c in args.classes.split(",")]
        assert set(wanted) <= set(class_ids), f"model can't predict all of {args.classes}"
        class_ids = sorted(wanted)
    gt_path = COCO_DIR / f"{args.split}.json"
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    images = gt.loadImgs(gt.getImgIds())

    dets, ms = {}, []
    t0 = time.time()
    global _fog
    _fog = args.fog
    if args.reuse is not None:
        prev = ROOT / "outputs" / "eval" / f"{args.run}_{args.split}{args.reuse}_detections.json"
        class_by_coco = {c["coco_category_id"]: c["id"] for c in classes.CLASSES}
        dets = {im["id"]: [] for im in images}
        for r in json.loads(prev.read_text()):
            x, y, w, h = r["bbox"]
            cid = class_by_coco[r["category_id"]]
            dets[r["image_id"]].append({"frame_id": str(r["image_id"]), "class_id": cid,
                                        "class_name": classes.NAMES[cid], "score": r["score"],
                                        "box_xyxy": [x, y, x + w, y + h]})
        for ds in dets.values():
            ds.sort(key=lambda d: d["score"], reverse=True)
        ms = [0.0]
        prev_eval = json.loads((ROOT / "experiments" / args.run / f"eval_{args.split}{args.reuse}.json").read_text())
        manifest = {"model_version": prev_eval["model_version"], "sha256": prev_eval["model_sha256"]}
        args.tiled, args.backend = prev_eval.get("tiled", False), prev_eval.get("backend", args.backend)
    elif args.backend == "torch":  # one process on the GPU
        global _detector
        from gannet.torch_detector import TorchDetector
        _detector = TorchDetector(args.run_dir / "config.yaml", weights, manifest["model_version"],
                                  args.min_size, args.max_size)
        _wrap(args.tiled)
        for n, image in enumerate(images, 1):
            image_id, d, t = _detect(image)
            dets[image_id], _ = d, ms.append(t)
            if n % 200 == 0:
                print(f"{n}/{len(images)} images, {time.time() - t0:.0f} s", flush=True)
    else:
        # Each frame is appended as it finishes, so an interrupted run (sleep, WSL restart) loses at most
        # the frames in flight; --resume picks up from the file
        partial = ROOT / "outputs" / "eval" / f"{args.run}_{args.split}{args.tag}_partial.jsonl"
        partial.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and partial.exists():
            for line in partial.read_text().splitlines():
                r = json.loads(line)
                dets[r["image_id"]], _ = r["dets"], ms.append(r["ms"])
            print(f"resuming: {len(dets)} frames already done", flush=True)
        else:
            partial.unlink(missing_ok=True)
        todo = [im for im in images if im["id"] not in dets]
        with Pool(args.workers, initializer=_init, initargs=(str(args.model_dir), args.threads, args.tiled, args.fog)) as pool, \
                open(partial, "a") as f:
            for n, (image_id, d, t) in enumerate(pool.imap_unordered(_detect, todo, chunksize=1), 1):
                dets[image_id], _ = d, ms.append(t)
                f.write(json.dumps({"image_id": image_id, "dets": d, "ms": t}) + "\n")
                f.flush()
                if n % 25 == 0:
                    print(f"{len(dets)}/{len(images)} images, {time.time() - t0:.0f} s", flush=True)

    dets = {i: [d for d in ds if d["class_id"] in class_ids] for i, ds in dets.items()}
    results = [{"image_id": i, "category_id": classes.CLASSES[d["class_id"]]["coco_category_id"],
                "bbox": [d["box_xyxy"][0], d["box_xyxy"][1], d["box_xyxy"][2] - d["box_xyxy"][0],
                         d["box_xyxy"][3] - d["box_xyxy"][1]], "score": d["score"]}
               for i, ds in dets.items() for d in ds]
    out_dir = ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.run}_{args.split}{args.tag}_detections.json").write_text(json.dumps(results))

    evaluation = {
        "run": args.run, "model_version": manifest["model_version"], "model_sha256": manifest["sha256"],
        "split": args.split, "images": len(images), "classes": [classes.NAMES[c] for c in class_ids],
        "inference": ("gannet.tiling.TiledDetector over " if args.tiled else "")
                     + ("gannet.inference.Detector (ONNX Runtime, CPU), same as serving" if args.backend == "onnx"
                        else f"gannet.torch_detector.TorchDetector (Detectron2, GPU), test size "
                             f"{args.min_size or 'from config'}/{args.max_size or 'from config'}"),
        "backend": args.backend,
        "tag": args.tag,
        "fog_level": args.fog,
        "tiled": args.tiled,
        "scores": coco_scores(gt, results, class_ids),
        "operating_point": operating_point(gt, dets, class_ids, args.threshold),
        "detections": len(results),
        "latency_ms": None if args.reuse is not None else  # reused detections were not timed
                      {"p50": round(statistics.median(ms)), "p95": round(float(np.percentile(ms, 95))),
                       "note": "GPU, PyTorch; not the serving latency" if args.backend == "torch"
                       else f"{args.workers} workers x {args.threads} threads, shared CPU; not a benchmark"},
        "evaluated_at": datetime.now(ZoneInfo("America/St_Johns")).isoformat(timespec="seconds"),
    }
    run_dir = ROOT / "experiments" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"eval_{args.split}{args.tag}.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    write_results_md()

    s, op = evaluation["scores"], evaluation["operating_point"]
    print(f"\n{args.run} on {args.split} ({len(images)} images, classes {evaluation['classes']}):")
    print({k: v for k, v in s.items() if k != "cocoeval_summary"})
    print(op)


if __name__ == "__main__":
    main()
