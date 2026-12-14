"""Assemble the Model Intelligence page's data for one exported model from committed result files.

    uv run python scripts/build_model_card.py [model_version]     (default: frcnn-r50-tiled-20261213)

Reads the model manifest, docs/results.json and experiments/*.json (no new computation), writes
serving/model_cards/<model_version>.json (served at /api/model/card) and copies the error gallery
and fog examples to web/public/gallery/ and web/public/fog/. Rerun after any of those files change.
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
GALLERY = [  # docs/img/errors/<file>, caption
    ("shifted-labels.jpg", "Every label (green) in this frame sits about 55 px below its swimmer; the model (red) is on the people"),
    ("box-extent.jpg", "Right swimmer, but the label is twice as wide: IoU 0.44 counts as a miss and a false alert"),
    ("two-in-one.jpg", "Two swimmers close together get one box"),
    ("buoy.jpg", "A red buoy called a swimmer"),
    ("sailboat.jpg", "A distant sailboat called a swimmer"),
    ("true-miss.jpg", "The one genuine miss in the sample: a faint swimmer, legs only"),
]
ROWS = [  # name, eval file (locked, swimmer + boat)
    ("Stock COCO", "stock/eval_locked.json"),
    ("Run 1, resized", "run-001-resized/eval_locked_swimmer-boat.json"),
    ("Run 2, tiled", "run-002-tiled/eval_locked_swimmer-boat.json"),
]


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def main() -> None:
    version = sys.argv[1] if len(sys.argv) > 1 else "frcnn-r50-tiled-20261213"
    manifest = load(f"models/{version}/manifest.json")
    results = load("docs/results.json")
    sweep = load("experiments/run-002-tiled/sweep_dev_it9000.json")
    compare = load("experiments/compare_locked.json")
    errors = load("experiments/run-002-tiled/errors_locked.json")
    handsort = load("experiments/run-002-tiled/errors_locked_handsort.json")
    parity = load(f"models/{version}/parity.json")["summary"]
    fog = load("experiments/run-002-tiled/fog_locked.json")

    rows = []
    for name, rel in ROWS:
        e = load(f"experiments/{rel}")
        s, op = e["scores"], e["operating_point"]
        rows.append({"name": name, "model": e["model_version"], "ap50": s["AP50"], "swimmer_ap50": s["AP50-swimmer"],
                     "boat_ap50": s["AP50-boat"], "swimmer_recall": op["recall"]["swimmer"],
                     "false_swimmer_alerts_per_100": op["false_alerts_per_100_frames"]["swimmer"],
                     "threshold": op["threshold"]})

    card = {
        "model": {k: manifest[k] for k in ("model_version", "sha256", "operating_threshold", "tiling", "min_score")}
                 | {"input": f'{manifest["input"]["width"]} x {manifest["input"]["height"]}',
                    "training": manifest["training"], "opset": manifest["export"]["opset"]},
        "latency": {"server_p50_ms": results["latency_p50_ms"]["value"], "server_p95_ms": results["latency_p95_ms"]["value"],
                    "host": results["latency_p50_ms"]["host"],
                    "worker_peak_memory_mb": results["worker_peak_memory_mb"]["value"],
                    "per_tile_cpu_ms": parity.get("latency_ms_cpu_mean")},
        "parity": {k: parity[k] for k in ("detections_compared", "matched", "max_box_diff_px", "pass")},
        "results": {"split": "locked (1,222 frames from held-out flights), swimmer and boat only, each model at its threshold",
                    "rows": rows},
        "dev_sweep": {"rule": sweep["rule"], "operating_threshold": sweep["operating_threshold"],
                      "points": [{"threshold": p["threshold"], "recall": p["swimmer_recall"],
                                  "precision": p["swimmer_precision"],
                                  "false_alerts_per_100": p["swimmer_false_alerts_per_100"]} for p in sweep["sweep"]],
                      "recall_by_class": sweep["at_operating_threshold"]["recall_by_class"]},
        "beyond_iou": {"note": compare["post_hoc"], "runs": {
            name: {"iou_curve": compare["runs"][run]["iou_curve"],
                   "equal_false_alerts": compare["runs"][run]["recall_at_equal_false_alerts"]}
            for name, run in [("Stock COCO", "stock"), ("Run 1, resized", "run-001-resized"),
                              ("Run 2, tiled", "run-002-tiled")]}},
        "errors": {"swimmers": errors["swimmers"], "misses": errors["misses"], "false_alerts": errors["false_alerts"],
                   "shifted_frames": {k: v for k, v in errors["shifted_frames"].items() if k != "image_ids"},
                   "recall_by_size": errors["recall_by_size"], "recall_by_altitude": errors["recall_by_altitude"],
                   "sample": {"note": handsort["note"], "categories": [
                       {"name": c["name"], "misses": len(c["misses"]), "false_alerts": len(c["false_alerts"])}
                       for c in handsort["categories"]]}},
        "gallery": [{"src": f"/gallery/{f}", "caption": c} for f, c in GALLERY],
        "fog": {"model": fog["fog"], "threshold": fog["threshold"], "levels": fog["levels"],
                "examples": [{"source": ex["source"], "swimmers": ex["swimmers_in_crop"], "found": ex["found_in_crop"],
                              "images": {lvl: "/fog/" + Path(src).name for lvl, src in ex["images"].items()}}
                             for ex in fog["examples"]]},
        "built_at": datetime.now(ZoneInfo("America/St_Johns")).isoformat(timespec="seconds"),
    }
    out = ROOT / "serving" / "model_cards" / f"{version}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=2) + "\n")
    gallery = ROOT / "web" / "public" / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    for f, _ in GALLERY:
        shutil.copy(ROOT / "docs" / "img" / "errors" / f, gallery / f)
    fog_dir = ROOT / "web" / "public" / "fog"
    fog_dir.mkdir(parents=True, exist_ok=True)
    for ex in fog["examples"]:
        for src in ex["images"].values():
            shutil.copy(ROOT / "docs" / src, fog_dir / Path(src).name)
    print(f"wrote {out.relative_to(ROOT)}, {len(GALLERY)} gallery images and the fog examples")


if __name__ == "__main__":
    main()
