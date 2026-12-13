"""Make leakage-free splits by holding out whole videos (and blocks of stills).

    uv run python scripts/make_splits.py

The official train/val split interleaves frames from the same videos (each val frame
is 15 frames after a train frame), so it is not used for evaluation. Instead:

- dev, locked:  every frame of the held-out groups, from either official split
- train:        official train frames of the remaining groups
- seen_val:     official val frames of the remaining groups (leaky; a comparison row only)

Held-out groups are chosen by a seeded random search under the constraints below,
preferring sets whose class mix is closest to the whole dataset's.
Writes splits/{train,dev,locked,seen_val}.txt (image IDs) and splits/split_manifest.json.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gannet.classes import NAMES  # noqa: E402
from gannet.seadronessee import STILL_BLOCK, STILL_SOURCES, load_records  # noqa: E402

SPLITS_DIR = ROOT / "splits"
SEED = 42
TRIALS = 20_000
TARGETS = {"locked": 1200, "dev": 1000}     # images per held-out set
TOLERANCE = 0.15                            # allowed deviation from the target size
MIN_BOXES = {"swimmer": 300, "boat": 300, "jetski": 50, "life_saving_appliances": 50, "buoy": 50}
MIN_TRAIN_SHARE = 0.70                      # train keeps this share of each class's official-train boxes
MIN_DRONE_IMAGES = {"mavic": 200, "m210": 50, "trinity": 100}  # per held-out set
MAX_VIDEO_IMAGES = 600                      # never hold out one video bigger than this


def summarize(groups: list[dict]) -> dict:
    boxes, train_boxes, drones = Counter(), Counter(), Counter()
    for g in groups:
        boxes.update(g["boxes"])
        train_boxes.update(g["train_boxes"])
        drones[g["drone"]] += g["images"]
    return {"images": sum(g["images"] for g in groups), "boxes": boxes,
            "train_boxes": train_boxes, "drones": drones}


def build_groups(records: list[dict]) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for r in records:
        g = groups.setdefault(r["group"], {"name": r["group"], "images": 0, "boxes": Counter(),
                                           "train_boxes": Counter(), "drone": r["drone"],
                                           "still": r["source"] in STILL_SOURCES})
        g["images"] += 1
        g["boxes"].update(r["categories"])
        if r["official_split"] == "train":
            g["train_boxes"].update(r["categories"])
    return groups


def fill(pool: list[dict], used: set[str], target: float) -> list[dict]:
    """Greedily take groups from a shuffled pool until the target size is reached."""
    chosen, n = [], 0
    for g in pool:
        if n >= target * (1 - TOLERANCE):
            break
        if g["name"] in used or n + g["images"] > target * (1 + TOLERANCE):
            continue
        chosen.append(g)
        used.add(g["name"])
        n += g["images"]
    return chosen


def main() -> None:
    records = load_records()
    groups = build_groups(records)
    total = summarize(list(groups.values()))
    total_share = {c: total["boxes"][c] / sum(total["boxes"].values()) for c in NAMES}
    still_share = sum(g["images"] for g in groups.values() if g["still"]) / total["images"]

    videos = [g for g in groups.values() if not g["still"] and g["images"] <= MAX_VIDEO_IMAGES]
    stills = [g for g in groups.values() if g["still"]]

    rng = random.Random(SEED)
    best, best_score = None, float("inf")
    for _ in range(TRIALS):
        rng.shuffle(videos)
        rng.shuffle(stills)
        used: set[str] = set()
        trial = {}
        for name, target in TARGETS.items():
            trial[name] = (fill(videos, used, target * (1 - still_share))
                           + fill(stills, used, target * still_share))

        score, ok = 0.0, True
        held_out_train = Counter()
        for name, chosen in trial.items():
            s = summarize(chosen)
            held_out_train.update(s["train_boxes"])
            if abs(s["images"] - TARGETS[name]) > TARGETS[name] * TOLERANCE:
                ok = False
            if any(s["boxes"][c] < n for c, n in MIN_BOXES.items()):
                ok = False
            if any(s["drones"][d] < n for d, n in MIN_DRONE_IMAGES.items()):
                ok = False
            n_boxes = sum(s["boxes"].values()) or 1
            score += sum(abs(s["boxes"][c] / n_boxes - total_share[c]) for c in NAMES)
            score += abs(s["images"] - TARGETS[name]) / TARGETS[name]
        if any(1 - held_out_train[c] / total["train_boxes"][c] < MIN_TRAIN_SHARE for c in NAMES):
            ok = False
        if ok and score < best_score:
            best, best_score = {k: [g["name"] for g in v] for k, v in trial.items()}, score

    if best is None:
        sys.exit("make_splits.py: no split satisfied the constraints; relax them")

    held = {g: name for name, gs in best.items() for g in gs}
    assignment: dict[str, list[int]] = {"train": [], "dev": [], "locked": [], "seen_val": []}
    for r in records:
        if r["group"] in held:
            assignment[held[r["group"]]].append(r["image_id"])
        else:
            assignment["train" if r["official_split"] == "train" else "seen_val"].append(r["image_id"])

    SPLITS_DIR.mkdir(exist_ok=True)
    by_id = {r["image_id"]: r for r in records}
    counts = {}
    for name, ids in assignment.items():
        (SPLITS_DIR / f"{name}.txt").write_text("".join(f"{i}\n" for i in sorted(ids)))
        boxes = Counter(c for i in ids for c in by_id[i]["categories"])
        counts[name] = {"images": len(ids), "boxes": {c: boxes[c] for c in NAMES},
                        "groups": len({by_id[i]["group"] for i in ids})}

    manifest = {
        "created_at": datetime.now(ZoneInfo("America/St_Johns")).isoformat(timespec="seconds"),
        "generator": "scripts/make_splits.py",
        "method": "hold out whole videos and blocks of stills; seeded random search",
        "seed": SEED, "trials": TRIALS, "score": round(best_score, 4),
        "constraints": {"targets": TARGETS, "tolerance": TOLERANCE, "min_boxes": MIN_BOXES,
                        "min_train_share": MIN_TRAIN_SHARE, "min_drone_images": MIN_DRONE_IMAGES,
                        "max_video_images": MAX_VIDEO_IMAGES,
                        "still_block": STILL_BLOCK},
        "held_out": {k: sorted(v) for k, v in best.items()},
        "counts": counts,
    }
    (SPLITS_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for name, c in counts.items():
        print(f"{name:9} {c['images']:5} images  {c['groups']:3} groups  {c['boxes']}")
    for name, gs in best.items():
        vids = [g for g in gs if not g.startswith("stills-")]
        print(f"{name} videos: {vids} + {len(gs) - len(vids)} still blocks")


if __name__ == "__main__":
    main()
