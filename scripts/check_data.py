"""Step 4 done checks: splits are leakage-free and the COCO files load in Detectron2.

    uv run python scripts/check_data.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectron2.data import DatasetCatalog, MetadataCatalog  # noqa: E402
from detectron2.data.datasets import register_coco_instances  # noqa: E402
from detectron2.structures import BoxMode  # noqa: E402

from gannet import classes  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT, load_records  # noqa: E402

SPLITS = ["train", "dev", "locked", "seen_val"]
MIN_EVAL_BOXES = 50


def main() -> int:
    results: list[tuple[str, bool, str]] = []
    records = {r["image_id"]: r for r in load_records()}
    ids = {s: [int(x) for x in (ROOT / "splits" / f"{s}.txt").read_text().split()] for s in SPLITS}

    all_ids = [i for s in SPLITS for i in ids[s]]
    results.append(("every image in exactly one split", len(all_ids) == len(set(all_ids)) == len(records),
                    f"{len(all_ids)} assigned, {len(set(all_ids))} unique, {len(records)} in dataset"))

    groups = {s: {records[i]["group"] for i in ids[s]} for s in SPLITS}
    shared = (groups["train"] | groups["seen_val"]) & (groups["dev"] | groups["locked"])
    results.append(("no video or still block in both training and dev/locked", not shared and not
                    (groups["dev"] & groups["locked"]), f"shared: {sorted(shared) or 'none'}"))

    expected_ids = {c["coco_category_id"]: i for i, c in enumerate(classes.CLASSES)}
    for s in SPLITS:
        coco = json.loads((COCO_DIR / f"{s}.json").read_text())
        name = f"gannet_check_{s}"
        register_coco_instances(name, {}, str(COCO_DIR / f"{s}.json"), str(IMAGE_ROOT))
        dicts = DatasetCatalog.get(name)
        meta = MetadataCatalog.get(name)
        n_boxes = sum(len(d["annotations"]) for d in dicts)
        ok = (len(dicts) == len(coco["images"]) == len(ids[s]) and n_boxes == len(coco["annotations"])
              and meta.thing_classes == classes.NAMES
              and meta.thing_dataset_id_to_contiguous_id == expected_ids
              and all(a["bbox_mode"] == BoxMode.XYWH_ABS for d in dicts for a in d["annotations"])
              and all(Path(d["file_name"]).exists() for d in dicts[:50]))
        results.append((f"{s}: loads in Detectron2 with the contract's classes", ok,
                        f"{len(dicts)} images, {n_boxes} boxes, classes {meta.thing_classes}"))
        if s in ("dev", "locked"):
            counts = Counter(classes.NAMES[a["category_id"]] for d in dicts for a in d["annotations"])
            low = {c: counts[c] for c in classes.NAMES if counts[c] < MIN_EVAL_BOXES}
            results.append((f"{s}: every class has at least {MIN_EVAL_BOXES} boxes", not low,
                            f"{dict(counts)}"))

    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
