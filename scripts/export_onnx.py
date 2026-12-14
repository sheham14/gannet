"""Export a Detectron2 Faster R-CNN to ONNX at a fixed input size, with a model manifest.

    uv run python scripts/export_onnx.py --stock
    uv run python scripts/export_onnx.py --config path/to/config.yaml --weights model_final.pth \
        --version frcnn-r50-resized-20261213 --run-id run-001

Wraps the model with TracingAdapter and exports with torch.onnx.export(dynamo=False) on the CPU.
Boxes come out in model-input pixels (no postprocess resize); gannet/preprocess.py maps them back.
Writes models/<version>/model.onnx (gitignored) and models/<version>/manifest.json (contracts §5).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import detectron2  # noqa: E402
from detectron2 import model_zoo  # noqa: E402
from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.export import TracingAdapter  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402

from gannet import classes  # noqa: E402
from gannet.preprocess import fit_and_pad  # noqa: E402
from gannet.seadronessee import COCO_DIR, IMAGE_ROOT  # noqa: E402
from gannet.stock import COCO_TO_GANNET, STOCK_CONFIG, STOCK_MODEL_VERSION  # noqa: E402
from gannet.tiling import OVERLAP, TILE  # noqa: E402

MODELS_DIR = ROOT / "models"
MIN_SCORE = 0.05  # contracts §4


def load_model(config: str, weights: str):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config) if config == STOCK_CONFIG else config)
    cfg.MODEL.WEIGHTS = weights
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = MIN_SCORE
    model = build_model(cfg)
    DetectionCheckpointer(model).load(weights)
    return model.eval(), cfg


def inference(model, inputs):
    # do_postprocess=False keeps boxes in model-input pixels
    return [{"instances": model.inference(inputs, do_postprocess=False)[0]}]


def sample_input(height: int, width: int, min_size: int, max_size: int) -> torch.Tensor:
    """A real dev frame (busiest one), so tracing follows the path real images take."""
    coco = json.loads((COCO_DIR / "dev.json").read_text())
    counts = Counter(a["image_id"] for a in coco["annotations"])
    image = next(im for im in coco["images"] if im["id"] == counts.most_common(1)[0][0])
    x, _ = fit_and_pad(cv2.imread(str(IMAGE_ROOT / image["file_name"])), height, width, min_size, max_size)
    return torch.from_numpy(x)


def count_ops(graph: onnx.GraphProto) -> Counter:
    """Operator counts including subgraphs (NMS sits inside If branches that skip it when there are no boxes)."""
    ops = Counter()
    for node in graph.node:
        ops[node.op_type] += 1
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                ops += count_ops(attr.g)
    return ops


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stock", action="store_true", help="export the COCO-pretrained model zoo weights")
    p.add_argument("--config")
    p.add_argument("--weights")
    p.add_argument("--version")
    p.add_argument("--run-id")
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--tiled", action="store_true", help="the model runs on tiles (gannet.tiling TILE and OVERLAP)")
    p.add_argument("--threshold", type=float, help="operating threshold chosen on dev (Step 12)")
    args = p.parse_args()
    if args.stock:
        args.config, args.weights = STOCK_CONFIG, model_zoo.get_checkpoint_url(STOCK_CONFIG)
        args.version, args.run_id = STOCK_MODEL_VERSION, "detectron2 model zoo 137849458"
    if not (args.config and args.weights and args.version):
        p.error("give --stock, or --config, --weights and --version")
    assert args.height % 32 == 0 and args.width % 32 == 0, "input size must be a multiple of 32"

    model, cfg = load_model(args.config, args.weights)
    image = sample_input(args.height, args.width, cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST)
    adapter = TracingAdapter(model, [{"image": image}], inference)

    # Name the flat outputs by matching them to the Instances fields they came from
    with torch.no_grad():
        flat = adapter(image)
        inst = inference(model, [{"image": image}])[0]["instances"]
    fields = {"boxes": inst.pred_boxes.tensor, "scores": inst.scores, "classes": inst.pred_classes}
    fields["image_size"] = torch.tensor(inst.image_size)
    output_names = []
    for t in flat:
        name = next((n for n, f in fields.items() if f.shape == t.shape and torch.equal(f, t)), None)
        output_names.append(name or f"extra_{len(output_names)}")
    assert {"boxes", "scores", "classes"} <= set(output_names), f"could not identify outputs: {output_names}"

    out_dir = MODELS_DIR / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(adapter, (image,), str(onnx_path), opset_version=args.opset, dynamo=False,
                          input_names=["image"], output_names=output_names)

    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    ops = count_ops(graph.graph)
    first_ops = sorted({n.op_type for n in graph.graph.node if "image" in n.input})

    stock = args.config == STOCK_CONFIG
    manifest = {
        "model_version": args.version,
        "file": "model.onnx",
        "format": "onnx",
        "sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "size_mb": round(onnx_path.stat().st_size / 2**20, 1),
        "input": {
            "name": "image", "height": args.height, "width": args.width, "color_order": cfg.INPUT.FORMAT,
            "dtype": "float32", "value_range": [0, 255], "layout": "CHW",
            "resize": "Detectron2 ResizeShortestEdge rule (Pillow bilinear), then pad bottom and right "
                      "with pixel_mean to height x width; frames that don't fit are shrunk to fit "
                      "(gannet/preprocess.py)",
            "min_size": cfg.INPUT.MIN_SIZE_TEST,
            "max_size": cfg.INPUT.MAX_SIZE_TEST,
            "pixel_mean": list(cfg.MODEL.PIXEL_MEAN),
            "pixel_std": list(cfg.MODEL.PIXEL_STD),
            "normalization_in_graph": bool({"Sub", "Div"} & set(first_ops)),
        },
        "outputs": {"names": output_names, "boxes": "XYXY in model-input pixels",
                    "classes": "COCO contiguous index" if stock else "Gannet class id (contracts §1)"},
        "nms_in_graph": ops.get("NonMaxSuppression", 0) > 0,
        "classes_version": classes.VERSION,
        "class_map_to_gannet": {str(k): v for k, v in COCO_TO_GANNET.items()} if stock else None,
        "min_score": MIN_SCORE,
        "max_detections": cfg.TEST.DETECTIONS_PER_IMAGE,
        "operating_threshold": args.threshold,
        "tiling": {"tile": TILE, "overlap": OVERLAP} if args.tiled else None,
        "training": {
            "run_id": args.run_id,
            "config": args.config,
            "weights": args.weights,
            "weights_sha256": None if stock else hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
            "git_commit": git_commit(),
            "dataset": "COCO 2017 (stock weights)" if stock
                       else "SeaDronesSee ODv2 (Hugging Face dronefreak/SeaDronesSee)",
            "split_files": [] if stock else ["splits/train.txt", "splits/dev.txt"],
        },
        "export": {"exporter": "detectron2 TracingAdapter + torch.onnx.export(dynamo=False)",
                   "opset": args.opset, "torch": torch.__version__,
                   "detectron2": detectron2.__version__, "onnx": onnx.__version__,
                   "ops_consuming_input": first_ops, "op_counts": dict(ops.most_common())},
        "created_at": datetime.now(ZoneInfo("America/St_Johns")).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {onnx_path.relative_to(ROOT)} ({manifest['size_mb']} MB, opset {args.opset})")
    print(f"outputs {output_names}; ops consuming the input: {first_ops}; "
          f"normalization in graph: {manifest['input']['normalization_in_graph']}; "
          f"NMS in graph: {manifest['nms_in_graph']}; {len(ops)} op types, {sum(ops.values())} nodes")
    print(f"sample detections (PyTorch, score >= {MIN_SCORE}): {len(inst)}")


if __name__ == "__main__":
    main()
