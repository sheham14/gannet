"""A PyTorch/Detectron2 detector with the same interface as gannet.inference.Detector.

Training environment only (needs Detectron2 and a GPU); the serving image never imports it.
Used to evaluate trained runs quickly on the GPU. Step 6 showed the ONNX export gives the same
detections, and Step 14 checks AP through the serving code against these numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

from gannet import classes
from gannet.inference import MIN_SCORE, Detection, decode_bgr


class TorchDetector:
    def __init__(self, config: Path | str, weights: Path | str, version: str,
                 min_size: int | None = None, max_size: int | None = None):
        cfg = get_cfg()
        cfg.merge_from_file(str(config))
        cfg.MODEL.WEIGHTS = str(weights)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = MIN_SCORE
        if min_size:
            cfg.INPUT.MIN_SIZE_TEST = min_size
        if max_size:
            cfg.INPUT.MAX_SIZE_TEST = max_size
        self.predictor = DefaultPredictor(cfg)
        self.version = version

    def detect(self, image, frame_id: str) -> list[Detection]:
        bgr = image if isinstance(image, np.ndarray) else decode_bgr(image)
        inst = self.predictor(bgr)["instances"].to("cpu")
        out = [Detection(frame_id, int(c), classes.NAMES[int(c)], round(float(s), 4),
                         [round(float(v), 1) for v in b], self.version)
               for b, c, s in zip(inst.pred_boxes.tensor.numpy(), inst.pred_classes.numpy(), inst.scores.numpy())]
        out.sort(key=lambda d: d.score, reverse=True)
        return out
