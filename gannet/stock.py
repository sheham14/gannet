"""The stock COCO-pretrained Faster R-CNN and its mapping to Gannet classes (contracts §6)."""
from __future__ import annotations

from detectron2 import model_zoo
from detectron2.config import CfgNode, get_cfg
from detectron2.engine import DefaultPredictor

STOCK_CONFIG = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
STOCK_MODEL_VERSION = "frcnn-r50-cocostock"

# COCO contiguous index -> Gannet class id. Every other COCO class is discarded.
COCO_TO_GANNET = {0: 0, 8: 1}  # person -> swimmer, boat -> boat


def stock_cfg(min_size: int = 800, max_size: int = 1333, score_thresh: float = 0.05) -> CfgNode:
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(STOCK_CONFIG))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(STOCK_CONFIG)
    cfg.INPUT.MIN_SIZE_TEST = min_size
    cfg.INPUT.MAX_SIZE_TEST = max_size
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    return cfg


def stock_predictor(**kwargs) -> DefaultPredictor:
    return DefaultPredictor(stock_cfg(**kwargs))
