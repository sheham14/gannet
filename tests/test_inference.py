"""Inference contract tests (docs/contracts.md §3–§4). Needs models/frcnn-r50-cocostock/model.onnx.

    uv run pytest tests/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gannet import classes
from gannet.inference import Detector, InvalidImageError

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "frcnn-r50-cocostock"
DEMO = sorted((ROOT / "serving" / "demo").glob("*/*.jpg"))

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "model.onnx").exists(), reason="model file not present")


@pytest.fixture(scope="module")
def detector() -> Detector:
    return Detector(MODEL_DIR)


def test_detections_follow_the_schema(detector):
    image = DEMO[0]
    dets = detector.detect(image, frame_id=image.stem)
    assert dets, "the stock model should find something on a demo frame"
    width, height = Image.open(image).size
    for d in dets:
        assert d.frame_id == image.stem and d.model_version == detector.version
        assert d.class_id in (0, 1) and d.class_name == classes.NAMES[d.class_id]  # stock: swimmer, boat only
        assert 0.05 <= d.score <= 1
        x1, y1, x2, y2 = d.box_xyxy
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    assert [d.score for d in dets] == sorted((d.score for d in dets), reverse=True)


def test_bytes_and_path_give_the_same_result(detector):
    image = DEMO[0]
    assert detector.detect(image.read_bytes(), "a") == detector.detect(image, "a")


def test_empty_water_returns_an_empty_list(detector):
    water = np.full((1080, 1920, 3), (90, 110, 60), dtype=np.uint8)  # flat sea-coloured frame
    assert detector.detect(water, "water") == []


def test_undecodable_input_raises(detector):
    with pytest.raises(InvalidImageError):
        detector.detect(b"not an image", "bad")
