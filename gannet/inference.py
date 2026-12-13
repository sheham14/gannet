"""The inference contract (docs/contracts.md §4): detect(image, frame_id) -> list[Detection].

Runs an exported ONNX model with ONNX Runtime only (no PyTorch or Detectron2), so the serving
container stays small. The same function is used by the worker, the tests and evaluation.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from gannet import classes
from gannet.preprocess import boxes_to_frame, fit_and_pad

MIN_SCORE = 0.05


class InvalidImageError(ValueError):
    """The input could not be decoded as an image (the API returns 422)."""


class ModelChecksumError(RuntimeError):
    """The model file doesn't match the sha256 in its manifest."""


@dataclass(frozen=True)
class Detection:
    frame_id: str
    class_id: int
    class_name: str
    score: float
    box_xyxy: list[float]
    model_version: str

    def to_dict(self) -> dict:
        return asdict(self)


def decode_bgr(image: Path | str | bytes) -> np.ndarray:
    """JPEG or PNG path or bytes -> BGR uint8 (H, W, 3). Alpha is dropped."""
    try:
        source = io.BytesIO(image) if isinstance(image, bytes) else image
        with Image.open(source) as im:
            rgb = np.asarray(im.convert("RGB"))
    except (UnidentifiedImageError, OSError) as e:
        raise InvalidImageError(str(e)) from e
    return np.ascontiguousarray(rgb[:, :, ::-1])


class Detector:
    """One loaded model. Create once and reuse; ONNX Runtime sessions are thread-safe for run()."""

    def __init__(self, model_dir: Path | str, threads: int | None = None, verify: bool = True):
        model_dir = Path(model_dir)
        self.manifest = json.loads((model_dir / "manifest.json").read_text())
        model_path = model_dir / self.manifest["file"]
        if verify:
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if digest != self.manifest["sha256"]:
                raise ModelChecksumError(f"{model_path}: sha256 {digest} != manifest {self.manifest['sha256']}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or int(os.environ.get("GANNET_ORT_THREADS", "2"))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.version = self.manifest["model_version"]
        inp = self.manifest["input"]
        self.height, self.width = inp["height"], inp["width"]
        self.min_size, self.max_size = inp.get("min_size", 800), inp.get("max_size", 1333)
        self.output_names = self.manifest["outputs"]["names"]
        # Stock COCO models output COCO indices; map them to Gannet ids and drop the rest (contracts §6).
        cmap = self.manifest.get("class_map_to_gannet")
        self.class_map = {int(k): v for k, v in cmap.items()} if cmap else None

    def detect(self, image: Path | str | bytes | np.ndarray, frame_id: str) -> list[Detection]:
        bgr = image if isinstance(image, np.ndarray) else decode_bgr(image)
        h, w = bgr.shape[:2]
        x, scale = fit_and_pad(bgr, self.height, self.width, self.min_size, self.max_size)
        out = dict(zip(self.output_names, self.session.run(None, {"image": x})))
        boxes = boxes_to_frame(out["boxes"], scale, w, h)
        detections = []
        for box, cls, score in zip(boxes, out["classes"].astype(int), out["scores"]):
            if score < MIN_SCORE:
                continue
            if self.class_map is not None:
                if cls not in self.class_map:
                    continue
                cls = self.class_map[cls]
            detections.append(Detection(frame_id, int(cls), classes.NAMES[cls], round(float(score), 4),
                                        [round(float(v), 1) for v in box], self.version))
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections
