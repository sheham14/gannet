"""Serving-side preprocessing for the fixed-size ONNX model (contracts §2 and §5).

Pure numpy and Pillow, so the serving container needs no PyTorch or Detectron2.

The model takes one fixed input of shape (3, height, width): BGR, float32, values 0-255.
A frame is resized with the same rule Detectron2 uses at test time (ResizeShortestEdge:
shortest edge to min_size, longest at most max_size), then padded on the bottom and right
with the model's pixel mean up to the fixed canvas. The graph subtracts that mean first, so
the padding becomes exactly 0, which is what Detectron2 pads with internally. Served pixels
therefore match the pixels the model was trained and evaluated on.
Boxes come back in model-input pixels; boxes_to_frame maps them to full-frame pixels.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

# Detectron2 defaults: cfg.MODEL.PIXEL_MEAN (BGR), cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST
PIXEL_MEAN_BGR = (103.530, 116.280, 123.675)
MIN_SIZE, MAX_SIZE = 800, 1333


def resized_shape(h: int, w: int, min_size: int = MIN_SIZE, max_size: int = MAX_SIZE) -> tuple[int, int]:
    """Output (height, width) of Detectron2's ResizeShortestEdge, including its rounding."""
    scale = min_size / min(h, w)
    new_h, new_w = (min_size, scale * w) if h < w else (scale * h, min_size)
    if max(new_h, new_w) > max_size:
        shrink = max_size / max(new_h, new_w)
        new_h, new_w = new_h * shrink, new_w * shrink
    return int(new_h + 0.5), int(new_w + 0.5)


def fit_and_pad(image_bgr: np.ndarray, height: int, width: int, min_size: int = MIN_SIZE,
                max_size: int = MAX_SIZE, pad_value: tuple[float, float, float] = PIXEL_MEAN_BGR
                ) -> tuple[np.ndarray, tuple[float, float]]:
    """BGR uint8 (H, W, 3) -> float32 (3, height, width) and the (scale_x, scale_y) used.

    Resizes with Pillow's bilinear filter, as Detectron2 does. A frame whose resized shape
    doesn't fit the canvas (a portrait frame in a landscape canvas) is shrunk to fit instead,
    so it is seen smaller than in training.
    """
    h, w = image_bgr.shape[:2]
    new_h, new_w = resized_shape(h, w, min_size, max_size)
    if new_h > height or new_w > width:
        fit = min(height / h, width / w)
        new_h, new_w = int(h * fit + 0.5), int(w * fit + 0.5)
    resized = np.asarray(Image.fromarray(image_bgr).resize((new_w, new_h), Image.BILINEAR))

    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:] = pad_value
    canvas[:new_h, :new_w] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)), (new_w / w, new_h / h)


def boxes_to_frame(boxes_xyxy: np.ndarray, scale: tuple[float, float], frame_width: int,
                   frame_height: int) -> np.ndarray:
    """Model-input XYXY boxes -> full-frame XYXY pixels, clipped to the frame."""
    scale_x, scale_y = scale
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] / scale_x).clip(0, frame_width)
    out[:, [1, 3]] = (out[:, [1, 3]] / scale_y).clip(0, frame_height)
    return out
