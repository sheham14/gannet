"""Synthetic fog for the robustness experiment (handbook 4.10, Step 17).

A simplified atmospheric scattering model with no depth information:

    I = J * t + A * (1 - t)

J is the clean image, A the fog colour (bright grey) and t the transmission: how much of the scene
shows through (1 = clear). t is one constant per severity level, so the result is fully
deterministic: no random seed is involved and every run is identical. The boxes don't move, so the
ground truth still applies. This ranks sensitivity to reduced visibility; it does not predict
performance in real fog.
"""
from __future__ import annotations

import numpy as np

FOG_LEVELS = {0: 1.0, 1: 0.8, 2: 0.6, 3: 0.4}  # transmission t: F0 clear, F1 light, F2 moderate, F3 heavy
FOG_COLOUR_BGR = (215.0, 215.0, 215.0)


def apply_fog(image_bgr: np.ndarray, level: int) -> np.ndarray:
    """BGR uint8 image -> the same image under fog level 0-3."""
    t = FOG_LEVELS[level]
    if t == 1.0:
        return image_bgr
    foggy = image_bgr.astype(np.float32) * t + np.array(FOG_COLOUR_BGR, dtype=np.float32) * (1.0 - t)
    return np.clip(np.rint(foggy), 0, 255).astype(np.uint8)
