"""Synthetic fog tests: identity at F0, deterministic, contrast falls as fog thickens."""
from __future__ import annotations

import numpy as np

from gannet.fog import FOG_COLOUR_BGR, apply_fog


def frame():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)


def test_level_zero_leaves_the_image_unchanged():
    img = frame()
    assert apply_fog(img, 0) is img


def test_fog_is_deterministic_and_keeps_shape_and_type():
    img = frame()
    a, b = apply_fog(img, 2), apply_fog(img, 2)
    assert np.array_equal(a, b) and a.shape == img.shape and a.dtype == np.uint8


def test_contrast_falls_and_pixels_move_toward_the_fog_colour():
    img = frame()
    stds = [apply_fog(img, level).astype(float).std() for level in range(4)]
    assert stds[0] > stds[1] > stds[2] > stds[3]
    dist = [np.abs(apply_fog(img, level).astype(float) - FOG_COLOUR_BGR).mean() for level in range(4)]
    assert dist[0] > dist[1] > dist[2] > dist[3]


def test_formula_on_one_pixel():
    px = np.array([[[100, 100, 100]]], dtype=np.uint8)
    # t = 0.6 (F2): 100 * 0.6 + 215 * 0.4 = 146
    assert apply_fog(px, 2)[0, 0].tolist() == [146, 146, 146]
